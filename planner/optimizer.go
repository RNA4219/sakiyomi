package planner

import (
	"context"
	"math"

	"github.com/RNA4219/sakiyomi/connector"
	"github.com/RNA4219/sakiyomi/kvtier"
	"github.com/RNA4219/sakiyomi/store"
)

// PlanCandidate represents one evaluated point along the 11-step context budget ladder.
type PlanCandidate struct {
	BudgetTokens        int                     `json:"budget_tokens"` // -1 = Full
	Format              RenderFormat            `json:"format"`
	AdmittedFactCount   int                     `json:"admitted_fact_count"`
	TotalClosedFacts    int                     `json:"total_closed_facts"`
	WithheldFactIDs     []string                `json:"withheld_fact_ids,omitempty"`
	AdmittedFactDigests []string                `json:"admitted_fact_digests,omitempty"`
	EvidenceTokens      int                     `json:"evidence_tokens"`
	TotalPromptTokens   int                     `json:"total_prompt_tokens"` // T_total
	ReusableKVTokens    int                     `json:"reusable_kv_tokens"`  // T_reuse
	NewPrefillTokens    int                     `json:"new_prefill_tokens"`  // T_new
	TargetSlotID        int                     `json:"target_slot_id"`
	BreakEven           kvtier.BreakEvenDecision `json:"breakeven"`
	EstimatedAccuracy   float64                 `json:"estimated_accuracy"`
	EstimatedTotalJoule float64                 `json:"estimated_total_joules"`
	EstimatedJCA        float64                 `json:"estimated_joules_per_correct"`
	ZoneAPrefixWrapped  string                  `json:"-"`
	Prompt              string                  `json:"prompt,omitempty"`
	PromptTokens        []int32                 `json:"-"`
}

// DinkelbachPlanOutput contains the optimal fractional `Joules / Correct Answer` plan and convergence trace.
type DinkelbachPlanOutput struct {
	Optimal          PlanCandidate   `json:"optimal"`
	LambdaStarJCA    float64         `json:"lambda_star_jca"`
	Iterations       int             `json:"iterations"`
	EvaluatedBudgets []PlanCandidate `json:"evaluated_budgets"`
}

// OptimizeDinkelbachJCA evaluates the context budget ladder using a single shared PreparedFormatCache (`O(G)` tokenization!)
// and solves `min [E(x) - lambda * P_correct(x)] = 0` via iterative Dinkelbach fractional programming, accounting for
// BOTH prefill/restore Joules AND extra cached-prefix decode HBM/LPDDR5X bandwidth tax (`CompactFreshTokens < TotalTokens`).
func OptimizeDinkelbachJCA(
	ctx context.Context,
	rt connector.Runtime,
	tierMgr *kvtier.Manager,
	spec kvtier.ModelKVSpec,
	hw kvtier.HardwareProfile,
	salt kvtier.ExecutionSalt,
	closedFacts []store.FactRecord,
	scoreByDigest map[string]float64,
	query string,
	budgets []int,
	requestedFormat RenderFormat,
	expectedDecodeSteps int,
	umaActiveDecode bool,
	physicalRestoreEnabled bool,
) (DinkelbachPlanOutput, error) {
	if len(budgets) == 0 {
		budgets = Standard11Budgets
	}
	if expectedDecodeSteps <= 0 {
		expectedDecodeSteps = 32
	}

	groups := BuildEquivalenceGroups(closedFacts, scoreByDigest)
	prep, err := PrepareFormatTokenCache(ctx, rt, groups, query, requestedFormat)
	if err != nil {
		return DinkelbachPlanOutput{}, err
	}

	totalFacts := len(closedFacts)
	// Information-theoretic rank-discounted utility (Zipf/DCG decay over RankedGroups):
	// Top-ranked equivalence groups carry dominant answer probability mass, whereas rank-20..90 tail distractors
	// contribute rapidly diminishing marginal recall (<1%) while incurring prefill Joules, decode KV bandwidth tax,
	// and Lost-in-the-Middle attention dilution.
	maxSeedScore := 0.0
	for _, g := range prep.RankedGroups {
		if g.MaxScore > maxSeedScore {
			maxSeedScore = g.MaxScore
		}
	}
	if maxSeedScore <= 0 {
		maxSeedScore = 1.0
	}
	groupUtility := make(map[string]float64, len(prep.RankedGroups))
	var totalInfoMass, coreInfoMass float64
	for rankIdx, g := range prep.RankedGroups {
		rel := g.MaxScore / maxSeedScore
		if rel <= 0 {
			rel = 0.25
		}
		u := math.Pow(rel, 1.6) / math.Pow(1.0+0.65*float64(rankIdx), 1.45)
		groupUtility[g.GroupKey] = u
		totalInfoMass += u
		if rankIdx < 6 && rel >= 0.40 {
			coreInfoMass += u
		}
	}
	if coreInfoMass <= 0 {
		coreInfoMass = totalInfoMass
	}
	if totalInfoMass <= 0 {
		totalInfoMass = 1.0
	}

	type rawEval struct {
		budget   int
		fmt      RenderFormat
		zA       []EquivalenceGroup
		zB       []EquivalenceGroup
		prompt   string
		toks     []int32
		evTok    int
		withheld []string
		admitted int
		digests  []string
		pCorrect float64
	}

	rawList := make([]rawEval, 0, len(budgets))
	// Deduplicate identical budget plans when adjacent budgets admit the exact same set of groups.
	type memoPlan struct {
		fmt      RenderFormat
		zA       []EquivalenceGroup
		zB       []EquivalenceGroup
		prompt   string
		toks     []int32
		evTok    int
		withheld []string
	}
	var prevMemo *memoPlan
	prevMaxNeed := -1

	for _, b := range budgets {
		var fmtChosen RenderFormat
		var zA, zB []EquivalenceGroup
		var fullPrompt string
		var fullToks []int32
		var evTok int
		var withheld []string

		if prevMemo != nil && len(prevMemo.withheld) == 0 && (b < 0 || (prevMaxNeed >= 0 && b >= prevMaxNeed)) {
			// Previous smaller budget already admitted 100% of closed facts! Reuse without redundant /tokenize calls.
			fmtChosen = prevMemo.fmt
			zA = prevMemo.zA
			zB = prevMemo.zB
			fullPrompt = prevMemo.prompt
			fullToks = prevMemo.toks
			evTok = prevMemo.evTok
			withheld = nil
		} else {
			fmtChosen, zA, zB, fullPrompt, fullToks, evTok, withheld, err = SelectOptimalFormatAndGroups(
				ctx, rt, tierMgr, salt, groups, query, b, requestedFormat, prep,
			)
			if err != nil {
				return DinkelbachPlanOutput{}, err
			}
			if len(withheld) == 0 {
				prevMemo = &memoPlan{fmt: fmtChosen, zA: zA, zB: zB, prompt: fullPrompt, toks: fullToks, evTok: evTok}
				prevMaxNeed = evTok
			}
		}

		admittedCount := 0
		var coreCovered, totalCovered float64
		var digests []string
		for _, g := range append(append([]EquivalenceGroup(nil), zA...), zB...) {
			u := groupUtility[g.GroupKey]
			totalCovered += u
			rel := g.MaxScore / maxSeedScore
			if rel <= 0 {
				rel = 0.25
			}
			// Check if g is in the core high-relevance set
			for rIdx, rg := range prep.RankedGroups {
				if rg.GroupKey == g.GroupKey {
					if rIdx < 6 && rel >= 0.40 {
						coreCovered += u
					}
					break
				}
			}
			for _, r := range g.Records {
				admittedCount++
				digests = append(digests, r.RevisionDigest)
			}
		}

		var pCorrect float64
		if totalFacts == 0 {
			pCorrect = 0.90
		} else if admittedCount == 0 {
			pCorrect = 0.05
		} else {
			coreCov := math.Min(1.0, coreCovered/math.Max(1e-9, coreInfoMass))
			tailCov := math.Min(1.0, totalCovered/math.Max(1e-9, totalInfoMass))
			effCov := 0.85*coreCov + 0.15*tailCov
			// Lost-in-the-Middle attention dilution penalty beyond 1,024 evidence tokens.
			dilution := 0.0
			if evTok > 1024 {
				dilution = 0.018 * math.Log2(float64(evTok)/1024.0)
			}
			pCorrect = math.Max(0.05, math.Min(0.995, 0.08+0.915*math.Pow(effCov, 0.80)-dilution))
		}

		rawList = append(rawList, rawEval{
			budget:   b,
			fmt:      fmtChosen,
			zA:       zA,
			zB:       zB,
			prompt:   fullPrompt,
			toks:     fullToks,
			evTok:    evTok,
			withheld: withheld,
			admitted: admittedCount,
			digests:  digests,
			pCorrect: pCorrect,
		})
	}

	// Determine qualityFloor (`>= 97%` of max achievable accuracy) for Dinkelbach feasible set.
	maxAcc := 0.0
	for _, r := range rawList {
		if r.pCorrect > maxAcc {
			maxAcc = r.pCorrect
		}
	}
	qualityFloor := maxAcc * 0.97

	ptBytes, _, _ := spec.BytesPerToken()
	decodeBaseMs := hw.DecodeBaseMsPerToken
	if decodeBaseMs <= 0 {
		decodeBaseMs = 12.0
	}

	candidates := make([]PlanCandidate, 0, len(rawList))
	rawJoules := make([]float64, len(rawList))
	rawAcc := make([]float64, len(rawList))

	for idx, r := range rawList {
		var res kvtier.ResidencyMatch
		if tierMgr != nil {
			res = tierMgr.MatchBestPrefix(salt, r.toks)
		} else {
			res = kvtier.ResidencyMatch{BestL0SlotID: 0, IdleSlotID: 0}
		}

		be, bErr := kvtier.EvaluateBreakEven(spec, hw, kvtier.BreakEvenInput{
			TotalTokens:             len(r.toks),
			CompactFreshTokens:      len(r.toks),
			L0ReusableTokens:        res.L0ReusableTokens,
			L1ReusableTokens:        res.L1ReusableTokens,
			L2ReusableTokens:        res.L2ReusableTokens,
			ExpectedDecodeSteps:     expectedDecodeSteps,
			SearchWindowMs:          2.0,
			SpeculativeHitProb:      0.85,
			UMAActiveDecodeConflict: umaActiveDecode,
			PhysicalRestoreEnabled:  physicalRestoreEnabled && (res.L1SnapshotFile != "" || res.L2SnapshotFile != ""),
			IdleStagingSlotFree:     res.IdleSlotID >= 0,
		})
		if bErr != nil {
			return DinkelbachPlanOutput{}, bErr
		}

		// Total system Joules for candidate r: exact prefill/restore Joules + full len(r.toks) decode KV bandwidth tax!
		// Because each candidate pays KV read bandwidth proportional to its own `len(r.toks)`, bloated cached budgets
		// automatically pay `(len(r_bloat) - len(r_compact)) * expectedDecodeSteps * ptBytes / hbmBW * DecodePowerWatts`
		// relative to compact candidates in Dinkelbach root-finding, while strictly conserving T_total = T_reuse + T_new.
		kvReadSec := (float64(expectedDecodeSteps) * float64(len(r.toks)) * ptBytes) / math.Max(1e9, hw.HBMBandwidthBytesPerS)
		baseDecodeSec := float64(expectedDecodeSteps) * (decodeBaseMs / 1000.0)
		decodeJ := (baseDecodeSec + kvReadSec) * hw.DecodePowerWatts
		totalJ := 0.02 + be.ChosenJoules + decodeJ
		jca := totalJ / math.Max(0.01, r.pCorrect)

		rawJoules[idx] = totalJ
		rawAcc[idx] = r.pCorrect

		targetSlot := res.BestL0SlotID
		if be.ChosenAction == kvtier.ActionRestoreL1 || be.ChosenAction == kvtier.ActionRestoreL2 || be.ChosenAction == kvtier.ActionPreWarmSlot {
			if res.IdleSlotID >= 0 {
				targetSlot = res.IdleSlotID
			}
		}
		if targetSlot < 0 {
			if res.IdleSlotID >= 0 {
				targetSlot = res.IdleSlotID
			} else {
				targetSlot = -1 // let server scheduler pick least-busy slot rather than clobbering slot 0!
			}
		}

		zoneAWrapped := ""
		if len(r.zA) > 0 {
			nextDelimiter := "\n[QUERY]\n"
			if len(r.zB) > 0 {
				nextDelimiter = "[ZONE_B:ADAPTIVE_DELTA]\n"
			}
			zoneAWrapped = prep.Envelope.WrapPrefix(RenderZoneAPrefixOnly(r.zA, r.fmt) + nextDelimiter)
		}

		candidates = append(candidates, PlanCandidate{
			BudgetTokens:        r.budget,
			Format:              r.fmt,
			AdmittedFactCount:   r.admitted,
			TotalClosedFacts:    totalFacts,
			WithheldFactIDs:     r.withheld,
			AdmittedFactDigests: r.digests,
			EvidenceTokens:      r.evTok,
			TotalPromptTokens:   len(r.toks),
			ReusableKVTokens:    be.ReusableTokens,
			NewPrefillTokens:    be.NewPrefillTokens,
			TargetSlotID:        targetSlot,
			BreakEven:           be,
			EstimatedAccuracy:   math.Round(r.pCorrect*10000.0) / 10000.0,
			EstimatedTotalJoule: math.Round(totalJ*10000.0) / 10000.0,
			EstimatedJCA:        math.Round(jca*10000.0) / 10000.0,
			ZoneAPrefixWrapped:  zoneAWrapped,
			Prompt:              r.prompt,
			PromptTokens:        r.toks,
		})
	}

	// Exact unrounded iterative Dinkelbach root-finding: `x_{t+1} = argmin_{P(x) >= q_min} [E(x) - lambda_t * P(x)]`.
	bestIdx := len(candidates) - 1
	for i := range candidates {
		if rawAcc[i]+1e-12 >= qualityFloor {
			bestIdx = i
			break
		}
	}
	lambda := rawJoules[bestIdx] / math.Max(0.01, rawAcc[bestIdx])
	iters := 0
	for iters < 8 {
		iters++
		nextIdx := bestIdx
		minResidual := math.Inf(1)
		for i := range candidates {
			if rawAcc[i]+1e-12 < qualityFloor {
				continue
			}
			residual := rawJoules[i] - lambda*rawAcc[i]
			if residual < minResidual-1e-12 ||
				(math.Abs(residual-minResidual) <= 1e-12 && candidates[i].TotalPromptTokens < candidates[nextIdx].TotalPromptTokens) {
				minResidual = residual
				nextIdx = i
			}
		}
		newLambda := rawJoules[nextIdx] / math.Max(0.01, rawAcc[nextIdx])
		bestIdx = nextIdx
		if math.Abs(newLambda-lambda) < 1e-9 {
			lambda = newLambda
			break
		}
		lambda = newLambda
	}

	return DinkelbachPlanOutput{
		Optimal:          candidates[bestIdx],
		LambdaStarJCA:    math.Round(lambda*10000.0) / 10000.0,
		Iterations:       iters,
		EvaluatedBudgets: candidates,
	}, nil
}
