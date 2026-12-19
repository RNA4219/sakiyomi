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
	BudgetTokens        int                      `json:"budget_tokens"` // -1 = Full
	Format              RenderFormat             `json:"format"`
	AdmittedFactCount   int                      `json:"admitted_fact_count"`
	TotalClosedFacts    int                      `json:"total_closed_facts"`
	WithheldFactIDs     []string                 `json:"withheld_fact_ids,omitempty"`
	AdmittedFactDigests []string                 `json:"admitted_fact_digests,omitempty"`
	EvidenceTokens      int                      `json:"evidence_tokens"`
	TotalPromptTokens   int                      `json:"total_prompt_tokens"` // T_total
	ReusableKVTokens    int                      `json:"reusable_kv_tokens"`  // T_reuse
	NewPrefillTokens    int                      `json:"new_prefill_tokens"`  // T_new
	TargetSlotID        int                      `json:"target_slot_id"`
	BreakEven           kvtier.BreakEvenDecision `json:"breakeven"`
	EstimatedAccuracy   float64                  `json:"estimated_accuracy"`
	EstimatedTotalJoule float64                  `json:"estimated_total_joules"`
	EstimatedJCA        float64                  `json:"estimated_joules_per_correct"`
	ZoneAPrefixWrapped  string                   `json:"-"`
	ZoneAPrefixTokens   []int32                  `json:"-"`
	Prompt              string                   `json:"prompt,omitempty"`
	PromptTokens        []int32                  `json:"-"`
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
	// Calibrated concise decode steps for automatic multi-budget JCA planning (CONTRA-038):
	// CanonicalSystemPreamble bounds answers to `<= 25 words` (~16-24 tokens); passing an uncalibrated `max_tokens` ceiling
	// (72..160) inflates additive decode energy (~400 J) and biases Dinkelbach toward bloated distractor budgets.
	effDecodeSteps := expectedDecodeSteps
	if len(budgets) > 1 && effDecodeSteps > 22 {
		effDecodeSteps = 22
	}

	// Information-theoretic rank-discounted utility with distractor noise cutoff (`rel < 0.24 -> u = 0` outside core entities):
	maxSeedScore := prep.MaxSeedScore
	if maxSeedScore <= 0 {
		maxSeedScore = 1.0
	}
	groupUtility := make(map[string]float64, len(prep.RankedGroups))
	isCoreKey := make(map[string]bool, len(prep.RankedGroups))
	var totalInfoMass, coreInfoMass float64
	posGroupsTotal := 0
	coreTokNeed := 16
	prep.mu.Lock()
	dslLens := prep.GroupTokLen[FormatFactDSL]
	dslUpTo := prep.TokenizedUpTo[FormatFactDSL]
	prep.mu.Unlock()

	for rankIdx, g := range prep.RankedGroups {
		rel := g.MaxScore / maxSeedScore
		if g.MaxScore == 0 && g.IsClosureRequired && rankIdx < 4 {
			rel = 0.65
		}
		coreMember := prep.CoreEntitySet[g.PrimaryEntityKey] ||
			rankIdx == 0 ||
			(len(prep.CoreEntitySet) == 0 && rankIdx < 3 && rel >= 0.48) ||
			(rankIdx < 3 && g.IsClosureRequired && rel >= 0.35)
		var u float64
		if coreMember {
			effRel := math.Max(0.55, rel)
			u = math.Pow(effRel, 1.30) / math.Pow(1.0+0.40*float64(rankIdx), 1.05)
			isCoreKey[g.GroupKey] = true
			coreInfoMass += u
			if rankIdx < dslUpTo && rankIdx < len(dslLens) {
				coreTokNeed += dslLens[rankIdx]
			}
		} else if rel >= 0.30 && rankIdx < 8 {
			u = 0.08 * math.Pow(rel, 1.8) / math.Pow(1.0+0.60*float64(rankIdx), 1.35)
		} else {
			u = 0.0
		}
		if u > 0 {
			posGroupsTotal++
		}
		groupUtility[g.GroupKey] = u
		totalInfoMass += u
	}
	if coreInfoMass <= 0 {
		coreInfoMass = math.Max(1e-6, totalInfoMass)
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
	prevPosCovered := 0
	maxResEvTok := 0
	if tierMgr != nil {
		maxResEvTok = maxInt(0, tierMgr.MaxResidentTokens(salt)-len(prep.BaseTokens))
	}

	for _, b := range budgets {
		var fmtChosen RenderFormat
		var zA, zB []EquivalenceGroup
		var fullPrompt string
		var fullToks []int32
		var evTok int
		var withheld []string

		// Exact Dinkelbach Pareto pruning (CONTRA-040):
		// 1) If `prevMemo` already admitted 100% of closed facts (`len(withheld)==0`), OR
		// 2) In multi-budget `auto` mode (`len(budgets) > 1`), once `prevMemo` already covered 100% of positive-utility (`u > 0`)
		//    groups AND exceeded any live-resident L0/L1 KV prefix (`evTok >= maxResEvTok`), admitting additional `u == 0`
		//    noise distractors strictly increases Joules and monotonically reduces `pCorrect` via Lost-in-the-Middle dilution!
		canParetoPrune := len(budgets) > 1 && prevMemo != nil && posGroupsTotal > 0 &&
			prevPosCovered >= posGroupsTotal && prevMemo.evTok >= maxResEvTok && (b < 0 || b > prevMemo.evTok)

		if (prevMemo != nil && len(prevMemo.withheld) == 0 && (b < 0 || (prevMaxNeed >= 0 && b >= prevMaxNeed))) || canParetoPrune {
			fmtChosen = prevMemo.fmt
			zA = prevMemo.zA
			zB = prevMemo.zB
			fullPrompt = prevMemo.prompt
			fullToks = prevMemo.toks
			evTok = prevMemo.evTok
			withheld = prevMemo.withheld
		} else {
			fmtChosen, zA, zB, fullPrompt, fullToks, evTok, withheld, err = SelectOptimalFormatAndGroups(
				ctx, rt, tierMgr, salt, groups, query, b, requestedFormat, prep,
			)
			if err != nil {
				return DinkelbachPlanOutput{}, err
			}
			posCnt := 0
			for _, g := range zA {
				if groupUtility[g.GroupKey] > 0 {
					posCnt++
				}
			}
			for _, g := range zB {
				if groupUtility[g.GroupKey] > 0 {
					posCnt++
				}
			}
			if len(withheld) == 0 || (len(budgets) > 1 && posGroupsTotal > 0 && posCnt >= posGroupsTotal) {
				prevMemo = &memoPlan{fmt: fmtChosen, zA: zA, zB: zB, prompt: fullPrompt, toks: fullToks, evTok: evTok, withheld: withheld}
				prevMaxNeed = evTok
				prevPosCovered = posCnt
			}
		}

		admittedCount := 0
		var coreCovered, totalCovered float64
		var digests []string
		for _, g := range append(append([]EquivalenceGroup(nil), zA...), zB...) {
			u := groupUtility[g.GroupKey]
			totalCovered += u
			if isCoreKey[g.GroupKey] {
				coreCovered += u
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
			effCov := 0.94*coreCov + 0.06*tailCov
			// Lost-in-the-Middle distractor dilution penalty once evidence exceeds core cluster need + 128 tokens.
			dilutionPivot := maxInt(512, coreTokNeed+128)
			dilution := 0.0
			if evTok > dilutionPivot {
				dilution = 0.024 * math.Log2(float64(evTok)/float64(dilutionPivot))
			}
			pCorrect = math.Max(0.05, math.Min(0.995, 0.08+0.915*math.Pow(effCov, 0.85)-dilution))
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
	qualityFloor := maxAcc * 0.945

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
			res = kvtier.ResidencyMatch{BestL0SlotID: -1, IdleSlotID: 0, EmptySlotID: 0, LRUEvictSlotID: -1}
		}

		prep.mu.Lock()
		boilerLen := len(prep.HeaderPrefixTokens[r.fmt])
		prep.mu.Unlock()
		if boilerLen <= 0 {
			boilerLen = len(prep.BaseTokens) / 2
		}

		// Boilerplate-aware multi-slot topic-cluster routing (CONTRA-037):
		// Require actual Zone-A evidence token overlap (`>= boilerLen + 12`) to claim an L0 affinity hit;
		// otherwise allocate an ABSENT empty slot first (or recycle the oldest LRU non-matching slot)
		// so universal system-preamble boilerplate never collapses an N-slot server onto Slot 0!
		hasEvidenceAffinity := res.BestL0SlotID >= 0 && (res.L0ReusableTokens >= boilerLen+12 || (len(r.zA) == 0 && res.L0ReusableTokens > 0))
		effL0Reuse := res.L0ReusableTokens
		targetSlot := res.BestL0SlotID
		if !hasEvidenceAffinity {
			effL0Reuse = 0
			if res.EmptySlotID >= 0 {
				targetSlot = res.EmptySlotID
			} else if res.LRUEvictSlotID >= 0 {
				targetSlot = res.LRUEvictSlotID
			} else if res.BestL0SlotID >= 0 {
				// Single-slot server (`-np 1` e.g. DGX Spark) or only 1 READY slot: reuse that slot's boilerplate LCP!
				effL0Reuse = res.L0ReusableTokens
				targetSlot = res.BestL0SlotID
			} else {
				targetSlot = -1
			}
		}

		effL1Reuse := res.L1ReusableTokens
		if effL1Reuse < boilerLen+12 {
			effL1Reuse = 0
		}
		effL2Reuse := res.L2ReusableTokens
		if effL2Reuse < boilerLen+12 {
			effL2Reuse = 0
		}

		be, bErr := kvtier.EvaluateBreakEven(spec, hw, kvtier.BreakEvenInput{
			TotalTokens:             len(r.toks),
			CompactFreshTokens:      len(r.toks),
			L0ReusableTokens:        effL0Reuse,
			L1ReusableTokens:        effL1Reuse,
			L2ReusableTokens:        effL2Reuse,
			ExpectedDecodeSteps:     effDecodeSteps,
			SearchWindowMs:          2.0,
			SpeculativeHitProb:      0.85,
			UMAActiveDecodeConflict: umaActiveDecode,
			PhysicalRestoreEnabled:  physicalRestoreEnabled && (res.L1SnapshotFile != "" || res.L2SnapshotFile != ""),
			IdleStagingSlotFree:     res.IdleSlotID >= 0,
		})
		if bErr != nil {
			return DinkelbachPlanOutput{}, bErr
		}

		kvReadSec := (float64(effDecodeSteps) * float64(len(r.toks)) * ptBytes) / math.Max(1e9, hw.HBMBandwidthBytesPerS)
		baseDecodeSec := float64(effDecodeSteps) * (decodeBaseMs / 1000.0)
		decodeJ := (baseDecodeSec + kvReadSec) * hw.DecodePowerWatts
		totalJ := 0.02 + be.ChosenJoules + decodeJ
		jca := totalJ / math.Max(0.01, r.pCorrect)

		rawJoules[idx] = totalJ
		rawAcc[idx] = r.pCorrect

		if be.ChosenAction == kvtier.ActionRestoreL1 || be.ChosenAction == kvtier.ActionRestoreL2 || be.ChosenAction == kvtier.ActionPreWarmSlot {
			if res.IdleSlotID >= 0 {
				targetSlot = res.IdleSlotID
			}
		}

		zoneAWrapped := ""
		if len(r.zA) > 0 {
			leadSupp := make([]EquivalenceGroup, 0, len(r.zA))
			for _, g := range r.zA {
				if !isCoreKey[g.GroupKey] {
					leadSupp = append(leadSupp, g)
				} else {
					break
				}
			}
			if len(leadSupp) >= 2 {
				anchorN := len(leadSupp)
				if anchorN >= 6 {
					anchorN = len(leadSupp) - 2
				} else if anchorN >= 3 {
					anchorN = len(leadSupp) - 1
				}
				zoneAWrapped = prep.Envelope.WrapPrefix(RenderZoneAPrefixOnly(leadSupp[:anchorN], r.fmt))
			} else {
				coreZA := make([]EquivalenceGroup, 0, len(r.zA))
				for _, g := range r.zA {
					if isCoreKey[g.GroupKey] {
						coreZA = append(coreZA, g)
					} else {
						break
					}
				}
				if len(coreZA) == 0 {
					coreZA = r.zA
				}
				if len(coreZA) == len(r.zA) {
					nextDelimiter := "\n[QUERY]\n"
					if len(r.zB) > 0 {
						nextDelimiter = "[ZONE_B:ADAPTIVE_DELTA]\n"
					}
					zoneAWrapped = prep.Envelope.WrapPrefix(RenderZoneAPrefixOnly(coreZA, r.fmt) + nextDelimiter)
				} else {
					// Core head prefix ends cleanly before supplemental tail groups inside Zone A!
					zoneAWrapped = prep.Envelope.WrapPrefix(RenderZoneAPrefixOnly(coreZA, r.fmt))
				}
			}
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

	if candidates[bestIdx].ZoneAPrefixWrapped != "" {
		if zToks, zErr := rt.Tokenize(ctx, candidates[bestIdx].ZoneAPrefixWrapped, true); zErr == nil {
			candidates[bestIdx].ZoneAPrefixTokens = zToks
		}
	}

	return DinkelbachPlanOutput{
		Optimal:          candidates[bestIdx],
		LambdaStarJCA:    math.Round(lambda*10000.0) / 10000.0,
		Iterations:       iters,
		EvaluatedBudgets: candidates,
	}, nil
}
