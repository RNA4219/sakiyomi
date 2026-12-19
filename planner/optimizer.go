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
	EvidenceTokens      int                     `json:"evidence_tokens"`
	TotalPromptTokens   int                     `json:"total_prompt_tokens"` // T_total
	ReusableKVTokens    int                     `json:"reusable_kv_tokens"`  // T_reuse
	NewPrefillTokens    int                     `json:"new_prefill_tokens"`  // T_new
	TargetSlotID        int                     `json:"target_slot_id"`
	BreakEven           kvtier.BreakEvenDecision `json:"breakeven"`
	EstimatedAccuracy   float64                 `json:"estimated_accuracy"`
	EstimatedTotalJoule float64                 `json:"estimated_total_joules"`
	EstimatedJCA        float64                 `json:"estimated_joules_per_correct"`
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

// OptimizeDinkelbachJCA evaluates the context budget ladder and solves `min [E(x) - lambda * P_correct(x)] = 0`
// via iterative Dinkelbach fractional programming, explicitly balancing coverage, tier KV reuse, and decode bandwidth tax.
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
		expectedDecodeSteps = 48
	}
	groups := BuildEquivalenceGroups(closedFacts, scoreByDigest)
	totalFacts := len(closedFacts)
	var totalRankMass float64
	for _, r := range closedFacts {
		sc := 1.0
		if scoreByDigest != nil && scoreByDigest[r.RevisionDigest] > 0 {
			sc = scoreByDigest[r.RevisionDigest]
		}
		totalRankMass += sc
	}

	candidates := make([]PlanCandidate, 0, len(budgets))
	for _, b := range budgets {
		fmtChosen, zA, zB, fullPrompt, fullToks, evTok, withheld, err := SelectOptimalFormatAndGroups(
			ctx, rt, tierMgr, salt, groups, query, b, requestedFormat,
		)
		if err != nil {
			return DinkelbachPlanOutput{}, err
		}
		var res kvtier.ResidencyMatch
		if tierMgr != nil {
			res = tierMgr.MatchBestPrefix(salt, fullToks)
		} else {
			res = kvtier.ResidencyMatch{BestL0SlotID: 0, IdleSlotID: 0}
		}

		be, err := kvtier.EvaluateBreakEven(spec, hw, kvtier.BreakEvenInput{
			TotalTokens:             len(fullToks),
			CompactFreshTokens:      len(fullToks),
			L0ReusableTokens:        res.L0ReusableTokens,
			L1ReusableTokens:        res.L1ReusableTokens,
			L2ReusableTokens:        res.L2ReusableTokens,
			ExpectedDecodeSteps:     expectedDecodeSteps,
			SearchWindowMs:          1.5,
			SpeculativeHitProb:      0.80,
			UMAActiveDecodeConflict: umaActiveDecode,
			PhysicalRestoreEnabled:  physicalRestoreEnabled,
			IdleStagingSlotFree:     res.IdleSlotID >= 0,
		})
		if err != nil {
			return DinkelbachPlanOutput{}, err
		}

		// Estimate coverage-driven correctness probability P_correct(S):
		// requires closed evidence coverage without bloat-induced Lost-in-the-Middle penalty.
		admittedCount := 0
		var admittedMass float64
		for _, g := range append(append([]EquivalenceGroup(nil), zA...), zB...) {
			for _, r := range g.Records {
				admittedCount++
				sc := 1.0
				if scoreByDigest != nil && scoreByDigest[r.RevisionDigest] > 0 {
					sc = scoreByDigest[r.RevisionDigest]
				}
				admittedMass += sc
			}
		}
		var pCorrect float64
		if totalFacts == 0 {
			pCorrect = 0.90 // pure abstention / parametric query with 0 required facts
		} else if admittedCount == 0 {
			pCorrect = 0.05 // fail-closed abstention floor when budget < K_min
		} else {
			cov := admittedMass / math.Max(1e-9, totalRankMass)
			// Slight attention-dilution penalty past 4096 evidence tokens (`Lost in the Middle`).
			dilution := 0.0
			if evTok > 2048 {
				dilution = 0.015 * math.Log2(float64(evTok)/2048.0)
			}
			pCorrect = math.Max(0.05, math.Min(0.995, 0.08+0.915*math.Pow(cov, 0.85)-dilution))
		}

		// Total system Joules = CPU search/plan (~0.03 J in-process) + chosen prefill/restore Joules + decode Joules (including visible KV read bytes per step!).
		ptBytes, _, _ := spec.BytesPerToken()
		kvDecodeReadSec := (float64(expectedDecodeSteps) * float64(len(fullToks)) * ptBytes) / math.Max(1e9, hw.HBMBandwidthBytesPerS)
		baseDecodeSec := float64(expectedDecodeSteps) * 0.014
		decodeJoules := (baseDecodeSec + kvDecodeReadSec) * hw.DecodePowerWatts
		totalJ := 0.03 + be.ChosenJoules + decodeJoules
		jca := totalJ / math.Max(0.01, pCorrect)

		targetSlot := res.BestL0SlotID
		if targetSlot < 0 {
			if res.IdleSlotID >= 0 {
				targetSlot = res.IdleSlotID
			} else {
				targetSlot = 0
			}
		}

		candidates = append(candidates, PlanCandidate{
			BudgetTokens:        b,
			Format:              fmtChosen,
			AdmittedFactCount:   admittedCount,
			TotalClosedFacts:    totalFacts,
			WithheldFactIDs:     withheld,
			EvidenceTokens:      evTok,
			TotalPromptTokens:   len(fullToks),
			ReusableKVTokens:    be.ReusableTokens,
			NewPrefillTokens:    be.NewPrefillTokens,
			TargetSlotID:        targetSlot,
			BreakEven:           be,
			EstimatedAccuracy:   math.Round(pCorrect*10000.0) / 10000.0,
			EstimatedTotalJoule: math.Round(totalJ*10000.0) / 10000.0,
			EstimatedJCA:        math.Round(jca*10000.0) / 10000.0,
			Prompt:              fullPrompt,
			PromptTokens:        fullToks,
		})
	}

	// Enforce quality floor (`>= 98%` of best achievable estimated accuracy across budgets) before Dinkelbach JCA minimization.
	maxAcc := 0.0
	for _, c := range candidates {
		if c.EstimatedAccuracy > maxAcc {
			maxAcc = c.EstimatedAccuracy
		}
	}
	qualityFloor := maxAcc * 0.98

	// Iterative Dinkelbach root-finding: x_{t+1} = argmin_{x: P(x)>=q_min} [E(x) - lambda_t * P(x)].
	bestIdx := len(candidates) - 1
	for i, c := range candidates {
		if c.EstimatedAccuracy >= qualityFloor {
			bestIdx = i
			break
		}
	}
	lambda := candidates[bestIdx].EstimatedTotalJoule / math.Max(0.01, candidates[bestIdx].EstimatedAccuracy)
	iters := 0
	for iters < 8 {
		iters++
		nextIdx := bestIdx
		minResidual := math.Inf(1)
		for i, c := range candidates {
			if c.EstimatedAccuracy+1e-9 < qualityFloor {
				continue
			}
			residual := c.EstimatedTotalJoule - lambda*c.EstimatedAccuracy
			if residual < minResidual-1e-9 {
				minResidual = residual
				nextIdx = i
			}
		}
		newLambda := candidates[nextIdx].EstimatedTotalJoule / math.Max(0.01, candidates[nextIdx].EstimatedAccuracy)
		bestIdx = nextIdx
		if math.Abs(newLambda-lambda) < 1e-6 {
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
