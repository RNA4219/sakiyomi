package prefetch

import (
	"context"
	"math"
	"sort"
	"sync"
	"time"

	"github.com/RNA4219/sakiyomi/connector"
	"github.com/RNA4219/sakiyomi/kvtier"
)

// WorkflowNode models a step in an agentic workflow DAG for KVFlow-style horizon lookahead.
type WorkflowNode struct {
	StepID       string   `json:"step_id"`
	NextSteps    []string `json:"next_steps,omitempty"`
	CanonicalKey string   `json:"canonical_key"`
	PromptPrefix string   `json:"prompt_prefix"`
}

// PrefetchOutcome records every speculative check, gating decision, and quarantine/fallback event.
type PrefetchOutcome struct {
	StepID             string  `json:"step_id"`
	Executed           bool    `json:"executed"`
	Action             string  `json:"action"`
	SlotID             int     `json:"slot_id"`
	Epoch              uint64  `json:"epoch"`
	PromotedBlocks     int     `json:"promoted_blocks"`
	BytesTransferred   int64   `json:"bytes_transferred"`
	HitProbability     float64 `json:"hit_probability"`
	ElapsedMs          float64 `json:"elapsed_ms"`
	SuppressedReason   string  `json:"suppressed_reason,omitempty"`
	QuarantinedOnError bool    `json:"quarantined_on_error,omitempty"`
}

// Speculator coordinates confidence-gated, byte-capped asynchronous KV prefetching during CPU search
// and between multi-step agent transitions without polluting active foreground slots.
type Speculator struct {
	mu               sync.Mutex
	tierMgr          *kvtier.Manager
	rt               connector.Runtime
	spec             kvtier.ModelKVSpec
	hw               kvtier.HardwareProfile
	maxInFlightBytes int64
	inFlightBytes    int64
	transitions      map[string]map[string]uint64
	dagNodes         map[string]WorkflowNode
	totalDiscardedB  int64
}

// NewSpeculator creates a bounded speculative KV prefetcher.
func NewSpeculator(tierMgr *kvtier.Manager, rt connector.Runtime, spec kvtier.ModelKVSpec, hw kvtier.HardwareProfile, maxInFlightBytes int64) *Speculator {
	if maxInFlightBytes <= 0 {
		maxInFlightBytes = 128 * 1024 * 1024 // 128 MiB cap
	}
	return &Speculator{
		tierMgr:          tierMgr,
		rt:               rt,
		spec:             spec,
		hw:               hw,
		maxInFlightBytes: maxInFlightBytes,
		transitions:      make(map[string]map[string]uint64),
		dagNodes:         make(map[string]WorkflowNode),
	}
}

// RegisterWorkflowNode registers an agent workflow step for step-distance horizon propagation.
func (s *Speculator) RegisterWorkflowNode(node WorkflowNode) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.dagNodes[node.StepID] = node
}

// RecordTransition updates empirical step-to-step transition counts for online next-action prediction.
func (s *Speculator) RecordTransition(fromStep, toStep string) {
	if fromStep == "" || toStep == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.transitions[fromStep] == nil {
		s.transitions[fromStep] = make(map[string]uint64)
	}
	s.transitions[fromStep][toStep]++
}

// ComputeStepHorizons computes shortest execution-step distance `horizon(u)` from currentStep across the registered DAG.
func (s *Speculator) ComputeStepHorizons(currentStep string) map[string]int {
	s.mu.Lock()
	defer s.mu.Unlock()
	dist := map[string]int{currentStep: 0}
	queue := []string{currentStep}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		nd, ok := s.dagNodes[u]
		if !ok {
			continue
		}
		for _, nxt := range nd.NextSteps {
			if _, seen := dist[nxt]; !seen {
				dist[nxt] = dist[u] + 1
				queue = append(queue, nxt)
			}
		}
	}
	return dist
}

// PredictNextStep returns the highest-probability successor step and its empirical transition probability.
func (s *Speculator) PredictNextStep(currentStep string) (nextStep string, prob float64, prefix string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	counts := s.transitions[currentStep]
	var total uint64
	var best string
	var bestCnt uint64
	for k, c := range counts {
		total += c
		if c > bestCnt || (c == bestCnt && (best == "" || k < best)) {
			bestCnt = c
			best = k
		}
	}
	if total > 0 && best != "" {
		nd := s.dagNodes[best]
		return best, float64(bestCnt) / float64(total), nd.PromptPrefix
	}
	if nd, ok := s.dagNodes[currentStep]; ok && len(nd.NextSteps) > 0 {
		nexts := append([]string(nil), nd.NextSteps...)
		sort.Strings(nexts)
		target := s.dagNodes[nexts[0]]
		return nexts[0], 1.0 / float64(len(nexts)), target.PromptPrefix
	}
	return "", 0, ""
}

// SpeculateDuringRetrieval overlaps CPU retrieval or workflow step transition with gated L2->L1 block promotion
// and epoch-isolated idle-slot KV restore or `n_predict=0` pre-warming.
func (s *Speculator) SpeculateDuringRetrieval(
	ctx context.Context,
	stepID string,
	salt kvtier.ExecutionSalt,
	candidatePrefix string,
	hitProbability float64,
	deadline time.Duration,
	snapshotFilename string,
) PrefetchOutcome {
	t0 := time.Now()
	if candidatePrefix == "" || s.tierMgr == nil || s.rt == nil {
		return PrefetchOutcome{StepID: stepID, HitProbability: hitProbability, SuppressedReason: "empty prefix or unconfigured runtime"}
	}
	if deadline <= 0 {
		deadline = 500 * time.Millisecond
	}
	pCtx, cancel := context.WithTimeout(ctx, deadline)
	defer cancel()

	caps, err := s.rt.ProbeCapabilities(pCtx)
	if err != nil {
		return PrefetchOutcome{StepID: stepID, HitProbability: hitProbability, SuppressedReason: "probe failed: " + err.Error()}
	}
	if s.hw.UnifiedMemory && caps.ActiveDecodeSlots > 0 {
		return PrefetchOutcome{
			StepID:           stepID,
			HitProbability:   hitProbability,
			SuppressedReason: "suppressed due to active UMA decode memory-bandwidth contention",
		}
	}

	toks, err := s.rt.Tokenize(pCtx, candidatePrefix, true)
	if err != nil || len(toks) == 0 {
		return PrefetchOutcome{StepID: stepID, HitProbability: hitProbability, SuppressedReason: "tokenize failed"}
	}

	res := s.tierMgr.MatchBestPrefix(salt, toks)
	if res.L0ReusableTokens >= len(toks) {
		return PrefetchOutcome{
			StepID:           stepID,
			Executed:         false,
			Action:           "already_l0_resident",
			SlotID:           res.BestL0SlotID,
			HitProbability:   hitProbability,
			ElapsedMs:        elapsedMs(t0),
			SuppressedReason: "full prefix already resident in L0 VRAM slot",
		}
	}

	estBytes, fbErr := s.spec.FootprintBytes(len(toks))
	if fbErr != nil || estBytes <= 0 {
		reason := "invalid model KV footprint"
		if fbErr != nil {
			reason = fbErr.Error()
		}
		return PrefetchOutcome{StepID: stepID, HitProbability: hitProbability, SuppressedReason: reason}
	}
	if !s.tryReserveInFlight(estBytes) {
		return PrefetchOutcome{
			StepID:           stepID,
			HitProbability:   hitProbability,
			SuppressedReason: "in-flight speculative byte cap reached",
		}
	}
	defer s.releaseInFlight(estBytes)

	// Evaluate dual Time + Joule break-even gate `p > (M + G) / (S + M)`.
	l1Cand := res.L1ReusableTokens
	if l1Cand == 0 && snapshotFilename != "" {
		l1Cand = len(toks)
	}
	if l1Cand == 0 && len(toks) > s.hw.RidgeTokens {
		l1Cand = len(toks)
	}
	be, err := kvtier.EvaluateBreakEven(s.spec, s.hw, kvtier.BreakEvenInput{
		TotalTokens:             len(toks),
		CompactFreshTokens:      len(toks),
		L0ReusableTokens:        res.L0ReusableTokens,
		L1ReusableTokens:        l1Cand,
		L2ReusableTokens:        res.L2ReusableTokens,
		ExpectedDecodeSteps:     32,
		SearchWindowMs:          2.5,
		SpeculativeHitProb:      hitProbability,
		UMAActiveDecodeConflict: s.hw.UnifiedMemory && caps.ActiveDecodeSlots > 0,
		PhysicalRestoreEnabled:  caps.SlotSaveSupported && snapshotFilename != "",
		IdleStagingSlotFree:     res.IdleSlotID >= 0,
	})
	if err != nil {
		return PrefetchOutcome{StepID: stepID, HitProbability: hitProbability, SuppressedReason: err.Error()}
	}
	if !be.SpeculationAllowed && be.ChosenAction != kvtier.ActionRestoreL1 && be.ChosenAction != kvtier.ActionRestoreL2 {
		return PrefetchOutcome{
			StepID:           stepID,
			HitProbability:   hitProbability,
			ElapsedMs:        elapsedMs(t0),
			SuppressedReason: "rejected by dual time/Joule speculation threshold p <= (M+G)/(S+M)",
		}
	}

	// Stage 1: Promote any L2 NVMe blocks missing from L1 DRAM with cryptographic verification.
	promoted := 0
	for _, bh := range res.MatchedBlocksL2 {
		inL1 := false
		for _, h1 := range res.MatchedBlocksL1 {
			if h1 == bh {
				inL1 = true
				break
			}
		}
		if !inL1 {
			if pErr := s.tierMgr.PromoteL2ToL1(salt, bh); pErr == nil {
				promoted++
			}
		}
	}

	if res.IdleSlotID < 0 {
		blockBytes, _ := s.spec.FootprintBytes(promoted * res.BlockSize)
		return PrefetchOutcome{
			StepID:           stepID,
			Executed:         promoted > 0,
			Action:           "l2_to_l1_only_no_idle_vram_slot",
			SlotID:           -1,
			PromotedBlocks:   promoted,
			BytesTransferred: blockBytes,
			HitProbability:   hitProbability,
			ElapsedMs:        elapsedMs(t0),
		}
	}

	// Stage 2: Acquire monotonic epoch lease on idle staging slot to prevent TOCTOU races.
	slotID := res.IdleSlotID
	epoch, err := s.tierMgr.BeginSlotStaging(slotID)
	if err != nil {
		return PrefetchOutcome{StepID: stepID, HitProbability: hitProbability, SuppressedReason: err.Error()}
	}

	actionName := "prewarm_idle_slot"
	if caps.SlotSaveSupported && snapshotFilename != "" {
		actionName = "restore_slot_snapshot"
		if rErr := s.rt.RestoreSlotKV(pCtx, slotID, snapshotFilename); rErr != nil {
			// If server returned HTTP 501 (not_supported_error), slot state was untouched: fall back cleanly to n_predict=0 pre-warm.
			if isNotSupported501(rErr) {
				actionName = "prewarm_idle_slot"
				if _, wErr := s.rt.PreWarmSlot(pCtx, slotID, candidatePrefix); wErr != nil {
					_ = s.tierMgr.QuarantineSlot(slotID, wErr.Error())
					s.recordDiscarded(estBytes)
					return PrefetchOutcome{
						StepID:             stepID,
						Executed:           false,
						Action:             actionName,
						SlotID:             slotID,
						Epoch:              epoch,
						HitProbability:     hitProbability,
						ElapsedMs:          elapsedMs(t0),
						SuppressedReason:   "pre-warm fallback failed, slot quarantined: " + wErr.Error(),
						QuarantinedOnError: true,
					}
				}
			} else {
				_ = s.tierMgr.QuarantineSlot(slotID, rErr.Error())
				s.recordDiscarded(estBytes)
				return PrefetchOutcome{
					StepID:             stepID,
					Executed:           false,
					Action:             actionName,
					SlotID:             slotID,
					Epoch:              epoch,
					HitProbability:     hitProbability,
					ElapsedMs:          elapsedMs(t0),
					SuppressedReason:   "restore failed, slot quarantined: " + rErr.Error(),
					QuarantinedOnError: true,
				}
			}
		}
	} else {
		if _, wErr := s.rt.PreWarmSlot(pCtx, slotID, candidatePrefix); wErr != nil {
			_ = s.tierMgr.QuarantineSlot(slotID, wErr.Error())
			s.recordDiscarded(estBytes)
			return PrefetchOutcome{
				StepID:             stepID,
				Executed:           false,
				Action:             actionName,
				SlotID:             slotID,
				Epoch:              epoch,
				HitProbability:     hitProbability,
				ElapsedMs:          elapsedMs(t0),
				SuppressedReason:   "pre-warm failed, slot quarantined: " + wErr.Error(),
				QuarantinedOnError: true,
			}
		}
	}

	// Commit READY strictly against matching epoch; if another controller superseded or quarantined the slot, fail closed!
	if cErr := s.tierMgr.CommitSlotReady(slotID, epoch, salt, toks, snapshotFilename); cErr != nil {
		s.recordDiscarded(estBytes)
		return PrefetchOutcome{
			StepID:           stepID,
			Executed:         false,
			Action:           actionName,
			SlotID:           slotID,
			Epoch:            epoch,
			HitProbability:   hitProbability,
			ElapsedMs:        elapsedMs(t0),
			SuppressedReason: cErr.Error(),
		}
	}

	return PrefetchOutcome{
		StepID:           stepID,
		Executed:         true,
		Action:           actionName,
		SlotID:           slotID,
		Epoch:            epoch,
		PromotedBlocks:   promoted,
		BytesTransferred: estBytes,
		HitProbability:   math.Round(hitProbability*10000.0) / 10000.0,
		ElapsedMs:        elapsedMs(t0),
	}
}

func (s *Speculator) tryReserveInFlight(b int64) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.inFlightBytes+b > s.maxInFlightBytes {
		return false
	}
	s.inFlightBytes += b
	return true
}

func (s *Speculator) releaseInFlight(b int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.inFlightBytes -= b
	if s.inFlightBytes < 0 {
		s.inFlightBytes = 0
	}
}

func (s *Speculator) recordDiscarded(b int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.totalDiscardedB += b
}

func elapsedMs(t0 time.Time) float64 {
	return math.Round(float64(time.Since(t0).Microseconds())) / 1000.0
}

func isNotSupported501(err error) bool {
	if err == nil {
		return false
	}
	msg := err.Error()
	return containsSub(msg, "status 501") || containsSub(msg, "not_supported_error")
}

func containsSub(s, sub string) bool {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}
