package prefetch

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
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
	PreWarmedTokens    int     `json:"prewarmed_tokens"`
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
		maxInFlightBytes = 256 * 1024 * 1024 // 256 MiB cap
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

// PredictNextStep returns the highest-probability registered successor step with a non-empty PromptPrefix.
func (s *Speculator) PredictNextStep(currentStep string) (nextStep string, prob float64, prefix string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	counts := s.transitions[currentStep]
	var total uint64
	type cand struct {
		id  string
		cnt uint64
	}
	var cands []cand
	for k, c := range counts {
		total += c
		cands = append(cands, cand{id: k, cnt: c})
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].cnt != cands[j].cnt {
			return cands[i].cnt > cands[j].cnt
		}
		return cands[i].id < cands[j].id
	})
	if total > 0 {
		for _, c := range cands {
			if nd, ok := s.dagNodes[c.id]; ok && nd.PromptPrefix != "" {
				return c.id, float64(c.cnt) / float64(total), nd.PromptPrefix
			}
		}
	}
	if nd, ok := s.dagNodes[currentStep]; ok && len(nd.NextSteps) > 0 {
		nexts := append([]string(nil), nd.NextSteps...)
		sort.Strings(nexts)
		for _, nid := range nexts {
			if target, exists := s.dagNodes[nid]; exists && target.PromptPrefix != "" {
				return nid, 1.0 / float64(len(nexts)), target.PromptPrefix
			}
		}
	}
	return "", 0, ""
}

// SpeculateAsync launches SpeculateDuringRetrieval in a background goroutine so CPU retrieval overlaps with KV restore/pre-warm.
func (s *Speculator) SpeculateAsync(
	ctx context.Context,
	stepID string,
	salt kvtier.ExecutionSalt,
	wrappedPrefix string,
	hitProbability float64,
	deadline time.Duration,
	snapshotFilename string,
) <-chan PrefetchOutcome {
	ch := make(chan PrefetchOutcome, 1)
	go func() {
		ch <- s.SpeculateDuringRetrieval(ctx, stepID, salt, wrappedPrefix, hitProbability, deadline, snapshotFilename)
	}()
	return ch
}

// SpeculateDuringRetrieval overlaps CPU retrieval or workflow step transition with gated L2->L1 block promotion
// and atomic epoch-isolated idle-slot KV snapshot restore or `n_predict=0` pre-warming.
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
		return PrefetchOutcome{StepID: stepID, SlotID: -1, HitProbability: hitProbability, SuppressedReason: "empty prefix or unconfigured runtime"}
	}
	if hitProbability <= 0 {
		return PrefetchOutcome{StepID: stepID, SlotID: -1, HitProbability: hitProbability, SuppressedReason: "non-positive hit probability"}
	}
	if deadline <= 0 {
		deadline = 5 * time.Second
	}
	pCtx, cancel := context.WithTimeout(ctx, deadline)
	defer cancel()

	caps, err := s.rt.ProbeCapabilities(pCtx)
	if err != nil {
		return PrefetchOutcome{StepID: stepID, SlotID: -1, HitProbability: hitProbability, SuppressedReason: "probe failed: " + err.Error()}
	}
	if s.hw.UnifiedMemory && caps.ActiveDecodeSlots > 0 {
		return PrefetchOutcome{
			StepID:           stepID,
			SlotID:           -1,
			HitProbability:   hitProbability,
			ElapsedMs:        elapsedMs(t0),
			SuppressedReason: "suppressed due to active UMA decode memory-bandwidth contention",
		}
	}

	toks, err := s.rt.Tokenize(pCtx, candidatePrefix, true)
	if err != nil || len(toks) == 0 {
		return PrefetchOutcome{StepID: stepID, SlotID: -1, HitProbability: hitProbability, SuppressedReason: "tokenize failed"}
	}

	res := s.tierMgr.MatchBestPrefix(salt, toks)
	if res.L0ReusableTokens >= len(toks) {
		return PrefetchOutcome{
			StepID:           stepID,
			Executed:         false,
			Action:           "already_l0_resident",
			SlotID:           res.BestL0SlotID,
			PreWarmedTokens:  res.L0ReusableTokens,
			HitProbability:   hitProbability,
			ElapsedMs:        elapsedMs(t0),
			SuppressedReason: "full prefix already resident in L0 VRAM slot",
		}
	}

	ptBytes, fixedBytes, fbErr := s.spec.BytesPerToken()
	if fbErr != nil {
		return PrefetchOutcome{StepID: stepID, SlotID: -1, HitProbability: hitProbability, SuppressedReason: fbErr.Error()}
	}
	// Reserve marginal attention KV bytes + amortized checkpoint footprint.
	estBytes := int64(math.Round(ptBytes*float64(len(toks)))) + int64(fixedBytes/4)
	if estBytes <= 0 {
		estBytes = int64(len(toks) * 64)
	}
	if !s.tryReserveInFlight(estBytes) {
		return PrefetchOutcome{
			StepID:           stepID,
			SlotID:           -1,
			HitProbability:   hitProbability,
			ElapsedMs:        elapsedMs(t0),
			SuppressedReason: "in-flight speculative byte cap reached",
		}
	}
	defer s.releaseInFlight(estBytes)

	// Determine true physical availability without fabricating L1 hits when L1 is empty:
	// - If an explicit `--slot-save-path` snapshotFilename or matching L2 snapshot exists, evaluate L2 physical restore.
	// - Otherwise, evaluate `ActionPreWarmSlot` on the token prefix length (`specReuse = len(toks)`).
	effSnapshot := snapshotFilename
	if effSnapshot == "" && res.L1SnapshotFile != "" {
		effSnapshot = res.L1SnapshotFile
	}
	if effSnapshot == "" && res.L2SnapshotFile != "" {
		effSnapshot = res.L2SnapshotFile
	}
	physRestore := caps.SlotSaveSupported && effSnapshot != ""

	l1Eval := res.L1ReusableTokens
	l2Eval := res.L2ReusableTokens
	if physRestore && l2Eval == 0 && l1Eval == 0 {
		l2Eval = len(toks)
	} else if !physRestore && l1Eval == 0 && l2Eval == 0 {
		// Pre-warm candidate tokens evaluated strictly through SpeculationAllowed energy-conserving gate.
		l1Eval = len(toks)
	}

	be, err := kvtier.EvaluateBreakEven(s.spec, s.hw, kvtier.BreakEvenInput{
		TotalTokens:             len(toks),
		CompactFreshTokens:      len(toks),
		L0ReusableTokens:        res.L0ReusableTokens,
		L1ReusableTokens:        l1Eval,
		L2ReusableTokens:        l2Eval,
		ExpectedDecodeSteps:     32,
		SearchWindowMs:          5.0,
		SpeculativeHitProb:      hitProbability,
		UMAActiveDecodeConflict: s.hw.UnifiedMemory && caps.ActiveDecodeSlots > 0,
		PhysicalRestoreEnabled:  physRestore,
		IdleStagingSlotFree:     res.IdleSlotID >= 0,
	})
	if err != nil {
		return PrefetchOutcome{StepID: stepID, SlotID: -1, HitProbability: hitProbability, SuppressedReason: err.Error()}
	}
	if !be.SpeculationAllowed {
		return PrefetchOutcome{
			StepID:           stepID,
			SlotID:           -1,
			HitProbability:   hitProbability,
			ElapsedMs:        elapsedMs(t0),
			SuppressedReason: fmt.Sprintf("rejected by dual time/Joule speculation gate (p=%.3f <= p_min_j=%.3f / p_min_t=%.3f)", hitProbability, be.SpeculationMinProbJoules, be.SpeculationMinProbTime),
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

	// Stage 2: Atomically claim an idle staging slot (zero TOCTOU race across concurrent workers!).
	slotID, epoch, cErr := s.tierMgr.ClaimIdleStagingSlot(res.BestL0SlotID)
	if cErr != nil {
		xferB := int64(math.Round(ptBytes * float64(promoted*res.BlockSize)))
		return PrefetchOutcome{
			StepID:           stepID,
			Executed:         promoted > 0,
			Action:           "l2_to_l1_only_no_idle_vram_slot",
			SlotID:           -1,
			PromotedBlocks:   promoted,
			BytesTransferred: xferB,
			HitProbability:   hitProbability,
			ElapsedMs:        elapsedMs(t0),
		}
	}

	actionName := "prewarm_idle_slot"
	var actualXferBytes int64
	if physRestore {
		actionName = "restore_slot_snapshot"
		if rErr := s.rt.RestoreSlotKV(pCtx, slotID, effSnapshot); rErr != nil {
			if isNotSupported501(rErr) {
				// HTTP 501 means server did not touch the slot at all: fall back to n_predict=0 pre-warm cleanly!
				actionName = "prewarm_idle_slot"
				if _, wErr := s.rt.PreWarmSlot(pCtx, slotID, candidatePrefix, toks); wErr != nil {
					if errors.Is(wErr, context.DeadlineExceeded) || errors.Is(wErr, context.Canceled) {
						s.tierMgr.AbortSlotStaging(slotID, epoch)
						return PrefetchOutcome{
							StepID:           stepID,
							SlotID:           slotID,
							Epoch:            epoch,
							HitProbability:   hitProbability,
							ElapsedMs:        elapsedMs(t0),
							SuppressedReason: "pre-warm deadline exceeded; staging aborted cleanly",
						}
					}
					_ = s.tierMgr.QuarantineSlot(slotID, wErr.Error())
					s.recordDiscarded(estBytes)
					return PrefetchOutcome{
						StepID:             stepID,
						Action:             actionName,
						SlotID:             slotID,
						Epoch:              epoch,
						HitProbability:     hitProbability,
						ElapsedMs:          elapsedMs(t0),
						SuppressedReason:   "pre-warm fallback failed, slot quarantined: " + wErr.Error(),
						QuarantinedOnError: true,
					}
				}
			} else if errors.Is(rErr, context.DeadlineExceeded) || errors.Is(rErr, context.Canceled) {
				// Partial restore interrupted by deadline -> quarantine slot until erased!
				_ = s.tierMgr.QuarantineSlot(slotID, "restore interrupted by deadline: "+rErr.Error())
				s.recordDiscarded(estBytes)
				return PrefetchOutcome{
					StepID:             stepID,
					Action:             actionName,
					SlotID:             slotID,
					Epoch:              epoch,
					HitProbability:     hitProbability,
					ElapsedMs:          elapsedMs(t0),
					SuppressedReason:   "restore timed out mid-flight, slot quarantined",
					QuarantinedOnError: true,
				}
			} else {
				_ = s.tierMgr.QuarantineSlot(slotID, rErr.Error())
				s.recordDiscarded(estBytes)
				return PrefetchOutcome{
					StepID:             stepID,
					Action:             actionName,
					SlotID:             slotID,
					Epoch:              epoch,
					HitProbability:     hitProbability,
					ElapsedMs:          elapsedMs(t0),
					SuppressedReason:   "restore failed, slot quarantined: " + rErr.Error(),
					QuarantinedOnError: true,
				}
			}
		} else {
			actualXferBytes = estBytes
		}
	} else {
		if _, wErr := s.rt.PreWarmSlot(pCtx, slotID, candidatePrefix, toks); wErr != nil {
			if errors.Is(wErr, context.DeadlineExceeded) || errors.Is(wErr, context.Canceled) {
				s.tierMgr.AbortSlotStaging(slotID, epoch)
				return PrefetchOutcome{
					StepID:           stepID,
					Action:           actionName,
					SlotID:           slotID,
					Epoch:            epoch,
					HitProbability:   hitProbability,
					ElapsedMs:        elapsedMs(t0),
					SuppressedReason: "pre-warm deadline exceeded; staging aborted without permanent quarantine",
				}
			}
			_ = s.tierMgr.QuarantineSlot(slotID, wErr.Error())
			s.recordDiscarded(estBytes)
			return PrefetchOutcome{
				StepID:             stepID,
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

	commitSnap := ""
	if actionName == "restore_slot_snapshot" {
		commitSnap = effSnapshot
	}
	if cErr := s.tierMgr.CommitSlotReady(slotID, epoch, salt, toks, commitSnap); cErr != nil {
		s.recordDiscarded(estBytes)
		return PrefetchOutcome{
			StepID:           stepID,
			Action:           actionName,
			SlotID:           slotID,
			Epoch:            epoch,
			HitProbability:   hitProbability,
			ElapsedMs:        elapsedMs(t0),
			SuppressedReason: cErr.Error(),
		}
	}

	// Register verified block manifests in L1 DRAM so subsequent prefix-tree planning sees warm blocks immediately.
	blocks := kvtier.ComputeChainedBlockHashes(salt, toks, res.BlockSize)
	prevH := ""
	perBlockJ := 0.25
	for i, bh := range blocks {
		st := i * res.BlockSize
		en := st + res.BlockSize
		if en > len(toks) {
			break
		}
		manifest := []byte(fmt.Sprintf(`{"parent":%q,"snapshot":%q}`, prevH, commitSnap))
		_, _ = s.tierMgr.PutL1Block(salt, bh, prevH, toks[st:en], manifest, perBlockJ, commitSnap)
		prevH = bh
	}

	return PrefetchOutcome{
		StepID:           stepID,
		Executed:         true,
		Action:           actionName,
		SlotID:           slotID,
		Epoch:            epoch,
		PreWarmedTokens:  len(toks),
		PromotedBlocks:   promoted,
		BytesTransferred: actualXferBytes, // 0 for pure GPU compute pre-warm, >0 for physical DMA/NVMe restore!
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
	return strings.Contains(msg, "status 501") || strings.Contains(msg, "not_supported_error")
}
