package delta

import (
	"github.com/RNA4219/sakiyomi/kvtier"
)

// Strategy identifies how a knowledge update or prompt edit affects cached KV state.
type Strategy string

const (
	StrategyEarlyCutoffNoOp      Strategy = "salsa_early_cutoff_noop"
	StrategyBoundedWindowRepair  Strategy = "selective_contiguous_window_repair"
	StrategyCausalSuffixTruncate Strategy = "causal_prefix_truncate_and_suffix_recompute"
)

const (
	defaultRepairTrailTokens      = 32
	maxSafeDownstreamReasonTokens = 250
)

// RecomputePlan describes the exact token & block recomputation range after a knowledge update.
type RecomputePlan struct {
	Strategy               Strategy `json:"strategy"`
	TotalNewTokens         int      `json:"total_new_tokens"`
	DivergenceTokenIndex   int      `json:"divergence_token_index"`
	DivergenceBlockIndex   int      `json:"divergence_block_index"`
	MutatedBlockHash       string   `json:"mutated_block_hash,omitempty"`
	PreservedPrefixTokens  int      `json:"preserved_prefix_tokens"`  // Contiguous causal prefix [0..firstDiff)
	PreservedSuffixTokens  int      `json:"preserved_suffix_tokens"`  // Unrecomputed suffix [winEnd..N) under subspan repair
	RecomputeTokens        int      `json:"recompute_tokens"`         // T_new
	RepairWindowStart      int      `json:"repair_window_start"`
	RepairWindowEnd        int      `json:"repair_window_end"`
	DownstreamTokens       int      `json:"downstream_tokens"`
	PositionShiftDelta     int      `json:"position_shift_delta"`
	InvalidatedBlocksCount int      `json:"invalidated_blocks_count"`
	TruncatedVRAMSlots     []int    `json:"truncated_vram_slots,omitempty"`
	Reason                 string   `json:"reason"`
}

// PlanInput bundles old vs updated token sequences and runtime capabilities for delta evaluation.
type PlanInput struct {
	Salt                        kvtier.ExecutionSalt
	Arch                        kvtier.Architecture
	BlockSize                   int
	OldRenderSignature          string
	NewRenderSignature          string
	OldPromptTokens             []int32
	NewPromptTokens             []int32
	RuntimeSupportsSubspanPatch bool
}

// PlanSelectiveUpdate computes the minimal safe KV invalidation and recomputation schedule:
// 1. Salsa Early Cutoff: if rendered canonical tokens are identical (e.g. provenance/audit metadata edit), 0 KV blocks invalidate.
// 2. Bounded Contiguous Window Repair (`edit_span + 32`): allowed ONLY on custom subspan-capable runtimes when
//    `PositionShiftDelta == 0` (zero RoPE phase shift), `Arch != ArchHybridSSM`, and `DownstreamTokens < 250`.
// 3. Fail-Closed Causal Suffix Truncation: prunes `tierMgr` at the exact diverged block `k_div` and re-prefills `[k_div*B .. N)`.
func PlanSelectiveUpdate(tierMgr *kvtier.Manager, in PlanInput) RecomputePlan {
	blockSize := in.BlockSize
	if blockSize <= 0 {
		blockSize = 16
	}
	nOld := len(in.OldPromptTokens)
	nNew := len(in.NewPromptTokens)

	// 1. Salsa 4-layer dependency early cutoff: unchanged rendered token sequence preserves 100% of physical KV.
	if (in.OldRenderSignature != "" && in.OldRenderSignature == in.NewRenderSignature && equalInt32(in.OldPromptTokens, in.NewPromptTokens)) ||
		(nOld > 0 && equalInt32(in.OldPromptTokens, in.NewPromptTokens)) {
		return RecomputePlan{
			Strategy:              StrategyEarlyCutoffNoOp,
			TotalNewTokens:        nNew,
			DivergenceTokenIndex:  nNew,
			DivergenceBlockIndex:  nNew / blockSize,
			PreservedPrefixTokens: nNew,
			RecomputeTokens:       0,
			Reason:                "rendered token sequence unchanged; Salsa early cutoff preserved 100% of cached KV",
		}
	}

	// Locate first causal token divergence and last differing suffix alignment.
	firstDiff := 0
	minLen := nOld
	if nNew < minLen {
		minLen = nNew
	}
	for firstDiff < minLen && in.OldPromptTokens[firstDiff] == in.NewPromptTokens[firstDiff] {
		firstDiff++
	}

	posShift := nNew - nOld
	editEndNew := nNew
	if posShift == 0 {
		// Equal length: locate exact trailing identical suffix to measure downstream reasoning distance.
		idx := nNew - 1
		for idx >= firstDiff && in.OldPromptTokens[idx] == in.NewPromptTokens[idx] {
			idx--
		}
		editEndNew = idx + 1
	}
	downstream := nNew - editEndNew
	if downstream < 0 {
		downstream = 0
	}

	oldBlocks := kvtier.ComputeChainedBlockHashes(in.Salt, in.OldPromptTokens, blockSize)
	divBlock := firstDiff / blockSize
	mutatedHash := ""
	if divBlock < len(oldBlocks) {
		mutatedHash = oldBlocks[divBlock]
	}

	// Check strict safety gate for bounded contiguous edit-window repair (`[firstDiff, min(nNew, editEndNew + 32))`).
	canWindowRepair := in.RuntimeSupportsSubspanPatch &&
		in.Arch != kvtier.ArchHybridSSM &&
		posShift == 0 &&
		downstream > 0 &&
		downstream < maxSafeDownstreamReasonTokens

	if canWindowRepair {
		winEnd := editEndNew + defaultRepairTrailTokens
		if winEnd > nNew {
			winEnd = nNew
		}
		recomp := winEnd - firstDiff
		if recomp > 0 && recomp < nNew-(divBlock*blockSize) {
			return RecomputePlan{
				Strategy:              StrategyBoundedWindowRepair,
				TotalNewTokens:        nNew,
				DivergenceTokenIndex:  firstDiff,
				DivergenceBlockIndex:  divBlock,
				MutatedBlockHash:      mutatedHash,
				PreservedPrefixTokens: firstDiff,
				PreservedSuffixTokens: nNew - winEnd,
				RecomputeTokens:       recomp,
				RepairWindowStart:     firstDiff,
				RepairWindowEnd:       winEnd,
				DownstreamTokens:      downstream,
				PositionShiftDelta:    posShift,
				Reason:                "equal-length local edit within <250 downstream token boundary eligible for contiguous edit_span+32 repair",
			}
		}
	}

	// Default fail-closed path: invalidate diverged block subtree in tierMgr and recompute causal suffix from block boundary.
	var invBlocks []string
	var truncSlots []int
	if tierMgr != nil && mutatedHash != "" {
		invBlocks, truncSlots = tierMgr.InvalidateSubtree(mutatedHash)
	}
	preserved := divBlock * blockSize
	if preserved > nNew {
		preserved = firstDiff
	}
	recomp := nNew - preserved

	reason := "fail-closed exact causal prefix truncation to block boundary + suffix re-prefill"
	if in.Arch == kvtier.ArchHybridSSM {
		reason = "hybrid recurrent SSM architecture prohibits mid-sequence KV splicing; truncated to valid block boundary"
	} else if posShift != 0 {
		reason = "non-zero token length delta shifts RoPE phases; truncated to causal block boundary"
	} else if downstream >= maxSafeDownstreamReasonTokens {
		reason = "downstream reasoning distance >= 250 tokens exceeds local repair fidelity bound; full suffix recompute enforced"
	}

	return RecomputePlan{
		Strategy:               StrategyCausalSuffixTruncate,
		TotalNewTokens:         nNew,
		DivergenceTokenIndex:   firstDiff,
		DivergenceBlockIndex:   divBlock,
		MutatedBlockHash:       mutatedHash,
		PreservedPrefixTokens:  preserved,
		RecomputeTokens:        recomp,
		RepairWindowStart:      preserved,
		RepairWindowEnd:        nNew,
		DownstreamTokens:       downstream,
		PositionShiftDelta:     posShift,
		InvalidatedBlocksCount: len(invBlocks),
		TruncatedVRAMSlots:     truncSlots,
		Reason:                 reason,
	}
}

func equalInt32(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
