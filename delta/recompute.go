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
	PreservedPrefixTokens  int      `json:"preserved_prefix_tokens"` // Contiguous causal prefix [0..firstDiff)
	PreservedSuffixTokens  int      `json:"preserved_suffix_tokens"` // Unrecomputed suffix [winEnd..N) under subspan repair
	RecomputeTokens        int      `json:"recompute_tokens"`        // T_new
	RepairWindowStart      int      `json:"repair_window_start"`
	RepairWindowEnd        int      `json:"repair_window_end"`
	DownstreamTokens       int      `json:"downstream_tokens"`
	PositionShiftDelta     int      `json:"position_shift_delta"`
	InvalidatedBlocksCount int      `json:"invalidated_blocks_count"`
	TruncatedVRAMSlots     []int    `json:"truncated_vram_slots,omitempty"`
	Reason                 string   `json:"reason"`
}

// PlanInput bundles old vs updated token sequences, execution salts, query span index, and runtime capabilities.
type PlanInput struct {
	Salt                        kvtier.ExecutionSalt
	NewSalt                     kvtier.ExecutionSalt
	Arch                        kvtier.Architecture
	BlockSize                   int
	OldRenderSignature          string
	NewRenderSignature          string
	OldPromptTokens             []int32
	NewPromptTokens             []int32
	QueryStartTokenIndex        int // Start index of trailing [QUERY] tokens; window repair MUST NOT leave [QUERY] stale!
	RuntimeSupportsSubspanPatch bool
}

// PlanSelectiveUpdate computes the minimal safe KV invalidation and recomputation schedule:
//  1. Salsa Early Cutoff: if execution salt AND rendered canonical tokens are identical, 0 KV blocks invalidate.
//  2. Bounded Contiguous Window Repair (`edit_span + 32`): allowed ONLY on subspan-capable non-SSM runtimes when
//     `PositionShiftDelta == 0` (zero RoPE phase shift), single contiguous edit span, `DownstreamTokens < 250`,
//     AND trailing `[QUERY]` tokens are either inside the recomputed window or absent (`Semantic Shadowing` guard).
//     Even when window repair is chosen, exact-prefix hashes from `divBlock` onward are invalidated in `tierMgr`!
//  3. Fail-Closed Causal Suffix Truncation: prunes `tierMgr` (including sub-block tail slots) and re-prefills `[k_div*B .. N)`.
func PlanSelectiveUpdate(tierMgr *kvtier.Manager, in PlanInput) RecomputePlan {
	blockSize := in.BlockSize
	if blockSize <= 0 {
		blockSize = 16
	}
	nOld := len(in.OldPromptTokens)
	nNew := len(in.NewPromptTokens)

	effNewSalt := in.NewSalt
	if (effNewSalt == kvtier.ExecutionSalt{}) {
		effNewSalt = in.Salt
	}
	saltChanged := in.Salt.Digest() != effNewSalt.Digest()

	// 0. If execution salt changed (model, template, quantization, or security scope), full invalidation is mandatory!
	if saltChanged {
		oldBlocks := kvtier.ComputeChainedBlockHashes(in.Salt, in.OldPromptTokens, blockSize)
		var invBlocks []string
		var truncSlots []int
		if tierMgr != nil {
			if len(oldBlocks) > 0 {
				invBlocks, truncSlots = tierMgr.InvalidateSubtree(oldBlocks[0])
			} else {
				truncSlots = tierMgr.TruncateSlotsAtToken(in.Salt, 0, false)
			}
		}
		return RecomputePlan{
			Strategy:               StrategyCausalSuffixTruncate,
			TotalNewTokens:         nNew,
			DivergenceTokenIndex:   0,
			DivergenceBlockIndex:   0,
			PreservedPrefixTokens:  0,
			RecomputeTokens:        nNew,
			RepairWindowStart:      0,
			RepairWindowEnd:        nNew,
			DownstreamTokens:       nNew,
			PositionShiftDelta:     nNew - nOld,
			InvalidatedBlocksCount: len(invBlocks),
			TruncatedVRAMSlots:     truncSlots,
			Reason:                 "execution salt changed (scope/model/quantization/template); full causal invalidation enforced",
		}
	}

	// 1. Salsa 4-layer dependency early cutoff: unchanged salt + unchanged rendered token sequence preserves 100% of KV.
	if (in.OldRenderSignature != "" && in.OldRenderSignature == in.NewRenderSignature && equalInt32(in.OldPromptTokens, in.NewPromptTokens)) ||
		(nOld > 0 && equalInt32(in.OldPromptTokens, in.NewPromptTokens)) {
		return RecomputePlan{
			Strategy:              StrategyEarlyCutoffNoOp,
			TotalNewTokens:        nNew,
			DivergenceTokenIndex:  nNew,
			DivergenceBlockIndex:  nNew / blockSize,
			PreservedPrefixTokens: nNew,
			RecomputeTokens:       0,
			Reason:                "rendered token sequence and execution salt unchanged; Salsa early cutoff preserved 100% of cached KV",
		}
	}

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
	singleContiguousEdit := false
	if posShift == 0 {
		idx := nNew - 1
		for idx >= firstDiff && in.OldPromptTokens[idx] == in.NewPromptTokens[idx] {
			idx--
		}
		editEndNew = idx + 1
		// Verify edit span [firstDiff, editEndNew) does not contain separated multi-site islands > 16 tokens apart.
		unchangedInside := 0
		maxIsland := 0
		for k := firstDiff; k < editEndNew; k++ {
			if in.OldPromptTokens[k] == in.NewPromptTokens[k] {
				unchangedInside++
				if unchangedInside > maxIsland {
					maxIsland = unchangedInside
				}
			} else {
				unchangedInside = 0
			}
		}
		singleContiguousEdit = maxIsland < blockSize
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

	// Always invalidate exact-prefix block hashes from divBlock onward in tierMgr on ANY token mutation
	// (including tail sub-block mutations where divBlock == len(oldBlocks)!).
	var invBlocks []string
	var truncSlots []int
	if tierMgr != nil {
		if mutatedHash != "" {
			invBlocks, truncSlots = tierMgr.InvalidateSubtree(mutatedHash)
		} else {
			truncSlots = tierMgr.TruncateSlotsAtToken(in.Salt, divBlock*blockSize, false)
		}
	}

	winEnd := editEndNew + defaultRepairTrailTokens
	if winEnd > nNew {
		winEnd = nNew
	}
	// Semantic Shadowing guard: if QueryStartTokenIndex is specified (or trailing [QUERY] sits in [winEnd..nNew)),
	// window repair MUST NOT leave [QUERY] tokens attending to stale pre-edit KV!
	queryShadowed := in.QueryStartTokenIndex > 0 && editEndNew <= in.QueryStartTokenIndex && winEnd < nNew

	canWindowRepair := in.RuntimeSupportsSubspanPatch &&
		in.Arch != kvtier.ArchHybridSSM &&
		posShift == 0 &&
		singleContiguousEdit &&
		!queryShadowed &&
		downstream > 0 &&
		downstream < maxSafeDownstreamReasonTokens

	if canWindowRepair {
		recomp := winEnd - firstDiff
		if recomp > 0 && recomp < nNew-(divBlock*blockSize) {
			return RecomputePlan{
				Strategy:               StrategyBoundedWindowRepair,
				TotalNewTokens:         nNew,
				DivergenceTokenIndex:   firstDiff,
				DivergenceBlockIndex:   divBlock,
				MutatedBlockHash:       mutatedHash,
				PreservedPrefixTokens:  firstDiff,
				PreservedSuffixTokens:  nNew - winEnd,
				RecomputeTokens:        recomp,
				RepairWindowStart:      firstDiff,
				RepairWindowEnd:        winEnd,
				DownstreamTokens:       downstream,
				PositionShiftDelta:     posShift,
				InvalidatedBlocksCount: len(invBlocks),
				TruncatedVRAMSlots:     truncSlots,
				Reason:                 "equal-length local edit within <250 downstream tokens eligible for contiguous edit_span+32 repair (exact block hashes invalidated)",
			}
		}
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
	} else if queryShadowed {
		reason = "trailing [QUERY] span outside local repair window would suffer semantic shadowing; full suffix recompute enforced"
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
