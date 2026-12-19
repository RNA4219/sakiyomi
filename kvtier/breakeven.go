package kvtier

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// Architecture identifies the attention / state layout of the target LLM.
type Architecture string

const (
	ArchGQA       Architecture = "gqa"
	ArchMoEGQA    Architecture = "moe_gqa"
	ArchMLA       Architecture = "mla"
	ArchHybridSSM Architecture = "hybrid_ssm"
)

// Tier identifies a level in the 3-tier KV cache hierarchy.
type Tier string

const (
	TierL0VRAM Tier = "L0_VRAM"
	TierL1DRAM Tier = "L1_DRAM"
	TierL2NVMe Tier = "L2_NVME"
	TierMiss   Tier = "MISS"
)

// ActionType represents the scheduler's physical execution decision.
type ActionType string

const (
	ActionReuseL0       ActionType = "reuse_l0_slot"
	ActionRestoreL1     ActionType = "restore_l1_dram"
	ActionRestoreL2     ActionType = "restore_l2_nvme"
	ActionPreWarmSlot   ActionType = "prewarm_idle_slot"
	ActionDirectPrefill ActionType = "direct_prefill"
)

// ModelKVSpec parameterizes per-token KV state footprint and precision bounds.
type ModelKVSpec struct {
	ModelID               string       `json:"model_id"`
	Arch                  Architecture `json:"architecture"`
	NumLayers             int          `json:"num_layers"`
	NumAttentionLayers    int          `json:"num_attention_layers"`
	NumSSMLayers          int          `json:"num_ssm_layers"`
	SSMCheckpointBytes    int          `json:"ssm_checkpoint_bytes"`
	NumKVHeads            int          `json:"num_kv_heads"`
	HeadDimK              int          `json:"head_dim_k"`
	HeadDimV              int          `json:"head_dim_v"`
	KVLoRARank            int          `json:"kv_lora_rank"`
	QKRoPEHeadDim         int          `json:"qk_rope_head_dim"`
	BytesPerElemK         float64      `json:"bytes_per_elem_k"`
	BytesPerElemV         float64      `json:"bytes_per_elem_v"`
	BlockSizeTokens       int          `json:"block_size_tokens"`
	AllowSubInt8Precision bool         `json:"allow_sub_int8_precision"`
}

// BytesPerElemForQuant maps llama.cpp / vLLM KV cache quantization types to physical bytes/element.
func BytesPerElemForQuant(kvQuant string) float64 {
	switch strings.ToLower(strings.TrimSpace(kvQuant)) {
	case "f32", "fp32":
		return 4.0
	case "f16", "fp16", "bf16":
		return 2.0
	case "q8_0", "fp8", "fp8_e4m3", "int8", "":
		return 1.0625 // 34 bytes / 32 elements in ggml q8_0
	case "q5_0", "q5_1":
		return 0.6875
	case "q4_0", "q4_1", "iq4_nl", "int4":
		return 0.5625
	default:
		return 1.0625
	}
}

// Validate enforces grounded RAG KV precision (>= 1 byte/elem = INT8/FP8 by default, CONTRA-029) and sane dimensions.
func (s ModelKVSpec) Validate() error {
	if s.NumLayers <= 0 {
		return errors.New("kvtier: num_layers must be > 0")
	}
	bk := s.BytesPerElemK
	bv := s.BytesPerElemV
	if bv <= 0 {
		bv = bk
	}
	if bk <= 0 {
		return errors.New("kvtier: bytes_per_elem_k must be > 0")
	}
	if !s.AllowSubInt8Precision && (bk < 1.0 || bv < 1.0) {
		return fmt.Errorf("kvtier: sub-INT8 KV precision (%.2f, %.2f bytes/elem) rejected by faithfulness guard", bk, bv)
	}
	return nil
}

// BytesPerToken returns the logical KV bytes per token (MoE expert count invariant) plus fixed recurrent state bytes.
func (s ModelKVSpec) BytesPerToken() (perToken float64, fixedCheckpoint int, err error) {
	if err := s.Validate(); err != nil {
		return 0, 0, err
	}
	bk := s.BytesPerElemK
	bv := s.BytesPerElemV
	if bv <= 0 {
		bv = bk
	}
	dk := s.HeadDimK
	dv := s.HeadDimV
	if dv <= 0 {
		dv = dk
	}
	switch s.Arch {
	case ArchGQA, ArchMoEGQA, "":
		perLayer := float64(s.NumKVHeads) * (float64(dk)*bk + float64(dv)*bv)
		return float64(s.NumLayers) * perLayer, 0, nil
	case ArchMLA:
		perLayer := float64(s.KVLoRARank+s.QKRoPEHeadDim) * bk
		return float64(s.NumLayers) * perLayer, 0, nil
	case ArchHybridSSM:
		attn := s.NumAttentionLayers
		if attn <= 0 {
			attn = s.NumLayers - s.NumSSMLayers
			if attn < 0 {
				attn = 0
			}
		}
		perAttn := float64(s.NumKVHeads) * (float64(dk)*bk + float64(dv)*bv)
		fixed := s.NumSSMLayers * s.SSMCheckpointBytes
		return float64(attn) * perAttn, fixed, nil
	default:
		return 0, 0, fmt.Errorf("kvtier: unsupported architecture %q", s.Arch)
	}
}

// FootprintBytes computes exact KV + recurrent checkpoint bytes for seqLen tokens.
func (s ModelKVSpec) FootprintBytes(seqLen int) (int64, error) {
	if seqLen <= 0 {
		return 0, nil
	}
	pt, fixed, err := s.BytesPerToken()
	if err != nil {
		return 0, err
	}
	return int64(math.Round(pt*float64(seqLen))) + int64(fixed), nil
}

// DefaultQwen35BMoESpec returns a calibrated INT8 (q8_0) KV specification for Qwen3.5/Qwen4-35B-A3B
// (3:1 hybrid Gated-DeltaNet recurrent + GQA attention architecture, enforcing ArchHybridSSM splicing guards).
func DefaultQwen35BMoESpec() ModelKVSpec {
	return ModelKVSpec{
		ModelID:            "qwen-35b-a3b-hybrid-q8kv",
		Arch:               ArchHybridSSM,
		NumLayers:          40,
		NumAttentionLayers: 10,
		NumSSMLayers:       30,
		SSMCheckpointBytes: 2 * 1024 * 1024, // ~2 MiB/layer recurrent state checkpoint (~60 MiB fixed slot state)
		NumKVHeads:         4,
		HeadDimK:           128,
		HeadDimV:           128,
		BytesPerElemK:      1.0625,
		BytesPerElemV:      1.0625,
		BlockSizeTokens:    16,
	}
}

// DefaultTransformerGQASpec returns a pure 32-layer GQA 8B INT8 (q8_0) KV specification (~68 KiB/token, 0 fixed SSM bytes).
func DefaultTransformerGQASpec() ModelKVSpec {
	return ModelKVSpec{
		ModelID:         "transformer-8b-gqa-q8kv",
		Arch:            ArchGQA,
		NumLayers:       32,
		NumKVHeads:      8,
		HeadDimK:        128,
		HeadDimV:        128,
		BytesPerElemK:   1.0625,
		BytesPerElemV:   1.0625,
		BlockSizeTokens: 16,
	}
}

// DefaultDeepSeekMLASpec returns a calibrated INT8/FP8 MLA specification for a 262k unified-memory reader.
func DefaultDeepSeekMLASpec() ModelKVSpec {
	return ModelKVSpec{
		ModelID:         "deepseek-mla-q8kv",
		Arch:            ArchMLA,
		NumLayers:       40,
		KVLoRARank:      512,
		QKRoPEHeadDim:   64,
		BytesPerElemK:   1.0625,
		BytesPerElemV:   1.0625,
		BlockSizeTokens: 16,
	}
}

// HardwareProfile captures memory-hierarchy bandwidths, prefill speed, and power draw.
type HardwareProfile struct {
	Name                   string  `json:"name"`
	UnifiedMemory          bool    `json:"unified_memory"`
	HBMBandwidthBytesPerS  float64 `json:"hbm_bandwidth_bytes_per_s"`
	DRAMRestoreBytesPerS   float64 `json:"dram_restore_bytes_per_s"`
	NVMeRestoreBytesPerS   float64 `json:"nvme_restore_bytes_per_s"`
	DRAMSetupMs            float64 `json:"dram_setup_ms"`
	NVMeSetupMs            float64 `json:"nvme_setup_ms"`
	SlotSwitchMs           float64 `json:"slot_switch_ms"`
	PrefillLaunchMs        float64 `json:"prefill_launch_ms"`
	PrefillTokensPerSec    float64 `json:"prefill_tokens_per_sec"`
	DecodeBaseMsPerToken   float64 `json:"decode_base_ms_per_token"`
	RidgeTokens            int     `json:"ridge_tokens"`
	PrefillPowerWatts      float64 `json:"prefill_power_watts"`
	DecodePowerWatts       float64 `json:"decode_power_watts"`
	DRAMTransferPowerWatts float64 `json:"dram_transfer_power_watts"`
	NVMeTransferPowerWatts float64 `json:"nvme_transfer_power_watts"`
	IdlePowerWatts         float64 `json:"idle_power_watts"`
}

// RTX3090Profile returns calibrated PCIe 4.0 + GDDR6X parameters for a 24 GB single-GPU workstation.
func RTX3090Profile() HardwareProfile {
	return HardwareProfile{
		Name:                   "rtx3090-pcie4-24gb",
		UnifiedMemory:          false,
		HBMBandwidthBytesPerS:  936e9,
		DRAMRestoreBytesPerS:   18.5e9,
		NVMeRestoreBytesPerS:   4.2e9,
		DRAMSetupMs:            1.2,
		NVMeSetupMs:            3.5,
		SlotSwitchMs:           0.2,
		PrefillLaunchMs:        2.5,
		PrefillTokensPerSec:    2400.0,
		DecodeBaseMsPerToken:   10.5,
		RidgeTokens:            96,
		PrefillPowerWatts:      315.0,
		DecodePowerWatts:       235.0,
		DRAMTransferPowerWatts: 85.0,
		NVMeTransferPowerWatts: 62.0,
		IdlePowerWatts:         29.5,
	}
}

// DGXSparkUMAProfile returns calibrated 128 GB Unified LPDDR5X parameters.
func DGXSparkUMAProfile() HardwareProfile {
	return HardwareProfile{
		Name:                   "dgx-spark-gb10-uma-128gb",
		UnifiedMemory:          true,
		HBMBandwidthBytesPerS:  273e9,
		DRAMRestoreBytesPerS:   95e9,
		NVMeRestoreBytesPerS:   5.0e9,
		DRAMSetupMs:            0.8,
		NVMeSetupMs:            3.0,
		SlotSwitchMs:           0.2,
		PrefillLaunchMs:        4.0,
		PrefillTokensPerSec:    420.0,
		DecodeBaseMsPerToken:   28.0,
		RidgeTokens:            64,
		PrefillPowerWatts:      72.0,
		DecodePowerWatts:       58.0,
		DRAMTransferPowerWatts: 42.0,
		NVMeTransferPowerWatts: 36.0,
		IdlePowerWatts:         22.0,
	}
}

// BreakEvenInput describes a candidate reuse or prefetch decision against a fresh compact prompt.
type BreakEvenInput struct {
	TotalTokens             int     `json:"total_tokens"`
	CompactFreshTokens      int     `json:"compact_fresh_tokens"`
	L0ReusableTokens        int     `json:"l0_reusable_tokens"`
	L1ReusableTokens        int     `json:"l1_reusable_tokens"`
	L2ReusableTokens        int     `json:"l2_reusable_tokens"`
	ExpectedDecodeSteps     int     `json:"expected_decode_steps"`
	SearchWindowMs          float64 `json:"search_window_ms"`
	SpeculativeHitProb      float64 `json:"speculative_hit_prob"`
	SlotQueueWaitMs         float64 `json:"slot_queue_wait_ms"`
	UMAActiveDecodeConflict bool    `json:"uma_active_decode_conflict"`
	PhysicalRestoreEnabled  bool    `json:"physical_restore_enabled"`
	IdleStagingSlotFree     bool    `json:"idle_staging_slot_free"`
}

// BreakEvenDecision reports the exact latency and Joule accounting for the chosen tier path.
type BreakEvenDecision struct {
	ChosenAction             ActionType `json:"chosen_action"`
	ChosenTier               Tier       `json:"chosen_tier"`
	TotalTokens              int        `json:"total_tokens"`
	ReusableTokens           int        `json:"reusable_tokens"`
	NewPrefillTokens         int        `json:"new_prefill_tokens"`
	KVRestoreBytes           int64      `json:"kv_restore_bytes"`
	DirectPrefillMs          float64    `json:"direct_prefill_ms"`
	DirectPrefillJoules      float64    `json:"direct_prefill_joules"`
	ChosenTTFTMs             float64    `json:"chosen_ttft_ms"`
	ChosenJoules             float64    `json:"chosen_joules"`
	DecodeExtraTaxMs         float64    `json:"decode_extra_tax_ms"`
	DecodeExtraTaxJoules     float64    `json:"decode_extra_tax_joules"`
	BreakEvenBandwidthGbps   float64    `json:"breakeven_bandwidth_gbps"` // -1 when restore cannot beat direct prefill
	SpeculationAllowed       bool       `json:"speculation_allowed"`
	SpeculationMinProbTime   float64    `json:"speculation_min_prob_time"`
	SpeculationMinProbJoules float64    `json:"speculation_min_prob_joules"`
	Reason                   string     `json:"reason"`
}

// EvaluateBreakEven computes exact pairwise latency and Joule trade-offs across L0/L1/L2, pre-warm, and direct prefill.
func EvaluateBreakEven(spec ModelKVSpec, hw HardwareProfile, in BreakEvenInput) (BreakEvenDecision, error) {
	ptBytes, fixedBytes, err := spec.BytesPerToken()
	if err != nil {
		return BreakEvenDecision{}, err
	}
	totalTok := in.TotalTokens
	if totalTok < 0 {
		totalTok = 0
	}
	freshTok := in.CompactFreshTokens
	if freshTok <= 0 || freshTok > totalTok {
		freshTok = totalTok
	}
	extraCachedTok := totalTok - freshTok
	if extraCachedTok < 0 {
		extraCachedTok = 0
	}

	prefillRate := hw.PrefillTokensPerSec
	if prefillRate <= 0 {
		prefillRate = 1000.0
	}
	hbmBW := hw.HBMBandwidthBytesPerS
	if hbmBW <= 0 {
		hbmBW = 273e9
	}
	launchMs := hw.PrefillLaunchMs
	if launchMs <= 0 {
		launchMs = 2.0
	}

	// Affine Roofline latency & arithmetic-intensity-interpolated power:
	// avoids flat-clamping 1 delta token to 96 tokens, so high-LCP L0 hits are never falsely rejected.
	prefillCost := func(tok int) (ms float64, joules float64) {
		if tok <= 0 {
			return 0.0, 0.0
		}
		ms = launchMs + (float64(tok)/prefillRate)*1000.0
		intensity := 1.0
		if hw.RidgeTokens > 0 && tok < hw.RidgeTokens {
			intensity = 0.25 + 0.75*(float64(tok)/float64(hw.RidgeTokens))
		}
		effWatts := hw.IdlePowerWatts + (hw.PrefillPowerWatts-hw.IdlePowerWatts)*intensity
		joules = (ms / 1000.0) * effWatts
		return ms, joules
	}

	directMs, directJ := prefillCost(freshTok)

	// Extra decode HBM/LPDDR5X bandwidth tax if retaining a longer cached prefix than a compact fresh prompt.
	extraBytesPerStep := float64(extraCachedTok) * ptBytes
	decodeTaxMs := 0.0
	if in.ExpectedDecodeSteps > 0 && extraBytesPerStep > 0 {
		decodeTaxMs = 1000.0 * (float64(in.ExpectedDecodeSteps) * extraBytesPerStep / hbmBW)
	}
	decodeTaxJ := (decodeTaxMs / 1000.0) * hw.DecodePowerWatts

	bestRawJ := directJ
	bestRawE2EMs := directMs
	best := BreakEvenDecision{
		ChosenAction:             ActionDirectPrefill,
		ChosenTier:               TierMiss,
		TotalTokens:              freshTok,
		ReusableTokens:           0,
		NewPrefillTokens:         freshTok,
		DirectPrefillMs:          round3(directMs),
		DirectPrefillJoules:      round4(directJ),
		ChosenTTFTMs:             round3(directMs),
		ChosenJoules:             round4(directJ),
		BreakEvenBandwidthGbps:   -1,
		SpeculationMinProbTime:   1.0,
		SpeculationMinProbJoules: 1.0,
		Reason:                   "direct compact prefill minimizes total Joules and latency",
	}

	// Candidate 1: L0 VRAM active slot hit.
	if in.L0ReusableTokens > 0 && in.L0ReusableTokens <= totalTok {
		remTok := totalTok - in.L0ReusableTokens
		l0SuffMs, l0SuffJ := prefillCost(remTok)
		l0TTFT := in.SlotQueueWaitMs + hw.SlotSwitchMs + l0SuffMs
		l0E2EMs := l0TTFT + decodeTaxMs
		l0J := l0SuffJ + ((in.SlotQueueWaitMs+hw.SlotSwitchMs)/1000.0)*hw.IdlePowerWatts + decodeTaxJ
		if l0J < bestRawJ && l0E2EMs <= bestRawE2EMs*1.05+1.0 {
			bestRawJ = l0J
			bestRawE2EMs = l0E2EMs
			best = BreakEvenDecision{
				ChosenAction:             ActionReuseL0,
				ChosenTier:               TierL0VRAM,
				TotalTokens:              totalTok,
				ReusableTokens:           in.L0ReusableTokens,
				NewPrefillTokens:         remTok,
				DirectPrefillMs:          round3(directMs),
				DirectPrefillJoules:      round4(directJ),
				ChosenTTFTMs:             round3(l0TTFT),
				ChosenJoules:             round4(l0J),
				DecodeExtraTaxMs:         round3(decodeTaxMs),
				DecodeExtraTaxJoules:     round4(decodeTaxJ),
				BreakEvenBandwidthGbps:   -1,
				SpeculationMinProbTime:   1.0,
				SpeculationMinProbJoules: 1.0,
				Reason:                   "L0 VRAM slot causal prefix hit beats direct prefill after accounting for queue and decode bandwidth tax",
			}
		}
	}

	// Candidate 2 & 3: Physical KV restore from L1 DRAM or L2 NVMe (strictly compared against current bestRawJ & bestRawE2EMs!).
	evalRestore := func(tier Tier, action ActionType, reuseTok int, bw float64, setupMs float64, xferWatts float64) {
		if !in.PhysicalRestoreEnabled || reuseTok <= 0 || reuseTok > totalTok || bw <= 0 {
			return
		}
		if hw.UnifiedMemory && in.UMAActiveDecodeConflict {
			return
		}
		kvBytes := int64(math.Round(float64(reuseTok)*ptBytes)) + int64(fixedBytes)
		xferMs := (float64(kvBytes) / bw) * 1000.0
		// Overlapped retrieval makespan: transfer overlaps with `in.SearchWindowMs`.
		exposedStallMs := math.Max(0.0, xferMs-math.Max(0.0, in.SearchWindowMs)) + setupMs
		remTok := totalTok - reuseTok
		suffMs, suffJ := prefillCost(remTok)
		ttft := exposedStallMs + suffMs
		e2eMs := ttft + decodeTaxMs
		j := ((xferMs + setupMs) / 1000.0 * xferWatts) + suffJ + decodeTaxJ

		// Available transfer time window to beat directMs when overlapped with SearchWindowMs:
		availXferWindowMs := directMs - suffMs - decodeTaxMs - setupMs + math.Max(0.0, in.SearchWindowMs)
		beGbps := -1.0
		if availXferWindowMs > 0 {
			beGbps = round4((float64(kvBytes) * 8.0) / (availXferWindowMs / 1000.0) / 1e9)
		}

		if j < bestRawJ && e2eMs < bestRawE2EMs {
			bestRawJ = j
			bestRawE2EMs = e2eMs
			best = BreakEvenDecision{
				ChosenAction:             action,
				ChosenTier:               tier,
				TotalTokens:              totalTok,
				ReusableTokens:           reuseTok,
				NewPrefillTokens:         remTok,
				KVRestoreBytes:           kvBytes,
				DirectPrefillMs:          round3(directMs),
				DirectPrefillJoules:      round4(directJ),
				ChosenTTFTMs:             round3(ttft),
				ChosenJoules:             round4(j),
				DecodeExtraTaxMs:         round3(decodeTaxMs),
				DecodeExtraTaxJoules:     round4(decodeTaxJ),
				BreakEvenBandwidthGbps:   beGbps,
				SpeculationMinProbTime:   1.0,
				SpeculationMinProbJoules: 1.0,
				Reason:                   fmt.Sprintf("%s physical KV restore beats current best tier on both Joules and E2E latency", tier),
			}
		}
	}

	evalRestore(TierL1DRAM, ActionRestoreL1, in.L1ReusableTokens, hw.DRAMRestoreBytesPerS, hw.DRAMSetupMs, hw.DRAMTransferPowerWatts)
	evalRestore(TierL2NVMe, ActionRestoreL2, in.L2ReusableTokens, hw.NVMeRestoreBytesPerS, hw.NVMeSetupMs, hw.NVMeTransferPowerWatts)

	// Candidate 4: Speculative async KV prefetch / idle-slot pre-warm gate with strict Joule conservation:
	// Upfront speculative transfer/prewarm cost `specCostJ` is ALWAYS paid (both on hit and miss!).
	// On hit (prob p): foreground saves `savedJ = directJ - (suffJ + decodeTaxJ)`.
	// Net expected gain > 0  <=>  p * savedJ > specCostJ  <=>  p > specCostJ / savedJ.
	specReuse := in.L1ReusableTokens
	if in.L2ReusableTokens > specReuse {
		specReuse = in.L2ReusableTokens
	}
	if specReuse > totalTok {
		specReuse = totalTok
	}
	if specReuse > 0 && in.SpeculativeHitProb > 0 {
		remTok := totalTok - specReuse
		suffMs, suffJ := prefillCost(remTok)
		savedForegroundMs := directMs - (suffMs + hw.SlotSwitchMs + decodeTaxMs)
		savedForegroundJ := directJ - (suffJ + decodeTaxJ)

		var specCostMs, specCostJ float64
		if in.PhysicalRestoreEnabled {
			kvBytes := int64(math.Round(float64(specReuse)*ptBytes)) + int64(fixedBytes)
			bw := hw.DRAMRestoreBytesPerS
			watts := hw.DRAMTransferPowerWatts
			setup := hw.DRAMSetupMs
			if in.L1ReusableTokens < specReuse && hw.NVMeRestoreBytesPerS > 0 {
				bw = hw.NVMeRestoreBytesPerS
				watts = hw.NVMeTransferPowerWatts
				setup = hw.NVMeSetupMs
			}
			if bw <= 0 {
				bw = 4e9
			}
			xferMs := (float64(kvBytes) / bw) * 1000.0
			specCostMs = math.Max(0.25, xferMs+setup-math.Max(0.0, in.SearchWindowMs))
			specCostJ = ((xferMs + setup) / 1000.0) * watts
		} else {
			// Background n_predict=0 slot pre-warm during user/retrieval think-time:
			// time overlap hides latency up to SearchWindowMs, while background GPU compute Joules are conserved!
			pwMs, pwJ := prefillCost(specReuse)
			specCostMs = math.Max(0.25, pwMs-math.Max(0.0, in.SearchWindowMs))
			// Incremental pre-warm energy above already-burning background ambient state:
			ambientJ := (pwMs / 1000.0) * hw.IdlePowerWatts
			specCostJ = math.Max(0.05, pwJ-ambientJ)
		}

		pMinT := 1.0
		if savedForegroundMs > 0 {
			// Exposed latency expectation: p*(suffMs + switch) + (1-p)*directMs + contentionPenalty < directMs
			contentionMs := 0.5
			pMinT = math.Min(1.0, (contentionMs)/(savedForegroundMs+contentionMs))
			_ = specCostMs
		}
		pMinJ := 1.0
		if savedForegroundJ > 0 {
			pMinJ = specCostJ / savedForegroundJ
		}
		best.SpeculationMinProbTime = round4(math.Min(1.0, pMinT))
		best.SpeculationMinProbJoules = round4(math.Min(1.0, pMinJ))

		allowed := !(hw.UnifiedMemory && in.UMAActiveDecodeConflict) &&
			in.IdleStagingSlotFree &&
			savedForegroundMs > 0 &&
			savedForegroundJ > 0 &&
			pMinJ < 1.0 &&
			in.SpeculativeHitProb > pMinT &&
			in.SpeculativeHitProb > pMinJ

		if allowed {
			best.SpeculationAllowed = true
			if best.ChosenAction == ActionDirectPrefill && !in.PhysicalRestoreEnabled {
				// Full expected Joules conserving upfront pre-warm energy on BOTH hit and miss:
				expJ := specCostJ + in.SpeculativeHitProb*(suffJ+decodeTaxJ) + (1.0-in.SpeculativeHitProb)*directJ
				if expJ < bestRawJ {
					bestRawJ = expJ
					best.ChosenAction = ActionPreWarmSlot
					best.ChosenTier = TierL1DRAM
					best.TotalTokens = totalTok
					best.ReusableTokens = specReuse
					best.NewPrefillTokens = remTok
					best.ChosenTTFTMs = round3(suffMs + hw.SlotSwitchMs)
					best.ChosenJoules = round4(expJ)
					best.DecodeExtraTaxMs = round3(decodeTaxMs)
					best.DecodeExtraTaxJoules = round4(decodeTaxJ)
					best.Reason = "speculative idle-slot pre-warm passes strict energy-conserving and latency probability gates"
				}
			}
		}
	}

	return best, nil
}

func round3(v float64) float64 {
	if math.IsInf(v, 0) || math.IsNaN(v) {
		return -1
	}
	return math.Round(v*1000.0) / 1000.0
}

func round4(v float64) float64 {
	if math.IsInf(v, 0) || math.IsNaN(v) {
		return -1
	}
	return math.Round(v*10000.0) / 10000.0
}
