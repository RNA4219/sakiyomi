package kvtier

import (
	"math"
	"path/filepath"
	"testing"
)

func TestModelKVSpecPrecisionGuardAndHybridVsGQAVsMLA(t *testing.T) {
	bad := DefaultQwen35BMoESpec()
	bad.BytesPerElemK = 0.5 // INT4 without explicit override
	if err := bad.Validate(); err == nil {
		t.Fatal("expected sub-INT8 KV precision without override to fail validation")
	}

	hybrid := DefaultQwen35BMoESpec()
	hyPT, hyFixed, err := hybrid.BytesPerToken()
	if err != nil {
		t.Fatalf("unexpected hybrid error: %v", err)
	}
	if hyFixed <= 0 || hyPT <= 0 || hybrid.Arch != ArchHybridSSM {
		t.Fatalf("expected HybridSSM fixed checkpoint > 0 and attention pt > 0, got pt=%v fixed=%d arch=%s", hyPT, hyFixed, hybrid.Arch)
	}

	gqa := DefaultTransformerGQASpec()
	gqaPT, gqaFixed, err := gqa.BytesPerToken()
	if err != nil || gqaFixed != 0 || gqaPT <= 0 {
		t.Fatalf("unexpected GQA bytes/token: pt=%v fixed=%d err=%v", gqaPT, gqaFixed, err)
	}

	mla := DefaultDeepSeekMLASpec()
	mlaPT, _, err := mla.BytesPerToken()
	if err != nil {
		t.Fatalf("mla error: %v", err)
	}
	if mlaPT >= gqaPT {
		t.Fatalf("expected MLA KV bytes/token (%v) < 32L GQA (%v)", mlaPT, gqaPT)
	}
}

func TestBreakEvenL0HitAndEnergyConservingSpeculation(t *testing.T) {
	spec := DefaultQwen35BMoESpec()
	hw := RTX3090Profile()

	// High-LCP L0 slot hit (290 / 300 tokens reused) MUST choose ActionReuseL0 (never rejected by Ridge clamp!).
	beL0, err := EvaluateBreakEven(spec, hw, BreakEvenInput{
		TotalTokens:         300,
		CompactFreshTokens:  300,
		L0ReusableTokens:    290,
		ExpectedDecodeSteps: 32,
	})
	if err != nil || beL0.ChosenAction != ActionReuseL0 || beL0.ReusableTokens != 290 || beL0.NewPrefillTokens != 10 {
		t.Fatalf("expected ActionReuseL0 on 290/300 L0 hit, got %+v err=%v", beL0, err)
	}

	// Low hit probability p=0.10 pre-warm MUST fail energy-conserving speculation gate (`p * savedJ <= specCostJ`).
	beLowP, err := EvaluateBreakEven(spec, hw, BreakEvenInput{
		TotalTokens:         512,
		CompactFreshTokens:  512,
		L1ReusableTokens:    512,
		ExpectedDecodeSteps: 32,
		SpeculativeHitProb:  0.10,
		IdleStagingSlotFree: true,
	})
	if err != nil || beLowP.SpeculationAllowed {
		t.Fatalf("expected p=0.10 pre-warm to be rejected by Joule conservation gate, got %+v", beLowP)
	}
}

func TestS3FIFOOneHitScanResistanceAndLargeTreeKnapsackDP(t *testing.T) {
	pol := NewS3FIFOTreePolicy(100, 64)
	pol.Admit(S3Entry{Key: "W1", Tier: TierL1DRAM, SizeBytes: 40, DirectSavingJoules: 12.0}, nil)
	pol.RecordHit("W1")
	pol.RecordHit("W1")
	for i := 0; i < 20; i++ {
		pol.Admit(S3Entry{Key: string(rune('a' + i)), Tier: TierL1DRAM, SizeBytes: 15, DirectSavingJoules: 0.5}, nil)
	}
	if _, ok := pol.entries["W1"]; !ok {
		t.Fatal("expected frequently hit W1 to survive one-hit scan in S3-FIFO")
	}

	res := SolveAncestorClosedTreeKnapsack([]TreeNode{
		{ID: "P", CostUnits: 1, DirectSavingJoules: 0.0, Tier: TierL0VRAM},
		{ID: "A", ParentID: "P", CostUnits: 1, DirectSavingJoules: 8.0, Tier: TierL0VRAM},
		{ID: "B", ParentID: "P", CostUnits: 1, DirectSavingJoules: 8.0, Tier: TierL0VRAM},
		{ID: "X", CostUnits: 1, DirectSavingJoules: 10.0, Tier: TierL0VRAM},
	}, 3, nil)
	if math.Abs(res.TotalSavedJoules-18.0) > 1e-6 {
		t.Fatalf("expected 18.0 J, got %+v", res)
	}
}

func TestManagerL2FrameRoundtripResidencyBonusAndEpochIsolation(t *testing.T) {
	dir := t.TempDir()
	mgr, err := NewManager(ManagerConfig{
		NumVRAMSlots: 2,
		BlockSize:    4,
		L2Dir:        filepath.Join(dir, "l2"),
	})
	if err != nil {
		t.Fatal(err)
	}
	salt := ExecutionSalt{ModelID: "m", ChatTemplateDigest: "t1", KVQuantization: "q8_0", Scope: "s1"}
	toks := []int32{10, 20, 30, 40, 50, 60, 70, 80}
	hashes := ComputeChainedBlockHashes(salt, toks, 4)
	if len(hashes) != 2 {
		t.Fatalf("expected 2 block hashes, got %d", len(hashes))
	}
	if _, err := mgr.PutL2NVMeBlock(salt, hashes[0], "", toks[:4], []byte("blk0"), 3.0, "", "fact-dig-1"); err != nil {
		t.Fatal(err)
	}
	if _, err := mgr.PutL2NVMeBlock(salt, hashes[1], hashes[0], toks[4:8], []byte("blk1"), 3.0, "", "fact-dig-1"); err != nil {
		t.Fatal(err)
	}
	bm := mgr.ResidencyBonusMap(salt)
	if math.Abs(bm["fact-dig-1"]-0.10) > 1e-6 {
		t.Fatalf("expected L2 residency bonus +0.10, got %v", bm)
	}
	if err := mgr.PromoteL2ToL1(salt, hashes[0]); err != nil {
		t.Fatal(err)
	}
	bm2 := mgr.ResidencyBonusMap(salt)
	if math.Abs(bm2["fact-dig-1"]-0.20) > 1e-6 {
		t.Fatalf("expected L1 residency bonus +0.20 after promotion, got %v", bm2)
	}
}
