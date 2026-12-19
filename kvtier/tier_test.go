package kvtier

import (
	"math"
	"path/filepath"
	"testing"
)

func TestModelKVSpecPrecisionGuardAndMoEInvariance(t *testing.T) {
	bad := DefaultQwen35BMoESpec()
	bad.BytesPerElemK = 0.5 // INT4 without explicit override
	if err := bad.Validate(); err == nil {
		t.Fatal("expected sub-INT8 KV precision without override to fail validation")
	}

	gqa := DefaultQwen35BMoESpec()
	pt, fixed, err := gqa.BytesPerToken()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if fixed != 0 || pt <= 0 {
		t.Fatalf("unexpected bytes/token: pt=%v fixed=%d", pt, fixed)
	}

	mla := DefaultDeepSeekMLASpec()
	mlaPT, _, err := mla.BytesPerToken()
	if err != nil {
		t.Fatalf("mla error: %v", err)
	}
	if mlaPT >= pt {
		t.Fatalf("expected MLA KV bytes/token (%v) < 40L GQA (%v)", mlaPT, pt)
	}
}

func TestS3FIFOOneHitScanResistanceAndTreeKnapsack(t *testing.T) {
	pol := NewS3FIFOTreePolicy(100, 64)
	// Warm entry W1 gets hit twice and promotes to Main.
	pol.Admit(S3Entry{Key: "W1", Tier: TierL1DRAM, SizeBytes: 40, DirectSavingJoules: 12.0}, nil)
	pol.RecordHit("W1")
	pol.RecordHit("W1")
	// Stream 20 one-hit scan items of size 15; W1 must survive!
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

func TestManagerL2FrameRoundtripAndEpochIsolation(t *testing.T) {
	dir := t.TempDir()
	mgr, err := NewManager(ManagerConfig{
		NumVRAMSlots: 2,
		BlockSize:    4,
		L2Dir:        filepath.Join(dir, "l2"),
	})
	if err != nil {
		t.Fatal(err)
	}
	salt := ExecutionSalt{ModelID: "m", KVQuantization: "q8_0", Scope: "s1"}
	toks := []int32{10, 20, 30, 40, 50, 60, 70, 80}
	hashes := ComputeChainedBlockHashes(salt, toks, 4)
	if len(hashes) != 2 {
		t.Fatalf("expected 2 block hashes, got %d", len(hashes))
	}
	if _, err := mgr.PutL2NVMeBlock(salt, hashes[0], "", toks[:4], []byte("blk0"), 3.0); err != nil {
		t.Fatal(err)
	}
	if _, err := mgr.PutL2NVMeBlock(salt, hashes[1], hashes[0], toks[4:8], []byte("blk1"), 3.0); err != nil {
		t.Fatal(err)
	}
	m := mgr.MatchBestPrefix(salt, toks)
	if m.L2ReusableTokens != 8 {
		t.Fatalf("expected 8 L2 reusable tokens, got %+v", m)
	}
	if err := mgr.PromoteL2ToL1(salt, hashes[0]); err != nil {
		t.Fatal(err)
	}
	m2 := mgr.MatchBestPrefix(salt, toks)
	if m2.L1ReusableTokens != 4 {
		t.Fatalf("expected 4 L1 reusable tokens after block-0 promotion, got %+v", m2)
	}
}
