package delta

import (
	"testing"

	"github.com/RNA4219/sakiyomi/kvtier"
)

func TestHybridSSMAndBoundedWindowGates(t *testing.T) {
	salt := kvtier.ExecutionSalt{ModelID: "m", KVQuantization: "q8_0", Scope: "public"}
	oldToks := make([]int32, 128)
	newToks := make([]int32, 128)
	for i := range oldToks {
		oldToks[i] = int32(i + 1)
		newToks[i] = int32(i + 1)
	}
	newToks[40] = 999 // 87 downstream tokens (<250), equal length (PositionShiftDelta == 0)

	// Subspan-capable pure attention model -> bounded window repair [40, 41+32=73)
	win := PlanSelectiveUpdate(nil, PlanInput{
		Salt:                        salt,
		Arch:                        kvtier.ArchGQA,
		BlockSize:                   16,
		OldPromptTokens:             oldToks,
		NewPromptTokens:             newToks,
		RuntimeSupportsSubspanPatch: true,
	})
	if win.Strategy != StrategyBoundedWindowRepair || win.RepairWindowStart != 40 || win.RepairWindowEnd != 73 {
		t.Fatalf("expected bounded window [40..73), got %+v", win)
	}

	// Hybrid SSM architecture MUST reject mid-sequence repair and truncate to block boundary (32)!
	ssm := PlanSelectiveUpdate(nil, PlanInput{
		Salt:                        salt,
		Arch:                        kvtier.ArchHybridSSM,
		BlockSize:                   16,
		OldPromptTokens:             oldToks,
		NewPromptTokens:             newToks,
		RuntimeSupportsSubspanPatch: true,
	})
	if ssm.Strategy != StrategyCausalSuffixTruncate || ssm.PreservedPrefixTokens != 32 {
		t.Fatalf("expected HybridSSM causal truncation to 32, got %+v", ssm)
	}
}
