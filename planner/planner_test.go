package planner

import (
	"context"
	"testing"

	"github.com/RNA4219/sakiyomi/connector"
	"github.com/RNA4219/sakiyomi/kvtier"
	"github.com/RNA4219/sakiyomi/store"
)

func TestEquivalenceClassChronologicalAndExceptionInvariance(t *testing.T) {
	r1 := store.FactRecord{FactID: "f1", Entity: "DB", Attribute: "Primary", Value: "NodeA", ValidFrom: 100}
	r2 := store.FactRecord{FactID: "f1", Entity: "DB", Attribute: "Primary", Value: "NodeB", ValidFrom: 200}
	r3 := store.FactRecord{FactID: "f1-exc", Entity: "DB", Attribute: "FailoverExc", Value: "NodeC", ValidFrom: 150, ExceptionOf: "f1"}
	r1.ComputeRevisionDigest()
	r2.ComputeRevisionDigest()
	r3.ComputeRevisionDigest()

	// Supply in scrambled reverse order; BuildEquivalenceGroups must restore chronological & base->exception order!
	groups := BuildEquivalenceGroups([]store.FactRecord{r3, r2, r1}, nil)
	if len(groups) != 1 || len(groups[0].Records) != 3 {
		t.Fatalf("expected 1 unified group of 3 records, got %+v", groups)
	}
	got := groups[0].Records
	if got[0].Value != "NodeA" || got[1].Value != "NodeB" || got[2].FactID != "f1-exc" {
		t.Fatalf("broken chronological/exception order: %+v", got)
	}

	rt := connector.NewOfflineMockRuntime(2, false)
	mgr, _ := kvtier.NewManager(kvtier.ManagerConfig{NumVRAMSlots: 2, BlockSize: 16})
	salt := kvtier.ExecutionSalt{ModelID: "m", KVQuantization: "q8_0", Scope: "public"}
	out, err := OptimizeDinkelbachJCA(
		context.Background(), rt, mgr,
		kvtier.DefaultQwen35BMoESpec(), kvtier.RTX3090Profile(), salt,
		[]store.FactRecord{r1, r2, r3}, nil, "Current DB primary?",
		[]int{0, 256, -1}, FormatAuto, 32, false, false,
	)
	if err != nil || out.Optimal.AdmittedFactCount != 3 {
		t.Fatalf("unexpected Dinkelbach plan: %+v err=%v", out, err)
	}

	// Verify short or empty RevisionDigest never panics in RenderGroupRecord across all formats.
	shortRec := store.FactRecord{FactID: "s1", Entity: "E", Attribute: "A", Value: "V", RevisionDigest: "abc"}
	for _, f := range []RenderFormat{FormatFactDSL, FormatHeaderTSV, FormatCompactProse} {
		if s := RenderGroupRecord(shortRec, f); s == "" {
			t.Fatalf("empty render for format %s", f)
		}
	}
}
