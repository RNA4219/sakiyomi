package prefetch

import (
	"testing"

	"github.com/RNA4219/sakiyomi/kvtier"
)

func TestWorkflowDAGHorizonsAndTransitionPrediction(t *testing.T) {
	sp := NewSpeculator(nil, nil, kvtier.DefaultQwen35BMoESpec(), kvtier.RTX3090Profile(), 0)
	sp.RegisterWorkflowNode(WorkflowNode{StepID: "retrieve", NextSteps: []string{"verify", "synthesize"}})
	sp.RegisterWorkflowNode(WorkflowNode{StepID: "verify", NextSteps: []string{"synthesize"}, PromptPrefix: "VERIFY_PREFIX"})
	sp.RegisterWorkflowNode(WorkflowNode{StepID: "synthesize", PromptPrefix: "SYNTH_PREFIX"})

	h := sp.ComputeStepHorizons("retrieve")
	if h["retrieve"] != 0 || h["verify"] != 1 || h["synthesize"] != 1 {
		t.Fatalf("unexpected step horizons: %+v", h)
	}
	sp.RecordTransition("retrieve", "verify")
	sp.RecordTransition("retrieve", "verify")
	sp.RecordTransition("retrieve", "synthesize")
	nxt, prob, pref := sp.PredictNextStep("retrieve")
	if nxt != "verify" || prob < 0.65 || pref != "VERIFY_PREFIX" {
		t.Fatalf("unexpected prediction: nxt=%s prob=%v pref=%s", nxt, prob, pref)
	}
}
