package bench

import "testing"

func TestAllDeterministicFalsificationSuitesPass(t *testing.T) {
	rep := RunDeterministicSuites()
	for _, s := range rep.Suites {
		if !s.Passed {
			t.Errorf("suite %s failed: %s", s.SuiteID, s.Error)
		}
	}
	if !rep.AllPassed || rep.PassedSuites != 9 {
		t.Fatalf("expected 9/9 suites to pass, got %d/%d", rep.PassedSuites, rep.TotalSuites)
	}
}
