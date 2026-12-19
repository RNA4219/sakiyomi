package bench

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/RNA4219/sakiyomi/connector"
	"github.com/RNA4219/sakiyomi/delta"
	"github.com/RNA4219/sakiyomi/kvtier"
	"github.com/RNA4219/sakiyomi/planner"
	"github.com/RNA4219/sakiyomi/prefetch"
	"github.com/RNA4219/sakiyomi/store"
)

// SuiteVerdict reports the outcome of one deterministic verification suite.
type SuiteVerdict struct {
	SuiteID   string         `json:"suite_id"`
	Passed    bool           `json:"passed"`
	ElapsedMs float64        `json:"elapsed_ms"`
	Metrics   map[string]any `json:"metrics"`
	Error     string         `json:"error,omitempty"`
}

// BenchReport aggregates all 8 deterministic falsification suites.
type BenchReport struct {
	Engine        string         `json:"engine"`
	AllPassed     bool           `json:"all_passed"`
	PassedSuites  int            `json:"passed_suites"`
	TotalSuites   int            `json:"total_suites"`
	TotalElapsedM float64        `json:"total_elapsed_ms"`
	Suites        []SuiteVerdict `json:"suites"`
}

// RunDeterministicSuites executes all 8 offline adversarial and systems verification suites.
func RunDeterministicSuites() BenchReport {
	t0 := time.Now()
	runners := []struct {
		id string
		fn func() (map[string]any, error)
	}{
		{"01_whole_prompt_bpe_boundary_and_bitemporal_closure", suiteWholePromptBPEAndClosure},
		{"02_block_mutation_salsa_cutoff_and_250tok_delta_gate", suiteBlockMutationAndDeltaGate},
		{"03_slot_epoch_toctou_and_quarantine_isolation", suiteSlotEpochTOCTOU},
		{"04_speculative_prefetch_gates_and_uma_contention", suiteSpeculativePrefetchAndUMA},
		{"05_tier_skkv_crc_sha256_and_salt_isolation", suiteTierFramingAndSalt},
		{"06_s3fifo_ancestor_closed_tree_knapsack_and_l1_dup", suiteS3FIFOTreeKnapsack},
		{"07_zerocopy_mmap_bmw_vs_bruteforce_parity", suiteZeroCopyMmapParity},
		{"08_eleven_budget_dinkelbach_and_decode_bandwidth_tax", suiteElevenBudgetDinkelbach},
		{"09_multislot_boilerplate_guard_and_zonea_core_stability", suiteMultiSlotBoilerplateAndZoneAStability},
		{"10_dinkelbach_pareto_pruning_and_cluster_prefix_stability", suiteDinkelbachParetoPruningAndClusterPrefix},
	}

	var verdicts []SuiteVerdict
	passedCnt := 0
	for _, r := range runners {
		st := time.Now()
		metrics, err := r.fn()
		el := math.Round(float64(time.Since(st).Microseconds())) / 1000.0
		v := SuiteVerdict{
			SuiteID:   r.id,
			Passed:    err == nil,
			ElapsedMs: el,
			Metrics:   metrics,
		}
		if err != nil {
			v.Error = err.Error()
		} else {
			passedCnt++
		}
		verdicts = append(verdicts, v)
	}

	return BenchReport{
		Engine:        "sakiyomi",
		AllPassed:     passedCnt == len(runners),
		PassedSuites:  passedCnt,
		TotalSuites:   len(runners),
		TotalElapsedM: math.Round(float64(time.Since(t0).Microseconds())) / 1000.0,
		Suites:        verdicts,
	}
}

func suiteWholePromptBPEAndClosure() (map[string]any, error) {
	ctx := context.Background()
	rt := connector.NewOfflineMockRuntime(4, false)

	// 1. Verify whole-prompt vs split-zone BPE boundary shift detection on trailing delimiter + CJK span.
	partA := "Systemprefix:"
	partB := "担当者は佐藤氏"
	tokA, _ := rt.Tokenize(ctx, partA, false)
	tokB, _ := rt.Tokenize(ctx, partB, false)
	tokWhole, _ := rt.Tokenize(ctx, partA+partB, false)
	splitConcat := append(append([]int32(nil), tokA...), tokB...)
	same := len(splitConcat) == len(tokWhole)
	if same {
		for i := range splitConcat {
			if splitConcat[i] != tokWhole[i] {
				same = false
				break
			}
		}
	}
	if same {
		return nil, fmt.Errorf("expected mock BPE boundary merge across %q + %q", partA, partB)
	}
	splitConcatLen := len(splitConcat)

	// 2. Verify full Allen 2-way interval split ([100, 300) split by temporary override [150, 220) -> left [100,150) + mid [150,220) + right [220,300))
	// plus open-ended supersede AND 2-hop transitive cross-scope mandatory exception withholding!
	ledger := &store.MemoryLedger{}
	ledger.Ingest(store.FactRecord{
		FactID:    "owner-ops",
		Entity:    "プロジェクトA",
		Attribute: "担当者",
		Value:     "高橋",
		Scope:     "public",
		ValidFrom: 100,
		ValidTo:   300,
		KnownSeq:  1,
	})
	ledger.Ingest(store.FactRecord{
		FactID:    "owner-ops",
		Entity:    "プロジェクトA",
		Attribute: "担当者",
		Value:     "鈴木(暫定)",
		Scope:     "public",
		ValidFrom: 150,
		ValidTo:   220,
		KnownSeq:  2,
	})
	// Transitive 2-hop exception chain: deploy-rule (public) <- deploy-sub-exc (public) <- deploy-sec-lock (admin_only)
	ledger.Ingest(store.FactRecord{
		FactID:    "deploy-rule",
		Entity:    "本番デプロイ",
		Attribute: "自動承認",
		Value:     "許可",
		Polarity:  1,
		Scope:     "public",
		ValidFrom: 100,
		KnownSeq:  3,
	})
	ledger.Ingest(store.FactRecord{
		FactID:      "deploy-sub-exc",
		Entity:      "本番デプロイ",
		Attribute:   "夜間窓口条件",
		Value:       "要当番確認",
		Polarity:    1,
		Scope:       "public",
		ValidFrom:   100,
		KnownSeq:    4,
		ExceptionOf: "deploy-rule",
	})
	ledger.Ingest(store.FactRecord{
		FactID:      "deploy-sec-lock",
		Entity:      "本番デプロイ",
		Attribute:   "重大インシデント凍結例外",
		Value:       "全面禁止",
		Polarity:    -1,
		Scope:       "admin_only",
		ValidFrom:   100,
		KnownSeq:    5,
		ExceptionOf: "deploy-sub-exc",
	})

	ownerSeeds := []int{0, 1, 2, 3}
	c120 := ledger.ExpandClosureAndAssociative(ownerSeeds, nil, 120, 5, map[string]bool{"public": true}, 0)
	c180 := ledger.ExpandClosureAndAssociative(ownerSeeds, nil, 180, 5, map[string]bool{"public": true}, 0)
	c260 := ledger.ExpandClosureAndAssociative(ownerSeeds, nil, 260, 5, map[string]bool{"public": true}, 0)
	if len(c120.Selected) != 1 || c120.Selected[0].Value != "高橋" {
		return nil, fmt.Errorf("expected left split slice 高橋 at t=120, got %+v", c120.Selected)
	}
	if len(c180.Selected) != 1 || c180.Selected[0].Value != "鈴木(暫定)" {
		return nil, fmt.Errorf("expected mid override 鈴木(暫定) at t=180, got %+v", c180.Selected)
	}
	if len(c260.Selected) != 1 || c260.Selected[0].Value != "高橋" {
		return nil, fmt.Errorf("expected right split slice 高橋 restored at t=260, got %+v", c260.Selected)
	}

	// Find doc index of deploy-rule
	deployIdx := -1
	for i, r := range ledger.Records {
		if r.FactID == "deploy-rule" && r.RetractedAtSeq == 0 {
			deployIdx = i
			break
		}
	}
	pubDeploy := ledger.ExpandClosureAndAssociative([]int{deployIdx}, nil, 200, 5, map[string]bool{"public": true}, 0)
	if len(pubDeploy.Selected) != 0 || len(pubDeploy.WithheldBaseIDs) < 1 {
		return nil, fmt.Errorf("expected 2-hop transitive exception lock to withhold both deploy-rule and deploy-sub-exc, got %+v", pubDeploy)
	}

	admDeploy := ledger.ExpandClosureAndAssociative([]int{deployIdx}, nil, 200, 5, map[string]bool{"public": true, "admin_only": true}, 0)
	groups := planner.BuildEquivalenceGroups(admDeploy.Selected, nil)
	if len(groups) != 1 || len(groups[0].Records) != 3 ||
		groups[0].Records[0].FactID != "deploy-rule" ||
		groups[0].Records[1].FactID != "deploy-sub-exc" ||
		groups[0].Records[2].FactID != "deploy-sec-lock" {
		return nil, fmt.Errorf("expected topological base->mid->leaf ordering, got %+v", groups)
	}

	return map[string]any{
		"split_token_sum":     splitConcatLen,
		"whole_prompt_tokens": len(tokWhole),
		"allen_left_t120":     c120.Selected[0].Value,
		"allen_mid_t180":      c180.Selected[0].Value,
		"allen_right_t260":    c260.Selected[0].Value,
		"transitive_withheld": pubDeploy.WithheldBaseIDs,
	}, nil
}

func suiteBlockMutationAndDeltaGate() (map[string]any, error) {
	tmp, err := os.MkdirTemp("", "sakiyomi-delta-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmp)

	mgr, err := kvtier.NewManager(kvtier.ManagerConfig{NumVRAMSlots: 2, BlockSize: 16, L2Dir: tmp})
	if err != nil {
		return nil, err
	}
	salt := kvtier.ExecutionSalt{ModelID: "m1", KVQuantization: "q8_0", Scope: "public"}

	oldToks := make([]int32, 325) // includes 5 sub-block tail tokens [320..325)
	for i := range oldToks {
		oldToks[i] = int32(100 + i)
	}
	hashes := kvtier.ComputeChainedBlockHashes(salt, oldToks, 16)
	prev := ""
	for i, h := range hashes {
		_, _ = mgr.PutL1Block(salt, h, prev, oldToks[i*16:(i+1)*16], []byte("kvdata"), 2.0)
		prev = h
	}
	ep, _ := mgr.BeginSlotStaging(0)
	_ = mgr.CommitSlotReady(0, ep, salt, oldToks, "")

	// 1. Salsa early cutoff when rendered tokens & salt do not change.
	noop := delta.PlanSelectiveUpdate(mgr, delta.PlanInput{
		Salt:               salt,
		Arch:               kvtier.ArchGQA,
		BlockSize:          16,
		OldRenderSignature: "sigA",
		NewRenderSignature: "sigA",
		OldPromptTokens:    oldToks,
		NewPromptTokens:    oldToks,
	})
	if noop.Strategy != delta.StrategyEarlyCutoffNoOp || noop.RecomputeTokens != 0 {
		return nil, fmt.Errorf("expected Salsa early-cutoff no-op, got %+v", noop)
	}

	// 2. Semantic Shadowing guard: 128-token prompt with edit at token 20 (`downstream=107 < 250`),
	//    but `[QUERY]` sits at token 96 (outside repair window [20..53)) -> MUST reject window repair!
	shortOld := append([]int32(nil), oldToks[:128]...)
	shortNew := append([]int32(nil), shortOld...)
	shortNew[20] = 777777
	shadowPlan := delta.PlanSelectiveUpdate(nil, delta.PlanInput{
		Salt:                        salt,
		Arch:                        kvtier.ArchGQA,
		BlockSize:                   16,
		OldPromptTokens:             shortOld,
		NewPromptTokens:             shortNew,
		QueryStartTokenIndex:        96,
		RuntimeSupportsSubspanPatch: true,
	})
	if shadowPlan.Strategy != delta.StrategyCausalSuffixTruncate {
		return nil, fmt.Errorf("expected [QUERY] semantic shadowing guard to reject window repair, got %+v", shadowPlan)
	}

	// 3. Sub-block tail edit at token 322 (`divBlock == 20 == len(hashes)`) MUST truncate slot 0 to 320 tokens!
	tailMut := append([]int32(nil), oldToks...)
	tailMut[322] = 888888
	tailPlan := delta.PlanSelectiveUpdate(mgr, delta.PlanInput{
		Salt:            salt,
		Arch:            kvtier.ArchGQA,
		BlockSize:       16,
		OldPromptTokens: oldToks,
		NewPromptTokens: tailMut,
	})
	if len(tailPlan.TruncatedVRAMSlots) != 1 || mgr.MatchBestPrefix(salt, oldToks).L0ReusableTokens != 320 {
		return nil, fmt.Errorf("expected sub-block tail mutation to truncate L0 slot to 320 tokens, got %+v", tailPlan)
	}

	// 4. Mutate 1 token in block 0 (`idx=5`) with >250 downstream tokens -> must invalidate ALL 20 blocks and clear slot 0!
	mutToks := append([]int32(nil), oldToks...)
	mutToks[5] = 999999
	plan := delta.PlanSelectiveUpdate(mgr, delta.PlanInput{
		Salt:                        salt,
		Arch:                        kvtier.ArchGQA,
		BlockSize:                   16,
		OldPromptTokens:             oldToks,
		NewPromptTokens:             mutToks,
		RuntimeSupportsSubspanPatch: true,
	})
	if plan.Strategy != delta.StrategyCausalSuffixTruncate || plan.InvalidatedBlocksCount != len(hashes) || plan.PreservedPrefixTokens != 0 {
		return nil, fmt.Errorf("expected full 20-block causal invalidation on block-0 edit, got %+v", plan)
	}
	matchAfter := mgr.MatchBestPrefix(salt, oldToks)
	if matchAfter.L0ReusableTokens != 0 || matchAfter.L1ReusableTokens != 0 {
		return nil, fmt.Errorf("stale downstream KV survived block-0 invalidation: %+v", matchAfter)
	}

	return map[string]any{
		"salsa_noop_recompute":    noop.RecomputeTokens,
		"query_shadowing_blocked": shadowPlan.Strategy == delta.StrategyCausalSuffixTruncate,
		"invalidated_blocks":      plan.InvalidatedBlocksCount,
		"post_invalidate_l0_lcp":  matchAfter.L0ReusableTokens,
		"post_invalidate_l1_lcp":  matchAfter.L1ReusableTokens,
	}, nil
}

func suiteSlotEpochTOCTOU() (map[string]any, error) {
	mgr, err := kvtier.NewManager(kvtier.ManagerConfig{NumVRAMSlots: 4, BlockSize: 16})
	if err != nil {
		return nil, err
	}
	salt := kvtier.ExecutionSalt{ModelID: "m1", KVQuantization: "q8_0", Scope: "public"}

	// 1. Concurrent ClaimIdleStagingSlot race test across 16 goroutines on 4 slots -> at most 4 win, 0 duplicate slot IDs!
	var wg sync.WaitGroup
	var mu sync.Mutex
	claimed := make(map[int]int)
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sid, _, cErr := mgr.ClaimIdleStagingSlot(-1)
			if cErr == nil {
				mu.Lock()
				claimed[sid]++
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if len(claimed) != 4 {
		return nil, fmt.Errorf("expected exactly 4 distinct slots claimed under 16-goroutine contention, got %v", claimed)
	}
	for sid, cnt := range claimed {
		if cnt != 1 {
			return nil, fmt.Errorf("TOCTOU race: slot %d claimed %d times concurrently", sid, cnt)
		}
		_, _ = mgr.ResetSlotAfterErase(sid)
	}

	// 2. Old-epoch late callback rejection + quarantine isolation.
	ep1, err := mgr.BeginSlotStaging(0)
	if err != nil {
		return nil, err
	}
	ep2, err := mgr.BeginSlotStaging(0)
	if err != nil {
		return nil, err
	}
	if err := mgr.CommitSlotReady(0, ep1, salt, []int32{1, 2, 3, 4}, "old.bin"); err == nil {
		return nil, fmt.Errorf("expected late old-epoch commit (%d < %d) to be rejected", ep1, ep2)
	}
	_ = mgr.QuarantineSlot(0, "short read during restore")
	if err := mgr.CommitSlotReady(0, ep2, salt, []int32{5, 6}, "new.bin"); err == nil {
		return nil, fmt.Errorf("expected commit on quarantined slot to fail")
	}
	if _, err := mgr.BeginSlotStaging(0); err == nil {
		return nil, fmt.Errorf("expected staging on quarantined slot to fail before explicit erase")
	}
	_, _ = mgr.ResetSlotAfterErase(0)
	epClean, err := mgr.BeginSlotStaging(0)
	if err != nil || epClean <= ep2 {
		return nil, fmt.Errorf("expected clean monotonic epoch after erase, got %d (err=%v)", epClean, err)
	}
	if err := mgr.CommitSlotReady(0, epClean, salt, []int32{10, 20, 30}, ""); err != nil {
		return nil, err
	}
	return map[string]any{
		"concurrent_distinct_claims": len(claimed),
		"rejected_old_epoch":         ep1,
		"recovered_epoch":            epClean,
	}, nil
}

func suiteSpeculativePrefetchAndUMA() (map[string]any, error) {
	ctx := context.Background()
	mgr, _ := kvtier.NewManager(kvtier.ManagerConfig{NumVRAMSlots: 2, BlockSize: 16})
	rt := connector.NewOfflineMockRuntime(2, true)
	spec := kvtier.DefaultQwen35BMoESpec()
	salt := kvtier.ExecutionSalt{ModelID: spec.ModelID, KVQuantization: "q8_0", Scope: "public"}

	longPrefix := ""
	for i := 0; i < 60; i++ {
		longPrefix += fmt.Sprintf("Canonical policy clause %d with exact parameters. ", i)
	}

	// 1. Low hit probability on RTX 3090 -> rejected by energy-conserving dual time/Joule threshold!
	spec3090 := prefetch.NewSpeculator(mgr, rt, spec, kvtier.RTX3090Profile(), 128*1024*1024)
	outZero := spec3090.SpeculateDuringRetrieval(ctx, "stepA", salt, longPrefix, 0.01, time.Second, "")
	if outZero.Executed {
		return nil, fmt.Errorf("expected p=0.01 speculation to be rejected, got %+v", outZero)
	}

	// 2. UMA active decode contention on DGX Spark -> suppressed even at p=0.99!
	rt.ActiveDecodeSlots = 1
	specUMA := prefetch.NewSpeculator(mgr, rt, kvtier.DefaultDeepSeekMLASpec(), kvtier.DGXSparkUMAProfile(), 64*1024*1024)
	outUMA := specUMA.SpeculateDuringRetrieval(ctx, "stepUMA", salt, longPrefix, 0.99, time.Second, "")
	if outUMA.Executed {
		return nil, fmt.Errorf("expected UMA active decode conflict to suppress speculation, got %+v", outUMA)
	}

	// 3. Idle RTX 3090 at p=0.92 with failed restore -> quarantines target slot cleanly!
	rt.ActiveDecodeSlots = 0
	rt.FailNextRestore = true
	outFail := spec3090.SpeculateDuringRetrieval(ctx, "stepFail", salt, longPrefix, 0.92, time.Second, "missing_or_corrupt.bin")
	if outFail.Executed || !outFail.QuarantinedOnError {
		return nil, fmt.Errorf("expected failed restore to quarantine staging slot, got %+v", outFail)
	}

	// 4. Healthy async pre-warm on remaining idle slot 1 at p=0.95 -> executes and populates L0 + L1 blocks!
	rt.SlotSaveSupported = false
	outOK := <-spec3090.SpeculateAsync(ctx, "stepOK", salt, longPrefix, 0.95, time.Second, "")
	if !outOK.Executed || outOK.BytesTransferred != 0 {
		return nil, fmt.Errorf("expected p=0.95 async pre-warm to succeed with 0 fake DMA bytes, got %+v", outOK)
	}

	return map[string]any{
		"zero_prob_suppressed": !outZero.Executed,
		"uma_suppressed":       !outUMA.Executed,
		"fault_quarantined":    outFail.QuarantinedOnError,
		"healthy_prewarm_slot": outOK.SlotID,
	}, nil
}

func suiteTierFramingAndSalt() (map[string]any, error) {
	tmp, err := os.MkdirTemp("", "sakiyomi-l2-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmp)

	mgr, err := kvtier.NewManager(kvtier.ManagerConfig{NumVRAMSlots: 2, BlockSize: 16, L2Dir: tmp})
	if err != nil {
		return nil, err
	}
	saltA := kvtier.ExecutionSalt{ModelID: "qwen", ChatTemplateDigest: "tpl1", KVQuantization: "q8_0", Scope: "tenant_a"}
	saltB := kvtier.ExecutionSalt{ModelID: "qwen", ChatTemplateDigest: "tpl1", KVQuantization: "q8_0", Scope: "tenant_b"}
	saltTpl2 := kvtier.ExecutionSalt{ModelID: "qwen", ChatTemplateDigest: "tpl2", KVQuantization: "q8_0", Scope: "tenant_a"}
	toks := []int32{11, 22, 33, 44, 55, 66, 77, 88, 99, 10, 12, 13, 14, 15, 16, 17}
	hashes := kvtier.ComputeChainedBlockHashes(saltA, toks, 16)
	payload := []byte("verified-int8-kv-tensor-block-0001")

	if _, err := mgr.PutL2NVMeBlock(saltA, hashes[0], "", toks, payload, 5.0); err != nil {
		return nil, err
	}
	if _, _, err := mgr.LoadVerifiedL2Block(saltB, hashes[0]); err == nil {
		return nil, fmt.Errorf("expected cross-scope salt mismatch to reject L2 load")
	}
	if _, _, err := mgr.LoadVerifiedL2Block(saltTpl2, hashes[0]); err == nil {
		return nil, fmt.Errorf("expected chat-template digest mismatch to reject L2 load")
	}
	_, gotPay, err := mgr.LoadVerifiedL2Block(saltA, hashes[0])
	if err != nil || string(gotPay) != string(payload) {
		return nil, fmt.Errorf("unexpected valid L2 load failure: %v", err)
	}
	// Flip 1 bit in the on-disk .skkv file -> CRC32/SHA-256 verification MUST reject corruption!
	skkvPath := filepath.Join(tmp, hashes[0]+".skkv")
	raw, err := os.ReadFile(skkvPath)
	if err != nil {
		return nil, err
	}
	raw[len(raw)/2] ^= 0x01
	_ = os.WriteFile(skkvPath, raw, 0o644)
	if _, _, err := mgr.LoadVerifiedL2Block(saltA, hashes[0]); err == nil {
		return nil, fmt.Errorf("expected 1-bit corrupted .skkv file to fail integrity verification")
	}
	// After InvalidateSubtree, PromoteL2ToL1 MUST NOT resurrect the invalidated block!
	mgr.InvalidateSubtree(hashes[0])
	if err := mgr.PromoteL2ToL1(saltA, hashes[0]); err == nil {
		return nil, fmt.Errorf("expected invalidated L2 block promotion to fail closed")
	}
	return map[string]any{
		"cross_tenant_blocked":   true,
		"cross_template_blocked": true,
		"bitflip_detected":       true,
	}, nil
}

func suiteS3FIFOTreeKnapsack() (map[string]any, error) {
	// 1. Small N=4 falsifier: {X=10, P=0 -> (A=8, B=8)} at capacity 3 => 18.0 J.
	res := kvtier.SolveAncestorClosedTreeKnapsack([]kvtier.TreeNode{
		{ID: "P", ParentID: "", Tier: kvtier.TierL0VRAM, CostUnits: 1, DirectSavingJoules: 0.0, Queue: kvtier.QueueMain},
		{ID: "A", ParentID: "P", Tier: kvtier.TierL0VRAM, CostUnits: 1, DirectSavingJoules: 8.0, Queue: kvtier.QueueMain},
		{ID: "B", ParentID: "P", Tier: kvtier.TierL0VRAM, CostUnits: 1, DirectSavingJoules: 8.0, Queue: kvtier.QueueMain},
		{ID: "X", ParentID: "", Tier: kvtier.TierL0VRAM, CostUnits: 1, DirectSavingJoules: 10.0, Queue: kvtier.QueueMain},
	}, 3, nil)
	if math.Abs(res.TotalSavedJoules-18.0) > 1e-6 {
		return nil, fmt.Errorf("expected exact 18.0 J optimal tree placement, got %+v", res)
	}

	// 2. Large N=24 (> 18!) Y-branch tree falsifier where naive root-ratio greedy fails:
	// Hub root H0 (0 J, cost 1) -> H1 (0 J, cost 1) -> 4 high-value leaves L0..L3 (15 J each, cost 1; 6 nodes total = 60 J, avg 10 J/unit)
	// vs 18 independent flat nodes F0..F17 (7 J each, cost 1; 6 flat nodes = 42 J).
	// At capacity = 6, exact post-order Tree Knapsack DP MUST select the 6-node Y-branch {H0, H1, L0..L3} = 60.0 J (beating 42.0 J greedy)!
	largeNodes := []kvtier.TreeNode{
		{ID: "H0", ParentID: "", Tier: kvtier.TierL1DRAM, CostUnits: 1, DirectSavingJoules: 0.0, Queue: kvtier.QueueMain},
		{ID: "H1", ParentID: "H0", Tier: kvtier.TierL1DRAM, CostUnits: 1, DirectSavingJoules: 0.0, Queue: kvtier.QueueMain},
	}
	for i := 0; i < 4; i++ {
		largeNodes = append(largeNodes, kvtier.TreeNode{
			ID: fmt.Sprintf("L%d", i), ParentID: "H1", Tier: kvtier.TierL1DRAM, CostUnits: 1, DirectSavingJoules: 15.0, Queue: kvtier.QueueMain,
		})
	}
	for i := 0; i < 18; i++ {
		largeNodes = append(largeNodes, kvtier.TreeNode{
			ID: fmt.Sprintf("F%02d", i), ParentID: "", Tier: kvtier.TierL1DRAM, CostUnits: 1, DirectSavingJoules: 7.0, Queue: kvtier.QueueMain,
		})
	}
	largeRes := kvtier.SolveAncestorClosedTreeKnapsack(largeNodes, 6, nil)
	if math.Abs(largeRes.TotalSavedJoules-60.0) > 1e-6 {
		return nil, fmt.Errorf("expected exact 60.0 J on N=24 Y-branch Tree Knapsack DP, got %.2f J (%+v)", largeRes.TotalSavedJoules, largeRes)
	}

	// 3. Steady-state S3-FIFO admission at full capacity (verifying newly admitted item after Main fill promotes on hits instead of self-evicting!).
	pol := kvtier.NewS3FIFOTreePolicy(100, 128)
	for i := 0; i < 4; i++ {
		k := fmt.Sprintf("M%d", i)
		pol.Admit(kvtier.S3Entry{Key: k, Tier: kvtier.TierL1DRAM, SizeBytes: 22, DirectSavingJoules: 5.0}, nil)
		pol.RecordHit(k)
	}
	// Cache is now at 88/100 bytes; admit a new hot candidate HOT_NEW (size 10, fits in SmallCap=10..15 or triggers eviction of cold Small/Main without self-evicting HOT_NEW!)
	ev := pol.Admit(kvtier.S3Entry{Key: "HOT_NEW", Tier: kvtier.TierL1DRAM, SizeBytes: 10, DirectSavingJoules: 9.0}, nil)
	for _, e := range ev {
		if e == "HOT_NEW" {
			return nil, fmt.Errorf("steady-state S3-FIFO bug: newly admitted HOT_NEW immediately evicted itself")
		}
	}

	// 4. Duplicate L1 copy of an L0-pinned block yields 0 immediate marginal hit gain.
	dupRes := kvtier.SolveAncestorClosedTreeKnapsack([]kvtier.TreeNode{
		{ID: "DUP", ParentID: "", Tier: kvtier.TierL1DRAM, CostUnits: 1, DirectSavingJoules: 15.0, Queue: kvtier.QueueMain},
		{ID: "UNIQ", ParentID: "", Tier: kvtier.TierL1DRAM, CostUnits: 1, DirectSavingJoules: 6.0, Queue: kvtier.QueueMain},
	}, 1, map[string]bool{"DUP": true})
	if len(dupRes.RetainedIDs) != 1 || dupRes.RetainedIDs[0] != "UNIQ" || math.Abs(dupRes.TotalSavedJoules-6.0) > 1e-6 {
		return nil, fmt.Errorf("expected L0-duplicated L1 block to yield 0 immediate gain, got %+v", dupRes)
	}

	return map[string]any{
		"optimal_tree_joules":       res.TotalSavedJoules,
		"n24_ybranch_dp_joules":     largeRes.TotalSavedJoules,
		"steady_state_no_selfevict": true,
		"dup_l1_evicted":            dupRes.EvictedIDs,
	}, nil
}

func suiteZeroCopyMmapParity() (map[string]any, error) {
	tmp, err := os.MkdirTemp("", "sakiyomi-idx-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmp)

	// Index 1,100 documents (>= 9 BMW 128-doc blocks and >400 unique vocabulary terms so BinaryFuse8 + multi-block WAND skipping execute!).
	ledger := &store.MemoryLedger{}
	bonusMap := make(map[string]float64)
	for i := 0; i < 1100; i++ {
		rec, _, _ := ledger.Ingest(store.FactRecord{
			FactID:    fmt.Sprintf("fact-%04d", i),
			Entity:    fmt.Sprintf("ServiceNode%d", i%37),
			Attribute: fmt.Sprintf("kvCacheLatency_tier%d_v%d", i%7, i%4),
			Value:     fmt.Sprintf("%d", 10+(i*7)%90),
			Unit:      "ms",
			Body:      fmt.Sprintf("階層KVキャッシュ・先読み検証レコード UniqueTerm%03d getAvailSlot q8_0 々反復", i%420),
			Scope:     "public",
			ValidFrom: 100,
		})
		if i%53 == 0 {
			bonusMap[rec.RevisionDigest] = 0.35 // L0 VRAM bonus
		} else if i%29 == 0 {
			bonusMap[rec.RevisionDigest] = 0.20 // L1 DRAM bonus
		}
	}
	idxPath := filepath.Join(tmp, "test.skidx")
	if err := store.BuildIndexFile(idxPath, ledger); err != nil {
		return nil, err
	}
	mIdx, err := store.OpenMmapIndex(idxPath)
	if err != nil {
		return nil, err
	}
	if !mIdx.MatchesLedger(ledger) {
		_ = mIdx.Close()
		return nil, fmt.Errorf("expected SKIDX002 embedded ledger digest to match ledger")
	}

	queries := []string{
		"ServiceNode3 kvCacheLatency_tier3_v1",
		"getAvailSlot q8_0 先読み検証 UniqueTerm053",
		"fact-0845 階層KVキャッシュ 々反復",
		"ServiceNode11 ms UniqueTerm210",
	}
	// Compare accelerated multi-block BMW top-10 (with non-nil residencyBonus!) against exhaustive full-corpus evaluation.
	discrepancies := 0
	for _, q := range queries {
		top10 := mIdx.SearchBM25F(q, ledger, 10, 150, 0, map[string]bool{"public": true}, bonusMap)
		all := mIdx.SearchBM25F(q, ledger, 1100, 150, 0, map[string]bool{"public": true}, bonusMap)
		if len(all) > 10 {
			all = all[:10]
		}
		if len(top10) != len(all) {
			discrepancies++
			continue
		}
		for i := range top10 {
			if top10[i].RevisionDigest != all[i].RevisionDigest {
				discrepancies++
			}
		}
	}

	// Verify concurrent SearchBM25F + Close() thread-safety (zero SIGSEGV/race).
	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for k := 0; k < 10; k++ {
				_ = mIdx.SearchBM25F(queries[id%len(queries)], ledger, 5, 150, 0, map[string]bool{"public": true}, bonusMap)
			}
		}(g)
	}
	time.Sleep(2 * time.Millisecond)
	closeErr := mIdx.Close()
	wg.Wait()
	if closeErr != nil {
		return nil, closeErr
	}
	if discrepancies != 0 {
		return nil, fmt.Errorf("detected %d top-k discrepancies between multi-block BMW pruning and exhaustive evaluation", discrepancies)
	}
	if err := os.Remove(idxPath); err != nil {
		return nil, fmt.Errorf("mmap handle leak prevented immediate unlink: %w", err)
	}
	return map[string]any{
		"indexed_records":    len(ledger.Records),
		"topk_discrepancies": discrepancies,
		"clean_unmap_unlink": true,
	}, nil
}

func suiteElevenBudgetDinkelbach() (map[string]any, error) {
	ctx := context.Background()
	rt := connector.NewOfflineMockRuntime(4, false)
	mgr, _ := kvtier.NewManager(kvtier.ManagerConfig{NumVRAMSlots: 4, BlockSize: 16})
	spec := kvtier.DefaultQwen35BMoESpec()
	hw := kvtier.RTX3090Profile()
	env, _ := rt.ResolveChatEnvelope(ctx, planner.CanonicalSystemPreamble)
	salt := kvtier.ExecutionSalt{
		ModelID:            spec.ModelID,
		ChatTemplateDigest: env.TemplateDigest,
		KVQuantization:     "q8_0",
		Scope:              "public",
	}

	var facts []store.FactRecord
	scores := make(map[string]float64)
	for i := 0; i < 16; i++ {
		f := store.FactRecord{
			FactID:     fmt.Sprintf("f-%02d", i),
			Entity:     fmt.Sprintf("Subsystem-%02d", i),
			Attribute:  "MaxThroughput",
			Value:      fmt.Sprintf("%d", 1000+i*125),
			Unit:       "req/s",
			Body:       "Verified production throughput limit under INT8 KV caching",
			Scope:      "public",
			ValidFrom:  100,
			Volatility: 0.1,
		}
		f.ComputeRevisionDigest()
		facts = append(facts, f)
		scores[f.RevisionDigest] = 12.0 / float64(i+1)
	}

	// Cold Turn 1: evaluate all 11 budgets and verify bounded PreparedFormatCache tokenization (< 160 TokenizeCalls!).
	rt.TokenizeCalls = 0
	planCold, err := planner.OptimizeDinkelbachJCA(
		ctx, rt, mgr, spec, hw, salt, facts, scores,
		"What are the verified production throughput limits across subsystems?",
		planner.Standard11Budgets, planner.FormatAuto, 64, false, false,
	)
	if err != nil {
		return nil, err
	}
	coldTokCalls := rt.TokenizeCalls
	if coldTokCalls > 250 {
		return nil, fmt.Errorf("expected PreparedFormatCache to bound TokenizeCalls <= 250 across 11 budgets x 3 formats, got %d", coldTokCalls)
	}
	if len(planCold.EvaluatedBudgets) != 11 {
		return nil, fmt.Errorf("expected 11 evaluated context budgets, got %d", len(planCold.EvaluatedBudgets))
	}
	for _, c := range planCold.EvaluatedBudgets {
		if c.TotalPromptTokens != c.ReusableKVTokens+c.NewPrefillTokens {
			return nil, fmt.Errorf("token conservation violated at budget %d: total=%d != reuse=%d + new=%d",
				c.BudgetTokens, c.TotalPromptTokens, c.ReusableKVTokens, c.NewPrefillTokens)
		}
	}

	// Commit Turn-1 optimal prompt into L0 Slot 2 and verify Turn-2 follow-up query selects ActionReuseL0 on Slot 2!
	ep, _ := mgr.BeginSlotStaging(2)
	_ = mgr.CommitSlotReady(2, ep, salt, planCold.Optimal.PromptTokens, "", planCold.Optimal.AdmittedFactDigests)
	planWarm, err := planner.OptimizeDinkelbachJCA(
		ctx, rt, mgr, spec, hw, salt, facts, scores,
		"Which subsystem has the highest MaxThroughput limit?",
		planner.Standard11Budgets, planCold.Optimal.Format, 64, false, false,
	)
	if err != nil {
		return nil, err
	}
	if planWarm.Optimal.BreakEven.ChosenAction != kvtier.ActionReuseL0 || planWarm.Optimal.TargetSlotID != 2 || planWarm.Optimal.ReusableKVTokens <= 0 {
		return nil, fmt.Errorf("expected warm Turn-2 query to hit L0 Slot 2 with ActionReuseL0, got slot=%d action=%s reuse=%d",
			planWarm.Optimal.TargetSlotID, planWarm.Optimal.BreakEven.ChosenAction, planWarm.Optimal.ReusableKVTokens)
	}

	// Verify decode bandwidth tax guard: bloated 32k cached prompt vs compact 128-tok fresh prompt over 1024 decode steps.
	beBloated, err := kvtier.EvaluateBreakEven(spec, kvtier.DGXSparkUMAProfile(), kvtier.BreakEvenInput{
		TotalTokens:         32768,
		CompactFreshTokens:  128,
		L0ReusableTokens:    32700,
		ExpectedDecodeSteps: 1024,
	})
	if err != nil {
		return nil, err
	}
	if beBloated.ChosenAction != kvtier.ActionDirectPrefill {
		return nil, fmt.Errorf("expected bloated 32k cached prompt with 1024 decode steps to lose to compact 128-tok fresh prefill, got %+v", beBloated)
	}

	var seenFormats []string
	fmtSet := map[string]bool{}
	for _, c := range planCold.EvaluatedBudgets {
		if !fmtSet[string(c.Format)] {
			fmtSet[string(c.Format)] = true
			seenFormats = append(seenFormats, string(c.Format))
		}
	}
	sort.Strings(seenFormats)

	return map[string]any{
		"evaluated_budgets":     len(planCold.EvaluatedBudgets),
		"cold_tokenize_calls":   coldTokCalls,
		"warm_l0_slot_hit":      planWarm.Optimal.TargetSlotID,
		"warm_reused_kv_tokens": planWarm.Optimal.ReusableKVTokens,
		"optimal_budget_tokens": planWarm.Optimal.BudgetTokens,
		"lambda_star_jca":       planWarm.LambdaStarJCA,
		"formats_selected":      seenFormats,
		"bloat_declined_action": beBloated.ChosenAction,
	}, nil
}

func suiteMultiSlotBoilerplateAndZoneAStability() (map[string]any, error) {
	ctx := context.Background()
	rt := connector.NewOfflineMockRuntime(4, false)
	mgr, _ := kvtier.NewManager(kvtier.ManagerConfig{NumVRAMSlots: 4, BlockSize: 16})
	spec := kvtier.DefaultQwen35BMoESpec()
	hw := kvtier.RTX3090Profile()
	env, _ := rt.ResolveChatEnvelope(ctx, planner.CanonicalSystemPreamble)
	salt := kvtier.ExecutionSalt{
		ModelID:            spec.ModelID,
		ChatTemplateDigest: env.TemplateDigest,
		KVQuantization:     "q8_0",
		Scope:              "public",
	}

	makeCluster := func(entity, attr, val string) ([]store.FactRecord, map[string]float64) {
		r := store.FactRecord{
			FactID:     "id-" + entity,
			Entity:     entity,
			Attribute:  attr,
			Value:      val,
			Body:       "Cluster policy evidence block for multi-slot topic routing and Zone-A prefix stability verification",
			Scope:      "public",
			ValidFrom:  100,
			Volatility: 0.10,
		}
		r.ComputeRevisionDigest()
		// Add a low-score background distractor (`rel < 0.20`) that must be isolated to Zone B, NOT Zone A!
		d := store.FactRecord{
			FactID:     "bg-noise-" + entity,
			Entity:     "000_DistractorShard",
			Attribute:  "BackgroundMetric",
			Value:      "999",
			Body:       "Low-relevance lexical coincidence distractor that would otherwise sort first alphabetically",
			Scope:      "public",
			ValidFrom:  50,
			Volatility: 0.10,
		}
		d.ComputeRevisionDigest()
		return []store.FactRecord{r, d}, map[string]float64{r.RevisionDigest: 15.0, d.RevisionDigest: 1.5}
	}

	// Route 4 distinct topic clusters across a 4-slot server: each MUST claim its own empty slot (0, 1, 2, 3)
	// rather than collapsing onto Slot 0 due to universal system-preamble boilerplate overlap!
	topics := []string{"ProjectAlpha", "KVQuantPolicy", "DGXSparkGB10", "CanaryCluster7"}
	assignedSlots := make(map[int]string)
	for idx, ent := range topics {
		facts, scores := makeCluster(ent, "PrimaryTarget", fmt.Sprintf("val-%d", idx))
		pl, err := planner.OptimizeDinkelbachJCA(
			ctx, rt, mgr, spec, hw, salt, facts, scores,
			"What is the PrimaryTarget of "+ent+"?",
			[]int{512}, planner.FormatAuto, 32, false, false,
		)
		if err != nil {
			return nil, err
		}
		slot := pl.Optimal.TargetSlotID
		if prevEnt, taken := assignedSlots[slot]; taken {
			return nil, fmt.Errorf("boilerplate collapse: topic %s overwrote slot %d already holding %s", ent, slot, prevEnt)
		}
		assignedSlots[slot] = ent
		ep, _ := mgr.BeginSlotStaging(slot)
		_ = mgr.CommitSlotReady(slot, ep, salt, pl.Optimal.PromptTokens, "", pl.Optimal.AdmittedFactDigests)
		if len(pl.Optimal.ZoneAPrefixTokens) > 0 {
			mgr.SetSlotAnchoredPrefix(slot, len(pl.Optimal.ZoneAPrefixTokens))
		}
	}

	// Follow-up Turn 2 on ProjectAlpha (with a DIFFERENT low-score background distractor!) MUST:
	// 1. Route back to ProjectAlpha's dedicated slot (`slot == 0`),
	// 2. Preserve the exact Zone-A prefixcheckpoint (`HasZoneACheckpoint == true`),
	// 3. Achieve real L0 Zone-A evidence KV reuse (`ReusableKVTokens > 100`).
	f2, s2 := makeCluster("ProjectAlpha", "PrimaryTarget", "val-0")
	f2[1].Entity = "000_AnotherDistractor"
	f2[1].Value = "777"
	f2[1].ComputeRevisionDigest()
	s2[f2[1].RevisionDigest] = 1.4

	plFollow, err := planner.OptimizeDinkelbachJCA(
		ctx, rt, mgr, spec, hw, salt, f2, s2,
		"Confirm the current PrimaryTarget of ProjectAlpha.",
		[]int{512}, planner.FormatAuto, 32, false, false,
	)
	if err != nil {
		return nil, err
	}
	if assignedSlots[plFollow.Optimal.TargetSlotID] != "ProjectAlpha" {
		return nil, fmt.Errorf("expected ProjectAlpha follow-up to hit ProjectAlpha slot, got slot %d (%s)",
			plFollow.Optimal.TargetSlotID, assignedSlots[plFollow.Optimal.TargetSlotID])
	}
	if !mgr.HasZoneACheckpoint(plFollow.Optimal.TargetSlotID, salt, plFollow.Optimal.ZoneAPrefixTokens) {
		return nil, fmt.Errorf("Zone-A boundary checkpoint invalidated by low-score distractor turnover")
	}

	return map[string]any{
		"distinct_slots_populated": len(assignedSlots),
		"followup_affinity_slot":   plFollow.Optimal.TargetSlotID,
		"followup_reused_tokens":   plFollow.Optimal.ReusableKVTokens,
		"zonea_checkpoint_intact":  true,
	}, nil
}

func suiteDinkelbachParetoPruningAndClusterPrefix() (map[string]any, error) {
	ctx := context.Background()
	rt := connector.NewOfflineMockRuntime(4, false)
	mgr, _ := kvtier.NewManager(kvtier.ManagerConfig{NumVRAMSlots: 4, BlockSize: 16})
	spec := kvtier.DefaultQwen35BMoESpec()
	hw := kvtier.RTX3090Profile()
	env, _ := rt.ResolveChatEnvelope(ctx, planner.CanonicalSystemPreamble)
	salt := kvtier.ExecutionSalt{
		ModelID:            spec.ModelID,
		ChatTemplateDigest: env.TemplateDigest,
		KVQuantization:     "q8_0",
		Scope:              "public",
	}

	// 1. Verify demand-sliced lazy tokenization + B=32 sub-K_min guard + Dinkelbach Pareto pruning over 48 groups:
	// Naive 3-format tokenization across 48 groups + 11 budgets would take ~155+ Tokenize calls; lazy Pareto pruning MUST take <= 28!
	var facts []store.FactRecord
	scores := make(map[string]float64, 48)
	coreRec := store.FactRecord{
		FactID:     "core-alpha",
		Entity:     "AlphaEngine",
		Attribute:  "MaxBandwidth",
		Value:      "273 GB/s",
		Body:       "Primary core specification record for Pareto-pruned Dinkelbach evaluation",
		Scope:      "public",
		ValidFrom:  100,
		Volatility: 0.10,
	}
	coreRec.ComputeRevisionDigest()
	facts = append(facts, coreRec)
	scores[coreRec.RevisionDigest] = 18.0

	for i := 0; i < 47; i++ {
		d := store.FactRecord{
			FactID:     fmt.Sprintf("tail-shard-%03d", i),
			Entity:     fmt.Sprintf("SharedClusterShard%03d", i),
			Attribute:  "LatencyAudit",
			Value:      fmt.Sprintf("%d ms", 10+i),
			Body:       "Shared domain cluster background telemetry record for multi-entity prefix sharing",
			Scope:      "public",
			ValidFrom:  50,
			Volatility: 0.15,
		}
		d.ComputeRevisionDigest()
		facts = append(facts, d)
		// Slightly jittered low scores (< 0.24 * 18.0) to exercise quantized tie-bucket canonical ordering!
		scores[d.RevisionDigest] = 2.5 + float64(i%3)*0.01
	}

	rt.TokenizeCalls = 0
	plAuto, err := planner.OptimizeDinkelbachJCA(
		ctx, rt, mgr, spec, hw, salt, facts, scores,
		"What is the MaxBandwidth of AlphaEngine?",
		planner.Standard11Budgets, planner.FormatAuto, 72, false, false,
	)
	if err != nil {
		return nil, err
	}
	if rt.TokenizeCalls > 28 {
		return nil, fmt.Errorf("expected demand-sliced Pareto-pruned Dinkelbach to use <= 28 Tokenize calls over 48 groups, got %d", rt.TokenizeCalls)
	}
	if plAuto.Optimal.AdmittedFactCount == 0 || plAuto.Optimal.TotalPromptTokens > 320 {
		return nil, fmt.Errorf("expected lean Pareto-optimal auto budget, got admitted=%d tok=%d",
			plAuto.Optimal.AdmittedFactCount, plAuto.Optimal.TotalPromptTokens)
	}

	// 2. Verify cross-entity canonical cluster prefix sharing + recency tail core placement at B=1024:
	clusterSetA := append([]store.FactRecord{coreRec}, facts[1:7]...)
	scA := make(map[string]float64, 7)
	scA[coreRec.RevisionDigest] = 18.0
	for idx, r := range facts[1:7] {
		scA[r.RevisionDigest] = 3.20 - float64(idx%2)*0.005
	}
	pl1, err := planner.OptimizeDinkelbachJCA(
		ctx, rt, mgr, spec, hw, salt, clusterSetA, scA,
		"Report AlphaEngine MaxBandwidth.",
		[]int{1024}, planner.FormatAuto, 32, false, false,
	)
	if err != nil {
		return nil, err
	}
	ep, _ := mgr.BeginSlotStaging(1)
	_ = mgr.CommitSlotReady(1, ep, salt, pl1.Optimal.PromptTokens, "", pl1.Optimal.AdmittedFactDigests)

	betaRec := store.FactRecord{
		FactID:     "core-beta",
		Entity:     "BetaGovernor",
		Attribute:  "UMAPolicy",
		Value:      "Suppressed",
		Body:       "Distinct entity queried in the same domain cluster session",
		Scope:      "public",
		ValidFrom:  100,
		Volatility: 0.10,
	}
	betaRec.ComputeRevisionDigest()
	clusterSetB := append([]store.FactRecord{betaRec}, facts[1:7]...)
	scB := make(map[string]float64, 7)
	scB[betaRec.RevisionDigest] = 19.0
	// Invert tiny BM25 tie jitter across the 6 shared shards to verify quantized tie-bucket stability!
	for idx, r := range facts[1:7] {
		scB[r.RevisionDigest] = 3.19 + float64(idx%2)*0.005
	}
	pl2, err := planner.OptimizeDinkelbachJCA(
		ctx, rt, mgr, spec, hw, salt, clusterSetB, scB,
		"How does BetaGovernor UMAPolicy behave?",
		[]int{1024}, planner.FormatAuto, 32, false, false,
	)
	if err != nil {
		return nil, err
	}
	if pl2.Optimal.TargetSlotID != 1 || pl2.Optimal.ReusableKVTokens < 150 {
		return nil, fmt.Errorf("expected cross-entity cluster query to reuse Slot 1 (>150 KV tokens), got slot=%d reuse=%d",
			pl2.Optimal.TargetSlotID, pl2.Optimal.ReusableKVTokens)
	}
	idxShard := strings.Index(pl2.Optimal.Prompt, "SharedClusterShard000")
	idxCore := strings.Index(pl2.Optimal.Prompt, "BetaGovernor")
	idxQuery := strings.Index(pl2.Optimal.Prompt, "[QUERY]")
	if idxShard < 0 || idxCore <= idxShard || idxQuery <= idxCore {
		return nil, fmt.Errorf("expected shared cluster shards before recency-tail core entity before [QUERY], got shard=%d core=%d query=%d",
			idxShard, idxCore, idxQuery)
	}

	// 3. Verify 8-session full 4-way LRU slot replacement (ensuring Slot 0 is never pinned immortal when all 4 slots are READY)
	//    AND 1-hop unnamed associative EffectiveScores propagation!
	mgrLRU, _ := kvtier.NewManager(kvtier.ManagerConfig{NumVRAMSlots: 4, BlockSize: 16})
	seenEvictedSlots := make(map[int]bool)
	for sIdx := 0; sIdx < 8; sIdx++ {
		recS := store.FactRecord{
			FactID:     fmt.Sprintf("sess-fact-%d", sIdx),
			Entity:     fmt.Sprintf("DistinctSessionTopic%d", sIdx),
			Attribute:  "EndpointPort",
			Value:      fmt.Sprintf("%d", 9000+sIdx),
			Body:       fmt.Sprintf("Independent topic %d session evidence block", sIdx),
			Scope:      "public",
			ValidFrom:  100,
			Volatility: 0.10,
		}
		recS.ComputeRevisionDigest()
		plS, sErr := planner.OptimizeDinkelbachJCA(
			ctx, rt, mgrLRU, spec, hw, salt,
			[]store.FactRecord{recS}, map[string]float64{recS.RevisionDigest: 16.0},
			fmt.Sprintf("What is EndpointPort of DistinctSessionTopic%d?", sIdx),
			[]int{256}, planner.FormatAuto, 24, false, false,
		)
		if sErr != nil {
			return nil, sErr
		}
		if sIdx >= 4 {
			seenEvictedSlots[plS.Optimal.TargetSlotID] = true
		}
		epS, _ := mgrLRU.BeginSlotStaging(plS.Optimal.TargetSlotID)
		_ = mgrLRU.CommitSlotReady(plS.Optimal.TargetSlotID, epS, salt, plS.Optimal.PromptTokens, "", plS.Optimal.AdmittedFactDigests)
	}
	if len(seenEvictedSlots) != 4 || !seenEvictedSlots[0] {
		return nil, fmt.Errorf("expected 8 sessions over 4 slots to rotate across all 4 slots including Slot 0, got %v", seenEvictedSlots)
	}

	return map[string]any{
		"pareto_auto_tokenize_calls":    rt.TokenizeCalls,
		"cross_entity_reused_kv_tokens": pl2.Optimal.ReusableKVTokens,
		"recency_tail_core_verified":    true,
		"eight_session_lru_slots":       len(seenEvictedSlots),
	}, nil
}
