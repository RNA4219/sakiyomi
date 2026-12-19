package bench

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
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

	// Verify whole-prompt vs split-zone BPE boundary shift detection on trailing delimiter + odd-length CJK span.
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

	// Verify Takahashi -> Sato temporal interval split + cross-scope mandatory exception withholding.
	ledger := &store.MemoryLedger{}
	ledger.Ingest(store.FactRecord{
		FactID:    "owner-ops",
		Entity:    "プロジェクトA",
		Attribute: "担当者",
		Value:     "高橋",
		Scope:     "public",
		ValidFrom: 100,
		KnownSeq:  1,
	})
	ledger.Ingest(store.FactRecord{
		FactID:    "owner-ops",
		Entity:    "プロジェクトA",
		Attribute: "担当者",
		Value:     "佐藤",
		Scope:     "public",
		ValidFrom: 200,
		KnownSeq:  2,
	})
	// Rule with restricted-scope mandatory exception: public-only caller must withhold base rule!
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
		FactID:      "deploy-freeze-exc",
		Entity:      "本番デプロイ",
		Attribute:   "年末凍結例外",
		Value:       "禁止",
		Polarity:    -1,
		Scope:       "admin_only",
		ValidFrom:   100,
		KnownSeq:    4,
		ExceptionOf: "deploy-rule",
	})

	// 1. Current query (validAt=250, knownSeq=4, public) -> must return Sato, never Takahashi.
	curClosure := ledger.ExpandClosureAndAssociative([]int{0, 1, 2}, nil, 250, 4, map[string]bool{"public": true}, 0)
	if len(curClosure.Selected) != 1 || curClosure.Selected[0].Value != "佐藤" {
		return nil, fmt.Errorf("expected current owner 佐藤, got %+v", curClosure.Selected)
	}
	// 2. Historical query (validAt=150, knownSeq=4, public) -> must return split historical slice Takahashi!
	histClosure := ledger.ExpandClosureAndAssociative([]int{0, 1, 2}, nil, 150, 4, map[string]bool{"public": true}, 0)
	if len(histClosure.Selected) != 1 || histClosure.Selected[0].Value != "高橋" {
		return nil, fmt.Errorf("expected historical owner 高橋 at validAt=150, got %+v", histClosure.Selected)
	}
	// 3. Cross-scope exception guard: public caller asking for deploy-rule (idx 3) must withhold deploy-rule!
	pubDeploy := ledger.ExpandClosureAndAssociative([]int{3}, nil, 250, 4, map[string]bool{"public": true}, 0)
	if len(pubDeploy.Selected) != 0 || len(pubDeploy.WithheldBaseIDs) != 1 {
		return nil, fmt.Errorf("expected deploy-rule withheld under public scope, got %+v", pubDeploy)
	}
	// Authorized admin+public caller gets BOTH deploy-rule AND deploy-freeze-exc ordered base -> exception.
	admDeploy := ledger.ExpandClosureAndAssociative([]int{3}, nil, 250, 4, map[string]bool{"public": true, "admin_only": true}, 0)
	groups := planner.BuildEquivalenceGroups(admDeploy.Selected, nil)
	if len(groups) != 1 || len(groups[0].Records) != 2 || groups[0].Records[0].FactID != "deploy-rule" || groups[0].Records[1].FactID != "deploy-freeze-exc" {
		return nil, fmt.Errorf("expected indivisible base->exception ordering, got %+v", groups)
	}

	return map[string]any{
		"split_token_sum":        splitConcatLen,
		"whole_prompt_tokens":    len(tokWhole),
		"current_owner":          curClosure.Selected[0].Value,
		"historical_owner_t150":  histClosure.Selected[0].Value,
		"cross_scope_withheld":   pubDeploy.WithheldBaseIDs,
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

	oldToks := make([]int32, 320)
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

	// 1. Salsa early cutoff when rendered tokens do not change.
	noop := delta.PlanSelectiveUpdate(mgr, delta.PlanInput{
		Salt:               salt,
		Arch:               kvtier.ArchMoEGQA,
		BlockSize:          16,
		OldRenderSignature: "sigA",
		NewRenderSignature: "sigA",
		OldPromptTokens:    oldToks,
		NewPromptTokens:    oldToks,
	})
	if noop.Strategy != delta.StrategyEarlyCutoffNoOp || noop.RecomputeTokens != 0 {
		return nil, fmt.Errorf("expected Salsa early-cutoff no-op, got %+v", noop)
	}

	// 2. Mutate 1 token in block 0 (`idx=5`) with >250 downstream tokens -> must invalidate ALL 20 blocks and truncate slot 0!
	mutToks := append([]int32(nil), oldToks...)
	mutToks[5] = 999999
	plan := delta.PlanSelectiveUpdate(mgr, delta.PlanInput{
		Salt:                        salt,
		Arch:                        kvtier.ArchMoEGQA,
		BlockSize:                   16,
		OldPromptTokens:             oldToks,
		NewPromptTokens:             mutToks,
		RuntimeSupportsSubspanPatch: true, // even on subspan runtime, downstream=314 >= 250 must fail closed!
	})
	if plan.Strategy != delta.StrategyCausalSuffixTruncate || plan.InvalidatedBlocksCount != len(hashes) || plan.PreservedPrefixTokens != 0 {
		return nil, fmt.Errorf("expected full 20-block causal invalidation on block-0 edit with 314 downstream tokens, got %+v", plan)
	}
	matchAfter := mgr.MatchBestPrefix(salt, oldToks)
	if matchAfter.L0ReusableTokens != 0 || matchAfter.L1ReusableTokens != 0 {
		return nil, fmt.Errorf("stale downstream KV survived block-0 invalidation: %+v", matchAfter)
	}

	return map[string]any{
		"salsa_noop_recompute":    noop.RecomputeTokens,
		"invalidated_blocks":      plan.InvalidatedBlocksCount,
		"post_invalidate_l0_lcp":  matchAfter.L0ReusableTokens,
		"post_invalidate_l1_lcp":  matchAfter.L1ReusableTokens,
	}, nil
}

func suiteSlotEpochTOCTOU() (map[string]any, error) {
	mgr, err := kvtier.NewManager(kvtier.ManagerConfig{NumVRAMSlots: 2, BlockSize: 16})
	if err != nil {
		return nil, err
	}
	salt := kvtier.ExecutionSalt{ModelID: "m1", KVQuantization: "q8_0", Scope: "public"}

	ep1, err := mgr.BeginSlotStaging(0)
	if err != nil {
		return nil, err
	}
	// Newer request preempts and begins epoch 2 on slot 0.
	ep2, err := mgr.BeginSlotStaging(0)
	if err != nil {
		return nil, err
	}
	// Late callback from epoch 1 arrives -> MUST be rejected!
	if err := mgr.CommitSlotReady(0, ep1, salt, []int32{1, 2, 3, 4}, "old.bin"); err == nil {
		return nil, fmt.Errorf("expected late old-epoch commit (%d < %d) to be rejected", ep1, ep2)
	}
	// Quarantine slot 0 after partial I/O failure -> neither ep2 commit nor new staging may succeed before erase!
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
		"rejected_old_epoch": ep1,
		"recovered_epoch":    epClean,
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

	// 1. 0% hit probability on RTX 3090 -> must be rejected by dual time/Joule threshold!
	spec3090 := prefetch.NewSpeculator(mgr, rt, spec, kvtier.RTX3090Profile(), 128*1024*1024)
	outZero := spec3090.SpeculateDuringRetrieval(ctx, "stepA", salt, longPrefix, 0.01, time.Second, "")
	if outZero.Executed {
		return nil, fmt.Errorf("expected p=0.01 speculation to be rejected, got %+v", outZero)
	}

	// 2. UMA active decode contention on DGX Spark -> must suppress even at p=0.99!
	rt.ActiveDecodeSlots = 1
	specUMA := prefetch.NewSpeculator(mgr, rt, kvtier.DefaultDeepSeekMLASpec(), kvtier.DGXSparkUMAProfile(), 64*1024*1024)
	outUMA := specUMA.SpeculateDuringRetrieval(ctx, "stepUMA", salt, longPrefix, 0.99, time.Second, "")
	if outUMA.Executed {
		return nil, fmt.Errorf("expected UMA active decode conflict to suppress speculation, got %+v", outUMA)
	}

	// 3. Idle RTX 3090 at p=0.92 with failed restore -> must quarantine target slot cleanly!
	rt.ActiveDecodeSlots = 0
	rt.FailNextRestore = true
	outFail := spec3090.SpeculateDuringRetrieval(ctx, "stepFail", salt, longPrefix, 0.92, time.Second, "missing_or_corrupt.bin")
	if outFail.Executed || !outFail.QuarantinedOnError {
		return nil, fmt.Errorf("expected failed restore to quarantine staging slot, got %+v", outFail)
	}

	// 4. Healthy pre-warm on remaining idle slot 1 at p=0.92 -> must execute and populate L0!
	rt.SlotSaveSupported = false
	outOK := spec3090.SpeculateDuringRetrieval(ctx, "stepOK", salt, longPrefix, 0.92, time.Second, "")
	if !outOK.Executed {
		return nil, fmt.Errorf("expected p=0.92 idle pre-warm to succeed on free slot, got %+v", outOK)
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
	saltA := kvtier.ExecutionSalt{ModelID: "qwen", KVQuantization: "q8_0", Scope: "tenant_a"}
	saltB := kvtier.ExecutionSalt{ModelID: "qwen", KVQuantization: "q8_0", Scope: "tenant_b"}
	toks := []int32{11, 22, 33, 44, 55, 66, 77, 88, 99, 10, 12, 13, 14, 15, 16, 17}
	hashes := kvtier.ComputeChainedBlockHashes(saltA, toks, 16)
	payload := []byte("verified-int8-kv-tensor-block-0001")

	if _, err := mgr.PutL2NVMeBlock(saltA, hashes[0], "", toks, payload, 5.0); err != nil {
		return nil, err
	}
	// Cross-tenant saltB read MUST be rejected!
	if _, _, err := mgr.LoadVerifiedL2Block(saltB, hashes[0]); err == nil {
		return nil, fmt.Errorf("expected cross-scope salt mismatch to reject L2 load")
	}
	// Valid load under saltA succeeds.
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
	return map[string]any{
		"cross_tenant_blocked": true,
		"bitflip_detected":     true,
	}, nil
}

func suiteS3FIFOTreeKnapsack() (map[string]any, error) {
	// Falsifier: Parent P (0 direct J) + dependent leaves A, B (8 J each) + independent X (10 J), unit cost, capacity 3.
	// Optimal ancestor-closed placement is {X, P, A} or {X, P, B} saving 18 J (neither {P,A,B}=16 J nor broken {X,A,B}=10 J).
	res := kvtier.SolveAncestorClosedTreeKnapsack([]kvtier.TreeNode{
		{ID: "P", ParentID: "", Tier: kvtier.TierL0VRAM, CostUnits: 1, DirectSavingJoules: 0.0, Queue: kvtier.QueueMain},
		{ID: "A", ParentID: "P", Tier: kvtier.TierL0VRAM, CostUnits: 1, DirectSavingJoules: 8.0, Queue: kvtier.QueueMain},
		{ID: "B", ParentID: "P", Tier: kvtier.TierL0VRAM, CostUnits: 1, DirectSavingJoules: 8.0, Queue: kvtier.QueueMain},
		{ID: "X", ParentID: "", Tier: kvtier.TierL0VRAM, CostUnits: 1, DirectSavingJoules: 10.0, Queue: kvtier.QueueMain},
	}, 3, nil)
	if math.Abs(res.TotalSavedJoules-18.0) > 1e-6 {
		return nil, fmt.Errorf("expected exact 18.0 J optimal tree placement, got %+v", res)
	}

	// Duplicate L1 copy of an L0-pinned block yields 0 immediate marginal hit gain.
	dupRes := kvtier.SolveAncestorClosedTreeKnapsack([]kvtier.TreeNode{
		{ID: "DUP", ParentID: "", Tier: kvtier.TierL1DRAM, CostUnits: 1, DirectSavingJoules: 15.0, Queue: kvtier.QueueMain},
		{ID: "UNIQ", ParentID: "", Tier: kvtier.TierL1DRAM, CostUnits: 1, DirectSavingJoules: 6.0, Queue: kvtier.QueueMain},
	}, 1, map[string]bool{"DUP": true})
	if len(dupRes.RetainedIDs) != 1 || dupRes.RetainedIDs[0] != "UNIQ" || math.Abs(dupRes.TotalSavedJoules-6.0) > 1e-6 {
		return nil, fmt.Errorf("expected L0-duplicated L1 block to yield 0 immediate gain, got %+v", dupRes)
	}

	return map[string]any{
		"optimal_tree_joules": res.TotalSavedJoules,
		"retained_ids":        res.RetainedIDs,
		"dup_l1_evicted":      dupRes.EvictedIDs,
	}, nil
}

func suiteZeroCopyMmapParity() (map[string]any, error) {
	tmp, err := os.MkdirTemp("", "sakiyomi-idx-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmp)

	ledger := &store.MemoryLedger{}
	for i := 0; i < 360; i++ {
		ledger.Ingest(store.FactRecord{
			FactID:    fmt.Sprintf("fact-%03d", i),
			Entity:    fmt.Sprintf("ServiceNode%d", i%19),
			Attribute: fmt.Sprintf("kvCacheLatency_tier%d", i%5),
			Value:     fmt.Sprintf("%d", 10+(i*7)%90),
			Unit:      "ms",
			Body:      fmt.Sprintf("階層KVキャッシュ先読み検証レコード %d getAvailSlot q8_0", i),
			Scope:     "public",
			ValidFrom: 100,
		})
	}
	idxPath := filepath.Join(tmp, "test.skidx")
	if err := store.BuildIndexFile(idxPath, ledger); err != nil {
		return nil, err
	}
	mIdx, err := store.OpenMmapIndex(idxPath)
	if err != nil {
		return nil, err
	}

	queries := []string{
		"ServiceNode3 kvCacheLatency_tier3",
		"getAvailSlot q8_0 先読み検証",
		"fact-245 階層KVキャッシュ",
		"ServiceNode11 ms",
	}
	// Compare accelerated BMW top-10 against full top-360 exhaustive scan (0 top-k discrepancy invariant).
	discrepancies := 0
	for _, q := range queries {
		top10 := mIdx.SearchBM25F(q, ledger, 10, 150, 0, map[string]bool{"public": true}, nil)
		all := mIdx.SearchBM25F(q, ledger, 360, 150, 0, map[string]bool{"public": true}, nil)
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
	if err := mIdx.Close(); err != nil {
		return nil, err
	}
	if discrepancies != 0 {
		return nil, fmt.Errorf("detected %d top-k discrepancies between BMW pruning and full evaluation", discrepancies)
	}
	// Verify Windows/POSIX handle release allows immediate file deletion!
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
	salt := kvtier.ExecutionSalt{ModelID: spec.ModelID, KVQuantization: "q8_0", Scope: "public"}

	var facts []store.FactRecord
	scores := make(map[string]float64)
	for i := 0; i < 14; i++ {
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
		scores[f.RevisionDigest] = 10.0 / float64(i+1)
	}

	planOut, err := planner.OptimizeDinkelbachJCA(
		ctx, rt, mgr, spec, hw, salt, facts, scores,
		"What are the verified production throughput limits across subsystems?",
		planner.Standard11Budgets, planner.FormatAuto, 64, false, false,
	)
	if err != nil {
		return nil, err
	}
	if len(planOut.EvaluatedBudgets) != 11 {
		return nil, fmt.Errorf("expected 11 evaluated context budgets, got %d", len(planOut.EvaluatedBudgets))
	}
	for _, c := range planOut.EvaluatedBudgets {
		if c.TotalPromptTokens != c.ReusableKVTokens+c.NewPrefillTokens {
			return nil, fmt.Errorf("token conservation violated at budget %d: total=%d != reuse=%d + new=%d",
				c.BudgetTokens, c.TotalPromptTokens, c.ReusableKVTokens, c.NewPrefillTokens)
		}
	}

	// Verify decode bandwidth tax guard: a bloated 16,384-token cached prompt vs compact 256-token fresh prompt
	// over long 512-step decode must account for extra decode KV read tax!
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
		return nil, fmt.Errorf("expected bloated 32k cached prompt with 1024 decode steps to lose to compact 128-tok fresh prefill due to decode bandwidth tax, got %+v", beBloated)
	}

	var seenFormats []string
	fmtSet := map[string]bool{}
	for _, c := range planOut.EvaluatedBudgets {
		if !fmtSet[string(c.Format)] {
			fmtSet[string(c.Format)] = true
			seenFormats = append(seenFormats, string(c.Format))
		}
	}
	sort.Strings(seenFormats)

	return map[string]any{
		"evaluated_budgets":     len(planOut.EvaluatedBudgets),
		"optimal_budget_tokens": planOut.Optimal.BudgetTokens,
		"optimal_format":        planOut.Optimal.Format,
		"lambda_star_jca":       planOut.LambdaStarJCA,
		"formats_selected":      seenFormats,
		"bloat_declined_action": beBloated.ChosenAction,
	}, nil
}
