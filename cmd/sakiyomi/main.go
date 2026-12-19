package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/RNA4219/sakiyomi/bench"
	"github.com/RNA4219/sakiyomi/connector"
	"github.com/RNA4219/sakiyomi/delta"
	"github.com/RNA4219/sakiyomi/kvtier"
	"github.com/RNA4219/sakiyomi/planner"
	"github.com/RNA4219/sakiyomi/prefetch"
	"github.com/RNA4219/sakiyomi/store"
)

const engineVersion = "0.1.0"

const (
	exitOK               = 0
	exitUsageOrInvalid   = 2
	exitWithheldBudget   = 3
	exitIntegrityFailure = 4
	exitRuntimeError     = 5
)

type persistedTierState struct {
	Slots []persistedSlot `json:"slots"`
}

type persistedSlot struct {
	SlotID   int     `json:"slot_id"`
	Epoch    uint64  `json:"epoch"`
	SaltHash string  `json:"salt_hash"`
	Scope    string  `json:"scope"`
	ModelID  string  `json:"model_id"`
	Tokens   []int32 `json:"tokens"`
}

func main() {
	os.Exit(runCLI(os.Args[1:]))
}

func runCLI(args []string) int {
	if len(args) == 0 {
		printUsage()
		return exitUsageOrInvalid
	}
	sub := args[0]
	rest := args[1:]

	switch sub {
	case "version", "--version", "-v":
		return cmdVersion(rest)
	case "ingest":
		return cmdIngest(rest)
	case "search":
		return cmdSearch(rest)
	case "plan":
		return cmdPlan(rest)
	case "prefetch":
		return cmdPrefetch(rest)
	case "query":
		return cmdQuery(rest)
	case "invalidate":
		return cmdInvalidate(rest)
	case "tiers":
		return cmdTiers(rest)
	case "rpc":
		return cmdRPC(rest)
	case "bench":
		return cmdBench(rest)
	case "help", "--help", "-h":
		printUsage()
		return exitOK
	default:
		emitErr(true, exitUsageOrInvalid, fmt.Sprintf("unknown subcommand %q", sub))
		return exitUsageOrInvalid
	}
}

func printUsage() {
	fmt.Fprintln(os.Stderr, "sakiyomi - Tiered KV-Cache Residency, Speculative KV Prefetch & Zero-Copy Cache-Aware RAG Engine")
	fmt.Fprintln(os.Stderr, "Usage: sakiyomi <version|ingest|search|plan|prefetch|query|invalidate|tiers|rpc|bench> [flags]")
}

func cmdVersion(args []string) int {
	fs := flag.NewFlagSet("version", flag.ContinueOnError)
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(args); err != nil {
		return exitUsageOrInvalid
	}
	out := map[string]any{
		"engine":     "sakiyomi",
		"version":    engineVersion,
		"go_cgo":     false,
		"tiers":      []string{"L0_VRAM", "L1_DRAM", "L2_NVME"},
		"11_budgets": planner.Standard11Budgets,
	}
	if *asJSON {
		writeJSON(out)
	} else {
		fmt.Printf("sakiyomi v%s\n", engineVersion)
	}
	return exitOK
}

func cmdIngest(args []string) int {
	fs := flag.NewFlagSet("ingest", flag.ContinueOnError)
	workdir := fs.String("workdir", ".", "workspace directory for ledger and mmap index")
	input := fs.String("input", "", "path to JSONL/JSON file or inline JSON object")
	asJSON := fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || *input == "" || fs.NArg() > 0 {
		emitErr(*asJSON, exitUsageOrInvalid, "ingest requires --workdir and --input without trailing positional arguments")
		return exitUsageOrInvalid
	}
	if err := os.MkdirAll(*workdir, 0o755); err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}
	dirLock, lErr := store.AcquireDirLock(*workdir, 15*time.Second)
	if lErr != nil {
		emitErr(*asJSON, exitIntegrityFailure, lErr.Error())
		return exitIntegrityFailure
	}
	defer dirLock.Release()
	ledgerPath := filepath.Join(*workdir, "ledger.jsonl")
	idxPath := filepath.Join(*workdir, "index.skidx")
	ledger, err := store.LoadLedger(ledgerPath)
	if err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}

	records, err := parseInputFacts(*input)
	if err != nil {
		emitErr(*asJSON, exitUsageOrInvalid, err.Error())
		return exitUsageOrInvalid
	}
	mutatedCount := 0
	var digests []string
	for _, r := range records {
		added, mutated, _ := ledger.Ingest(r)
		if mutated {
			mutatedCount++
		}
		digests = append(digests, added.RevisionDigest)
	}
	if err := ledger.SaveLedger(ledgerPath); err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}
	if err := store.BuildIndexFile(idxPath, ledger); err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}
	writeOut(*asJSON, map[string]any{
		"status":               "ok",
		"ingested_count":       len(records),
		"render_mutated_count": mutatedCount,
		"total_ledger_records": len(ledger.Records),
		"revision_digests":     digests,
		"index_path":           idxPath,
	})
	return exitOK
}

func cmdSearch(args []string) int {
	fs := flag.NewFlagSet("search", flag.ContinueOnError)
	workdir := fs.String("workdir", ".", "workspace directory")
	query := fs.String("query", "", "search query")
	topK := fs.Int("top-k", 8, "top-k candidates")
	validAt := fs.Int64("valid-at", 0, "point-in-time valid_at timestamp (0 = latest)")
	knownSeq := fs.Uint64("known-seq", 0, "point-in-time known_seq transaction cutoff (0 = latest)")
	scope := fs.String("scope", "public", "comma-separated allowed scopes")
	hops := fs.Int("assoc-hops", 1, "associative entity expansion hops")
	asJSON := fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || strings.TrimSpace(*query) == "" || fs.NArg() > 0 {
		emitErr(*asJSON, exitUsageOrInvalid, "search requires --query without trailing positional arguments")
		return exitUsageOrInvalid
	}

	t0 := time.Now()
	ledger, mIdx, err := openStore(*workdir)
	if err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}
	defer mIdx.Close()

	effValidAt := *validAt
	if effValidAt == 0 && store.HasHistoricalTimelineIntent(*query) {
		effValidAt = -1
	}
	scopes := parseScopes(*scope)
	hits := mIdx.SearchBM25F(*query, ledger, *topK, effValidAt, *knownSeq, scopes, nil)
	seedIdx := make([]int, 0, len(hits))
	scoreMap := make(map[int]float64, len(hits))
	for _, h := range hits {
		seedIdx = append(seedIdx, h.DocIndex)
		scoreMap[h.DocIndex] = h.CombinedScore
	}
	closure := ledger.ExpandClosureAndAssociative(seedIdx, scoreMap, effValidAt, *knownSeq, scopes, *hops)
	elMs := float64(time.Since(t0).Microseconds()) / 1000.0

	writeOut(*asJSON, map[string]any{
		"status":            "ok",
		"query":             *query,
		"elapsed_ms":        elMs,
		"hits":              hits,
		"closed_facts":      closure.Selected,
		"withheld_base_ids": closure.WithheldBaseIDs,
		"associative_added": closure.AssociativeAdded,
	})
	if len(closure.Selected) == 0 && len(closure.WithheldBaseIDs) > 0 {
		return exitWithheldBudget
	}
	return exitOK
}

func cmdPlan(args []string) int {
	fs := flag.NewFlagSet("plan", flag.ContinueOnError)
	workdir := fs.String("workdir", ".", "workspace directory")
	query := fs.String("query", "", "user query")
	budgetStr := fs.String("budget", "auto", "budget tokens: auto, full, or integer (0..8192)")
	formatStr := fs.String("format", "auto", "render format: auto, fact_dsl, tsv, prose")
	llamaURL := fs.String("llama-url", "", "optional live llama-server URL")
	allowRemote := fs.Bool("allow-remote-llama", false, "explicitly authorize non-loopback --llama-url")
	device := fs.String("device", "rtx3090", "hardware profile: rtx3090 or dgx-spark")
	validAt := fs.Int64("valid-at", 0, "valid_at timestamp")
	knownSeq := fs.Uint64("known-seq", 0, "known_seq cutoff")
	scope := fs.String("scope", "public", "comma-separated allowed scopes")
	topK := fs.Int("top-k", 12, "stage-1 top-k")
	asJSON := fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || strings.TrimSpace(*query) == "" || fs.NArg() > 0 {
		emitErr(*asJSON, exitUsageOrInvalid, "plan requires --query without trailing positional arguments")
		return exitUsageOrInvalid
	}
	if strings.TrimSpace(*llamaURL) != "" {
		if uErr := connector.ValidateEndpointURL(*llamaURL, *allowRemote); uErr != nil {
			emitErr(*asJSON, exitUsageOrInvalid, uErr.Error())
			return exitUsageOrInvalid
		}
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	rt, spec, hw, caps, err := resolveRuntimeAndProfile(ctx, *llamaURL, *device)
	if err != nil {
		emitErr(*asJSON, exitRuntimeError, err.Error())
		return exitRuntimeError
	}
	mgr, salt, err := loadTierManager(*workdir, caps, spec, *scope)
	if err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}
	ledger, mIdx, err := openStore(*workdir)
	if err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}
	defer mIdx.Close()

	effValidAt := *validAt
	if effValidAt == 0 && store.HasHistoricalTimelineIntent(*query) {
		effValidAt = -1
	}
	scopes := parseScopes(*scope)
	hits := mIdx.SearchBM25F(*query, ledger, *topK, effValidAt, *knownSeq, scopes, nil)
	seedIdx := make([]int, 0, len(hits))
	scoreByIdx := make(map[int]float64, len(hits))
	scoreByDigest := make(map[string]float64, len(hits))
	for _, h := range hits {
		seedIdx = append(seedIdx, h.DocIndex)
		scoreByIdx[h.DocIndex] = h.CombinedScore
		scoreByDigest[h.RevisionDigest] = h.CombinedScore
	}
	closure := ledger.ExpandClosureAndAssociative(seedIdx, scoreByIdx, effValidAt, *knownSeq, scopes, 1)

	budgets, err := parseBudgetList(*budgetStr)
	if err != nil {
		emitErr(*asJSON, exitUsageOrInvalid, err.Error())
		return exitUsageOrInvalid
	}
	dink, err := planner.OptimizeDinkelbachJCA(
		ctx, rt, mgr, spec, hw, salt,
		closure.Selected, scoreByDigest, *query, budgets,
		planner.RenderFormat(*formatStr), 48,
		hw.UnifiedMemory && caps.ActiveDecodeSlots > 0,
		caps.SlotSaveSupported,
	)
	if err != nil {
		emitErr(*asJSON, exitRuntimeError, err.Error())
		return exitRuntimeError
	}

	writeOut(*asJSON, map[string]any{
		"status":            "ok",
		"runtime":           caps,
		"hardware_profile":  hw.Name,
		"withheld_base_ids": closure.WithheldBaseIDs,
		"plan":              dink,
	})
	if len(closure.Selected) > 0 && dink.Optimal.AdmittedFactCount == 0 {
		return exitWithheldBudget
	}
	return exitOK
}

func cmdPrefetch(args []string) int {
	fs := flag.NewFlagSet("prefetch", flag.ContinueOnError)
	workdir := fs.String("workdir", ".", "workspace directory")
	stepID := fs.String("step", "search-stage1", "workflow step identifier")
	prefix := fs.String("prefix", "", "canonical prefix text to pre-warm or restore")
	prob := fs.Float64("prob", 0.85, "estimated hit probability [0..1]")
	llamaURL := fs.String("llama-url", "", "optional live llama-server URL")
	allowRemote := fs.Bool("allow-remote-llama", false, "explicitly authorize non-loopback --llama-url")
	device := fs.String("device", "rtx3090", "hardware profile: rtx3090 or dgx-spark")
	scope := fs.String("scope", "public", "security scope")
	snapshot := fs.String("snapshot", "", "optional --slot-save-path snapshot filename")
	asJSON := fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || *prefix == "" || fs.NArg() > 0 {
		emitErr(*asJSON, exitUsageOrInvalid, "prefetch requires --prefix without trailing positional arguments")
		return exitUsageOrInvalid
	}
	if strings.TrimSpace(*llamaURL) != "" {
		if uErr := connector.ValidateEndpointURL(*llamaURL, *allowRemote); uErr != nil {
			emitErr(*asJSON, exitUsageOrInvalid, uErr.Error())
			return exitUsageOrInvalid
		}
	}
	if sErr := connector.ValidateSnapshotFilename(*snapshot); sErr != nil {
		emitErr(*asJSON, exitUsageOrInvalid, sErr.Error())
		return exitUsageOrInvalid
	}
	if *prob < 0 || *prob > 1 {
		emitErr(*asJSON, exitUsageOrInvalid, "--prob must be within [0, 1]")
		return exitUsageOrInvalid
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	rt, spec, hw, caps, err := resolveRuntimeAndProfile(ctx, *llamaURL, *device)
	if err != nil {
		emitErr(*asJSON, exitRuntimeError, err.Error())
		return exitRuntimeError
	}
	mgr, salt, err := loadTierManager(*workdir, caps, spec, *scope)
	if err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}
	sp := prefetch.NewSpeculator(mgr, rt, spec, hw, 256*1024*1024)
	out := sp.SpeculateDuringRetrieval(ctx, *stepID, salt, *prefix, *prob, 30*time.Second, *snapshot)
	if out.Executed {
		toks, _ := rt.Tokenize(ctx, *prefix, true)
		_ = saveSlotTierState(*workdir, out.SlotID, out.Epoch, salt, *scope, spec.ModelID, toks)
	}
	writeOut(*asJSON, out)
	if out.QuarantinedOnError {
		return exitIntegrityFailure
	}
	return exitOK
}

func cmdQuery(args []string) int {
	fs := flag.NewFlagSet("query", flag.ContinueOnError)
	workdir := fs.String("workdir", ".", "workspace directory")
	query := fs.String("query", "", "user question")
	budgetStr := fs.String("budget", "auto", "evidence token budget: auto, full, or integer")
	formatStr := fs.String("format", "auto", "render format: auto, fact_dsl, tsv, prose")
	llamaURL := fs.String("llama-url", "", "live llama-server URL (omit for offline mock runtime)")
	allowRemote := fs.Bool("allow-remote-llama", false, "explicitly authorize non-loopback --llama-url")
	device := fs.String("device", "rtx3090", "hardware profile: rtx3090 or dgx-spark")
	maxToks := fs.Int("max-tokens", 160, "max generated tokens")
	validAt := fs.Int64("valid-at", 0, "point-in-time valid_at")
	knownSeq := fs.Uint64("known-seq", 0, "point-in-time known_seq")
	scope := fs.String("scope", "public", "comma-separated allowed scopes")
	topK := fs.Int("top-k", 12, "stage-1 top-k")
	asJSON := fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || strings.TrimSpace(*query) == "" || fs.NArg() > 0 {
		emitErr(*asJSON, exitUsageOrInvalid, "query requires --query without trailing positional arguments")
		return exitUsageOrInvalid
	}
	if strings.TrimSpace(*llamaURL) != "" {
		if uErr := connector.ValidateEndpointURL(*llamaURL, *allowRemote); uErr != nil {
			emitErr(*asJSON, exitUsageOrInvalid, uErr.Error())
			return exitUsageOrInvalid
		}
	}

	ctx, cancel := context.WithTimeout(context.Background(), 240*time.Second)
	defer cancel()
	resMap, code := executeQuerySession(ctx, *workdir, *query, *budgetStr, *formatStr, *llamaURL, *device, *maxToks, *validAt, *knownSeq, *scope, *topK, nil, nil, nil, nil, nil, nil)
	writeOut(*asJSON, resMap)
	return code
}

func executeQuerySession(
	ctx context.Context,
	workdir, query, budgetStr, formatStr, llamaURL, device string,
	maxToks int,
	validAt int64,
	knownSeq uint64,
	scope string,
	topK int,
	warmRT connector.Runtime,
	warmSpec *kvtier.ModelKVSpec,
	warmHW *kvtier.HardwareProfile,
	warmMgr *kvtier.Manager,
	warmLedger *store.MemoryLedger,
	warmIdx *store.MmapIndex,
) (map[string]any, int) {
	t0 := time.Now()
	var (
		rt   connector.Runtime
		spec kvtier.ModelKVSpec
		hw   kvtier.HardwareProfile
		caps connector.RuntimeCapabilities
		err  error
	)
	if warmRT != nil && warmSpec != nil && warmHW != nil {
		rt = warmRT
		spec = *warmSpec
		hw = *warmHW
		caps, err = rt.ProbeCapabilities(ctx)
		if err != nil {
			return map[string]any{"status": "error", "error": err.Error()}, exitRuntimeError
		}
	} else {
		rt, spec, hw, caps, err = resolveRuntimeAndProfile(ctx, llamaURL, device)
		if err != nil {
			return map[string]any{"status": "error", "error": err.Error()}, exitRuntimeError
		}
	}

	var mgr *kvtier.Manager
	var salt kvtier.ExecutionSalt
	if warmMgr != nil {
		mgr = warmMgr
		salt = buildCanonicalSalt(spec.ModelID, scope)
	} else {
		mgr, salt, err = loadTierManager(workdir, caps, spec, scope)
		if err != nil {
			return map[string]any{"status": "error", "error": err.Error()}, exitIntegrityFailure
		}
	}

	var ledger *store.MemoryLedger
	var mIdx *store.MmapIndex
	closeIdx := false
	if warmLedger != nil && warmIdx != nil {
		ledger = warmLedger
		mIdx = warmIdx
	} else {
		ledger, mIdx, err = openStore(workdir)
		if err != nil {
			return map[string]any{"status": "error", "error": err.Error()}, exitIntegrityFailure
		}
		closeIdx = true
	}
	if closeIdx {
		defer mIdx.Close()
	}

	tSearch0 := time.Now()
	effValidAt := validAt
	if effValidAt == 0 && store.HasHistoricalTimelineIntent(query) {
		effValidAt = -1
	}
	scopes := parseScopes(scope)
	hits := mIdx.SearchBM25F(query, ledger, topK, effValidAt, knownSeq, scopes, nil)
	seedIdx := make([]int, 0, len(hits))
	scoreByIdx := make(map[int]float64, len(hits))
	scoreByDigest := make(map[string]float64, len(hits))
	for _, h := range hits {
		seedIdx = append(seedIdx, h.DocIndex)
		scoreByIdx[h.DocIndex] = h.CombinedScore
		scoreByDigest[h.RevisionDigest] = h.CombinedScore
	}
	closure := ledger.ExpandClosureAndAssociative(seedIdx, scoreByIdx, effValidAt, knownSeq, scopes, 1)
	searchMs := float64(time.Since(tSearch0).Microseconds()) / 1000.0

	budgets, err := parseBudgetList(budgetStr)
	if err != nil {
		return map[string]any{"status": "error", "error": err.Error()}, exitUsageOrInvalid
	}
	dink, err := planner.OptimizeDinkelbachJCA(
		ctx, rt, mgr, spec, hw, salt,
		closure.Selected, scoreByDigest, query, budgets,
		planner.RenderFormat(formatStr), maxToks,
		hw.UnifiedMemory && caps.ActiveDecodeSlots > 0,
		caps.SlotSaveSupported,
	)
	if err != nil {
		return map[string]any{"status": "error", "error": err.Error()}, exitRuntimeError
	}
	chosen := dink.Optimal

	// Fail-closed abstention if facts were required/withheld and 0 complete groups fit in budget!
	if (len(closure.Selected) > 0 || len(closure.WithheldBaseIDs) > 0) && chosen.AdmittedFactCount == 0 {
		return map[string]any{
			"status":               "withheld",
			"reason":               "insufficient evidence budget for indivisible exception-closed fact group or cross-scope exception lock",
			"budget_tokens":        chosen.BudgetTokens,
			"withheld_base_ids":    closure.WithheldBaseIDs,
			"withheld_by_budget":   chosen.WithheldFactIDs,
			"search_ms":            searchMs,
			"total_prompt_tokens":  0,
			"reused_kv_tokens":     0,
			"new_prefill_tokens":   0,
		}, exitWithheldBudget
	}

	comp, err := rt.CompleteWithSlot(ctx, connector.CompletionRequest{
		Prompt:      chosen.Prompt,
		SlotID:      chosen.TargetSlotID,
		MaxTokens:   maxToks,
		Temperature: 0.0,
		CachePrompt: true,
	})
	if err != nil {
		return map[string]any{"status": "error", "error": err.Error()}, exitRuntimeError
	}

	// Update L0 slot lease & L1/L2 block hierarchy with observed post-execution prefix tokens.
	ep, sErr := mgr.BeginSlotStaging(comp.SlotID)
	if sErr == nil {
		_ = mgr.CommitSlotReady(comp.SlotID, ep, salt, chosen.PromptTokens, "")
		_ = saveSlotTierState(workdir, comp.SlotID, ep, salt, scope, spec.ModelID, chosen.PromptTokens)
	}
	blocks := kvtier.ComputeChainedBlockHashes(salt, chosen.PromptTokens, 16)
	resMatch := mgr.MatchBestPrefix(salt, chosen.PromptTokens)
	mgr.RecordCommittedHits(resMatch.MatchedBlocksL1, resMatch.MatchedBlocksL2)
	prevH := ""
	for i, bh := range blocks {
		start := i * 16
		end := start + 16
		if start >= len(chosen.PromptTokens) {
			break
		}
		if end > len(chosen.PromptTokens) {
			end = len(chosen.PromptTokens)
		}
		slice := chosen.PromptTokens[start:end]
		_, _ = mgr.PutL1Block(salt, bh, prevH, slice, []byte(bh), 0.5)
		prevH = bh
	}

	e2eMs := float64(time.Since(t0).Microseconds()) / 1000.0
	return map[string]any{
		"status":              "ok",
		"answer":              comp.Content,
		"slot_id":             comp.SlotID,
		"format":              chosen.Format,
		"budget_tokens":       chosen.BudgetTokens,
		"admitted_fact_count": chosen.AdmittedFactCount,
		"evidence_tokens":     chosen.EvidenceTokens,
		"total_prompt_tokens": comp.TotalPromptToks,
		"reused_kv_tokens":    comp.ReusedKVTooks,
		"new_prefill_tokens":  comp.NewPrefillToks,
		"decoded_tokens":      comp.DecodedToks,
		"search_ms":           searchMs,
		"ttft_ms":             comp.TTFTMs,
		"decode_ms":           comp.DecodeMs,
		"tpot_ms":             comp.TPOTMs,
		"e2e_wall_ms":         e2eMs,
		"breakeven_action":    chosen.BreakEven.ChosenAction,
		"lambda_star_jca":     dink.LambdaStarJCA,
	}, exitOK
}

func cmdInvalidate(args []string) int {
	fs := flag.NewFlagSet("invalidate", flag.ContinueOnError)
	workdir := fs.String("workdir", ".", "workspace directory")
	oldText := fs.String("old-text", "", "previous rendered prompt or fact block")
	newText := fs.String("new-text", "", "updated rendered prompt or fact block")
	archStr := fs.String("arch", "moe_gqa", "model architecture: gqa, moe_gqa, mla, hybrid_ssm")
	llamaURL := fs.String("llama-url", "", "optional live llama-server URL for exact tokenization")
	allowRemote := fs.Bool("allow-remote-llama", false, "explicitly authorize non-loopback --llama-url")
	scope := fs.String("scope", "public", "security scope")
	subspan := fs.Bool("subspan-runtime", false, "whether runtime supports subspan KV patching")
	asJSON := fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || (*oldText == "" && *newText == "") || fs.NArg() > 0 {
		emitErr(*asJSON, exitUsageOrInvalid, "invalidate requires --old-text and --new-text without trailing positional arguments")
		return exitUsageOrInvalid
	}
	if strings.TrimSpace(*llamaURL) != "" {
		if uErr := connector.ValidateEndpointURL(*llamaURL, *allowRemote); uErr != nil {
			emitErr(*asJSON, exitUsageOrInvalid, uErr.Error())
			return exitUsageOrInvalid
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	rt, spec, _, caps, err := resolveRuntimeAndProfile(ctx, *llamaURL, "rtx3090")
	if err != nil {
		emitErr(*asJSON, exitRuntimeError, err.Error())
		return exitRuntimeError
	}
	mgr, salt, err := loadTierManager(*workdir, caps, spec, *scope)
	if err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}
	oldToks, err := rt.Tokenize(ctx, *oldText, true)
	if err != nil {
		emitErr(*asJSON, exitRuntimeError, err.Error())
		return exitRuntimeError
	}
	newToks, err := rt.Tokenize(ctx, *newText, true)
	if err != nil {
		emitErr(*asJSON, exitRuntimeError, err.Error())
		return exitRuntimeError
	}
	plan := delta.PlanSelectiveUpdate(mgr, delta.PlanInput{
		Salt:                        salt,
		Arch:                        kvtier.Architecture(*archStr),
		BlockSize:                   16,
		OldPromptTokens:             oldToks,
		NewPromptTokens:             newToks,
		RuntimeSupportsSubspanPatch: *subspan,
	})
	writeOut(*asJSON, plan)
	return exitOK
}

func cmdTiers(args []string) int {
	fs := flag.NewFlagSet("tiers", flag.ContinueOnError)
	workdir := fs.String("workdir", ".", "workspace directory")
	action := fs.String("action", "status", "action: status or reset-slot")
	slotID := fs.Int("slot", 0, "slot ID for reset-slot")
	llamaURL := fs.String("llama-url", "", "optional live llama-server URL")
	allowRemote := fs.Bool("allow-remote-llama", false, "explicitly authorize non-loopback --llama-url")
	scope := fs.String("scope", "public", "security scope")
	asJSON := fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 {
		emitErr(*asJSON, exitUsageOrInvalid, "invalid arguments for tiers")
		return exitUsageOrInvalid
	}
	if strings.TrimSpace(*llamaURL) != "" {
		if uErr := connector.ValidateEndpointURL(*llamaURL, *allowRemote); uErr != nil {
			emitErr(*asJSON, exitUsageOrInvalid, uErr.Error())
			return exitUsageOrInvalid
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	_, spec, _, caps, err := resolveRuntimeAndProfile(ctx, *llamaURL, "rtx3090")
	if err != nil {
		emitErr(*asJSON, exitRuntimeError, err.Error())
		return exitRuntimeError
	}
	mgr, _, err := loadTierManager(*workdir, caps, spec, *scope)
	if err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}
	if *action == "reset-slot" {
		ep, err := mgr.ResetSlotAfterErase(*slotID)
		if err != nil {
			emitErr(*asJSON, exitUsageOrInvalid, err.Error())
			return exitUsageOrInvalid
		}
		_ = removePersistedSlot(*workdir, *slotID)
		writeOut(*asJSON, map[string]any{"status": "ok", "reset_slot": *slotID, "new_epoch": ep})
		return exitOK
	}
	writeOut(*asJSON, mgr.SnapshotStatus())
	return exitOK
}

// cmdRPC implements a zero-daemon-tax persistent JSONL stdio stream keeping MmapIndex and kvtier.Manager warm in-process.
func cmdRPC(args []string) int {
	fs := flag.NewFlagSet("rpc", flag.ContinueOnError)
	workdir := fs.String("workdir", ".", "workspace directory")
	llamaURL := fs.String("llama-url", "", "optional live llama-server URL")
	allowRemote := fs.Bool("allow-remote-llama", false, "explicitly authorize non-loopback --llama-url")
	device := fs.String("device", "rtx3090", "hardware profile")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 {
		emitErr(true, exitUsageOrInvalid, "invalid arguments for rpc")
		return exitUsageOrInvalid
	}
	if strings.TrimSpace(*llamaURL) != "" {
		if uErr := connector.ValidateEndpointURL(*llamaURL, *allowRemote); uErr != nil {
			emitErr(true, exitUsageOrInvalid, uErr.Error())
			return exitUsageOrInvalid
		}
	}

	ctx := context.Background()
	rt, spec, hw, caps, err := resolveRuntimeAndProfile(ctx, *llamaURL, *device)
	if err != nil {
		emitErr(true, exitRuntimeError, err.Error())
		return exitRuntimeError
	}
	mgr, _, err := loadTierManager(*workdir, caps, spec, "public")
	if err != nil {
		emitErr(true, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}

	var ledger *store.MemoryLedger
	var mIdx *store.MmapIndex
	reloadIndex := func() error {
		if mIdx != nil {
			_ = mIdx.Close()
			mIdx = nil
		}
		l, idx, oErr := openStore(*workdir)
		if oErr != nil {
			return oErr
		}
		ledger = l
		mIdx = idx
		return nil
	}
	_ = reloadIndex()
	defer func() {
		if mIdx != nil {
			_ = mIdx.Close()
		}
	}()

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 64*1024), 8*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var req struct {
			ID       string `json:"id"`
			Op       string `json:"op"`
			Query    string `json:"query"`
			Budget   string `json:"budget"`
			Format   string `json:"format"`
			Scope    string `json:"scope"`
			TopK     int    `json:"top_k"`
			MaxToks  int    `json:"max_tokens"`
			ValidAt  int64  `json:"valid_at"`
			KnownSeq uint64 `json:"known_seq"`
		}
		if err := json.Unmarshal([]byte(line), &req); err != nil {
			writeJSON(map[string]any{"id": req.ID, "status": "error", "error": err.Error()})
			continue
		}
		if req.Scope == "" {
			req.Scope = "public"
		}
		if req.TopK <= 0 {
			req.TopK = 10
		}
		if req.Budget == "" {
			req.Budget = "auto"
		}
		if req.Format == "" {
			req.Format = "auto"
		}
		switch req.Op {
		case "ping":
			writeJSON(map[string]any{"id": req.ID, "status": "ok", "engine": "sakiyomi", "version": engineVersion})
		case "reload":
			if rErr := reloadIndex(); rErr != nil {
				writeJSON(map[string]any{"id": req.ID, "status": "error", "error": rErr.Error()})
			} else {
				writeJSON(map[string]any{"id": req.ID, "status": "ok", "records": len(ledger.Records)})
			}
		case "search":
			if mIdx == nil {
				if rErr := reloadIndex(); rErr != nil {
					writeJSON(map[string]any{"id": req.ID, "status": "error", "error": rErr.Error()})
					continue
				}
			}
			t0 := time.Now()
			effV := req.ValidAt
			if effV == 0 && store.HasHistoricalTimelineIntent(req.Query) {
				effV = -1
			}
			sc := parseScopes(req.Scope)
			hits := mIdx.SearchBM25F(req.Query, ledger, req.TopK, effV, req.KnownSeq, sc, nil)
			seeds := make([]int, 0, len(hits))
			sMap := make(map[int]float64, len(hits))
			for _, h := range hits {
				seeds = append(seeds, h.DocIndex)
				sMap[h.DocIndex] = h.CombinedScore
			}
			cl := ledger.ExpandClosureAndAssociative(seeds, sMap, effV, req.KnownSeq, sc, 1)
			writeJSON(map[string]any{
				"id":                req.ID,
				"status":            "ok",
				"elapsed_ms":        float64(time.Since(t0).Microseconds()) / 1000.0,
				"closed_facts":      cl.Selected,
				"withheld_base_ids": cl.WithheldBaseIDs,
			})
		case "plan":
			if mIdx == nil {
				if rErr := reloadIndex(); rErr != nil {
					writeJSON(map[string]any{"id": req.ID, "status": "error", "error": rErr.Error()})
					continue
				}
			}
			t0 := time.Now()
			sc := parseScopes(req.Scope)
			hits := mIdx.SearchBM25F(req.Query, ledger, req.TopK, req.ValidAt, req.KnownSeq, sc, nil)
			seeds := make([]int, 0, len(hits))
			sIdx := make(map[int]float64, len(hits))
			sDig := make(map[string]float64, len(hits))
			for _, h := range hits {
				seeds = append(seeds, h.DocIndex)
				sIdx[h.DocIndex] = h.CombinedScore
				sDig[h.RevisionDigest] = h.CombinedScore
			}
			cl := ledger.ExpandClosureAndAssociative(seeds, sIdx, req.ValidAt, req.KnownSeq, sc, 1)
			bList, bErr := parseBudgetList(req.Budget)
			if bErr != nil {
				writeJSON(map[string]any{"id": req.ID, "status": "error", "error": bErr.Error()})
				continue
			}
			salt := buildCanonicalSalt(spec.ModelID, req.Scope)
			dink, pErr := planner.OptimizeDinkelbachJCA(
				ctx, rt, mgr, spec, hw, salt, cl.Selected, sDig, req.Query, bList,
				planner.RenderFormat(req.Format), 48,
				hw.UnifiedMemory && caps.ActiveDecodeSlots > 0, caps.SlotSaveSupported,
			)
			if pErr != nil {
				writeJSON(map[string]any{"id": req.ID, "status": "error", "error": pErr.Error()})
				continue
			}
			writeJSON(map[string]any{
				"id":         req.ID,
				"status":     "ok",
				"elapsed_ms": float64(time.Since(t0).Microseconds()) / 1000.0,
				"optimal":    dink.Optimal,
				"lambda_jca": dink.LambdaStarJCA,
			})
		case "query":
			if mIdx == nil {
				_ = reloadIndex()
			}
			resMap, _ := executeQuerySession(ctx, *workdir, req.Query, req.Budget, req.Format, *llamaURL, *device, req.MaxToks, req.ValidAt, req.KnownSeq, req.Scope, req.TopK, rt, &spec, &hw, mgr, ledger, mIdx)
			resMap["id"] = req.ID
			writeJSON(resMap)
		case "quit", "exit":
			writeJSON(map[string]any{"id": req.ID, "status": "bye"})
			return exitOK
		default:
			writeJSON(map[string]any{"id": req.ID, "status": "error", "error": "unknown rpc op: " + req.Op})
		}
	}
	if err := scanner.Err(); err != nil {
		emitErr(true, exitRuntimeError, "rpc stdin read error: "+err.Error())
		return exitRuntimeError
	}
	return exitOK
}

func cmdBench(args []string) int {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	asJSON := fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil {
		return exitUsageOrInvalid
	}
	rep := bench.RunDeterministicSuites()
	writeOut(*asJSON, rep)
	if !rep.AllPassed {
		return exitIntegrityFailure
	}
	return exitOK
}

func buildCanonicalSalt(modelID, scope string) kvtier.ExecutionSalt {
	return kvtier.ExecutionSalt{
		ModelID:        modelID,
		KVQuantization: "q8_0",
		RoPEPolicy:     "causal_exact",
		Scope:          scope,
	}
}

func openStore(workdir string) (*store.MemoryLedger, *store.MmapIndex, error) {
	ledgerPath := filepath.Join(workdir, "ledger.jsonl")
	idxPath := filepath.Join(workdir, "index.skidx")
	ledger, err := store.LoadLedger(ledgerPath)
	if err != nil {
		return nil, nil, err
	}
	if _, stErr := os.Stat(idxPath); os.IsNotExist(stErr) {
		if bErr := store.BuildIndexFile(idxPath, ledger); bErr != nil {
			return nil, nil, bErr
		}
	}
	mIdx, err := store.OpenMmapIndex(idxPath)
	if err != nil {
		return nil, nil, err
	}
	return ledger, mIdx, nil
}

func resolveRuntimeAndProfile(ctx context.Context, llamaURL, device string) (connector.Runtime, kvtier.ModelKVSpec, kvtier.HardwareProfile, connector.RuntimeCapabilities, error) {
	hw := kvtier.RTX3090Profile()
	spec := kvtier.DefaultQwen35BMoESpec()
	if strings.Contains(strings.ToLower(device), "dgx") || strings.Contains(strings.ToLower(device), "uma") {
		hw = kvtier.DGXSparkUMAProfile()
		spec = kvtier.DefaultDeepSeekMLASpec()
	}
	if strings.TrimSpace(llamaURL) == "" {
		mock := connector.NewOfflineMockRuntime(4, false)
		caps, _ := mock.ProbeCapabilities(ctx)
		return mock, spec, hw, caps, nil
	}
	client := connector.NewLlamaServerClient(llamaURL, 180*time.Second)
	caps, err := client.ProbeCapabilities(ctx)
	if err != nil {
		return nil, spec, hw, connector.RuntimeCapabilities{}, err
	}
	if caps.ModelID != "" {
		spec.ModelID = caps.ModelID
	}
	return client, spec, hw, caps, nil
}

func loadTierManager(workdir string, caps connector.RuntimeCapabilities, spec kvtier.ModelKVSpec, scope string) (*kvtier.Manager, kvtier.ExecutionSalt, error) {
	l2Dir := filepath.Join(workdir, "kv_l2_nvme")
	numSlots := caps.TotalSlots
	if numSlots <= 0 {
		numSlots = 4
	}
	mgr, err := kvtier.NewManager(kvtier.ManagerConfig{
		NumVRAMSlots: numSlots,
		BlockSize:    16,
		L1MaxBytes:   256 * 1024 * 1024,
		L2MaxBytes:   2 * 1024 * 1024 * 1024,
		L2Dir:        l2Dir,
	})
	if err != nil {
		return nil, kvtier.ExecutionSalt{}, err
	}
	salt := buildCanonicalSalt(spec.ModelID, scope)

	// Reload persisted L0 slot metadata if present so consecutive CLI calls track slot prefixes cleanly.
	statePath := filepath.Join(workdir, "tier_slots.json")
	if raw, rErr := os.ReadFile(statePath); rErr == nil {
		var st persistedTierState
		if json.Unmarshal(raw, &st) == nil {
			for _, ps := range st.Slots {
				if ps.SlotID >= 0 && ps.SlotID < numSlots && len(ps.Tokens) > 0 {
					psSalt := buildCanonicalSalt(ps.ModelID, ps.Scope)
					ep, bErr := mgr.BeginSlotStaging(ps.SlotID)
					if bErr == nil {
						_ = mgr.CommitSlotReady(ps.SlotID, ep, psSalt, ps.Tokens, "")
					}
				}
			}
		}
	}
	return mgr, salt, nil
}

func saveSlotTierState(workdir string, slotID int, epoch uint64, salt kvtier.ExecutionSalt, scope, modelID string, tokens []int32) error {
	statePath := filepath.Join(workdir, "tier_slots.json")
	var st persistedTierState
	if raw, err := os.ReadFile(statePath); err == nil {
		_ = json.Unmarshal(raw, &st)
	}
	updated := false
	d := salt.Digest()
	saltHex := fmt.Sprintf("%x", d[:16])
	entry := persistedSlot{
		SlotID:   slotID,
		Epoch:    epoch,
		SaltHash: saltHex,
		Scope:    scope,
		ModelID:  modelID,
		Tokens:   tokens,
	}
	for i := range st.Slots {
		if st.Slots[i].SlotID == slotID {
			st.Slots[i] = entry
			updated = true
			break
		}
	}
	if !updated {
		st.Slots = append(st.Slots, entry)
	}
	b, err := json.Marshal(st)
	if err != nil {
		return err
	}
	return store.AtomicWriteFile(statePath, b, 0o644)
}

func removePersistedSlot(workdir string, slotID int) error {
	statePath := filepath.Join(workdir, "tier_slots.json")
	raw, err := os.ReadFile(statePath)
	if err != nil {
		return nil
	}
	var st persistedTierState
	if json.Unmarshal(raw, &st) != nil {
		return nil
	}
	var kept []persistedSlot
	for _, s := range st.Slots {
		if s.SlotID != slotID {
			kept = append(kept, s)
		}
	}
	st.Slots = kept
	b, err := json.Marshal(st)
	if err != nil {
		return err
	}
	return store.AtomicWriteFile(statePath, b, 0o644)
}

func parseInputFacts(input string) ([]store.FactRecord, error) {
	trimmed := strings.TrimSpace(input)
	if strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[") {
		return decodeFactsBytes([]byte(trimmed))
	}
	raw, err := os.ReadFile(input)
	if err != nil {
		return nil, err
	}
	return decodeFactsBytes(raw)
}

func decodeFactsBytes(raw []byte) ([]store.FactRecord, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" {
		return nil, errors.New("empty fact input")
	}
	if strings.HasPrefix(trimmed, "[") {
		var arr []store.FactRecord
		if err := json.Unmarshal([]byte(trimmed), &arr); err != nil {
			return nil, err
		}
		return arr, nil
	}
	lines := strings.Split(trimmed, "\n")
	var out []store.FactRecord
	for _, ln := range lines {
		ln = strings.TrimSpace(ln)
		if ln == "" {
			continue
		}
		var r store.FactRecord
		if err := json.Unmarshal([]byte(ln), &r); err != nil {
			return nil, err
		}
		if strings.TrimSpace(r.FactID) == "" {
			return nil, errors.New("fact_id is required on every ingested record")
		}
		out = append(out, r)
	}
	return out, nil
}

func parseScopes(raw string) map[string]bool {
	out := make(map[string]bool)
	for _, p := range strings.Split(raw, ",") {
		p = strings.TrimSpace(p)
		if p != "" {
			out[p] = true
		}
	}
	if len(out) == 0 {
		out["public"] = true
	}
	return out
}

func parseBudgetList(raw string) ([]int, error) {
	s := strings.ToLower(strings.TrimSpace(raw))
	switch s {
	case "", "auto", "dinkelbach", "ladder":
		return planner.Standard11Budgets, nil
	case "full", "-1":
		return []int{-1}, nil
	default:
		v, err := strconv.Atoi(s)
		if err != nil || v < -1 {
			return nil, fmt.Errorf("invalid --budget %q (use auto, full, or non-negative integer)", raw)
		}
		return []int{v}, nil
	}
}

func writeOut(asJSON bool, v any) {
	if asJSON {
		writeJSON(v)
		return
	}
	b, _ := json.MarshalIndent(v, "", "  ")
	fmt.Println(string(b))
}

func writeJSON(v any) {
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
}

func emitErr(asJSON bool, code int, msg string) {
	if asJSON {
		writeJSON(map[string]any{"status": "error", "exit_code": code, "error": msg})
	} else {
		fmt.Fprintf(os.Stderr, "error (code %d): %s\n", code, msg)
	}
}
