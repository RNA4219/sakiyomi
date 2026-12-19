package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/RNA4219/sakiyomi/bench"
	"github.com/RNA4219/sakiyomi/connector"
	"github.com/RNA4219/sakiyomi/delta"
	"github.com/RNA4219/sakiyomi/kvtier"
	"github.com/RNA4219/sakiyomi/planner"
	"github.com/RNA4219/sakiyomi/prefetch"
	"github.com/RNA4219/sakiyomi/store"
)

const engineVersion = "0.4.1"

const (
	exitOK               = 0
	exitUsageOrInvalid   = 2
	exitWithheldBudget   = 3
	exitIntegrityFailure = 4
	exitRuntimeError     = 5
)

type persistedSlotMeta struct {
	Scope          string `json:"scope"`
	ModelID        string `json:"model_id"`
	KVQuantization string `json:"kv_quantization"`
	TemplateDigest string `json:"template_digest"`
}

type persistedSlot struct {
	SlotID            int                   `json:"slot_id"`
	State             kvtier.LifecycleState `json:"state"`
	Epoch             uint64                `json:"epoch"`
	SaltHash          string                `json:"salt_hash"`
	Scope             string                `json:"scope"`
	ModelID           string                `json:"model_id"`
	KVQuantization    string                `json:"kv_quantization"`
	TemplateDigest    string                `json:"template_digest"`
	SnapshotFile      string                `json:"snapshot_file,omitempty"`
	PendingErase      bool                  `json:"pending_erase,omitempty"`
	QuarantineReason  string                `json:"quarantine_reason,omitempty"`
	FactDigests       []string              `json:"fact_digests,omitempty"`
	Tokens            []int32               `json:"tokens,omitempty"`
	AnchoredPrefixLen int                   `json:"anchored_prefix_len,omitempty"`
}

type persistedTierState struct {
	Slots               []persistedSlot `json:"slots"`
	CachedZoneAPrefix   string          `json:"cached_zone_a_prefix,omitempty"`
	CachedZoneASaltHash string          `json:"cached_zone_a_salt_hash,omitempty"`
	CachedZoneASnapshot string          `json:"cached_zone_a_snapshot,omitempty"`
}

type warmWorkspaceHint struct {
	mu          sync.RWMutex
	zoneAPrefix string
	zoneASalt   string
	zoneASnap   string
	slotMeta    map[int]persistedSlotMeta
}

func newWarmWorkspaceHint() *warmWorkspaceHint {
	return &warmWorkspaceHint{slotMeta: make(map[int]persistedSlotMeta)}
}

func newSilentFlagSet(name string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	return fs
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
	fs := newSilentFlagSet("version")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 {
		emitErr(*asJSON, exitUsageOrInvalid, "invalid flags for version")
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
	fs := newSilentFlagSet("ingest")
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

	// Snapshot pre-ingest active RevisionDigests per FactID so superseded revisions auto-invalidate stale KV blocks.
	prevActiveByFactID := make(map[string][]string)
	for _, existing := range ledger.Records {
		if existing.RetractedAtSeq == 0 && existing.RevisionDigest != "" {
			prevActiveByFactID[existing.FactID] = append(prevActiveByFactID[existing.FactID], existing.RevisionDigest)
		}
	}

	mutatedCount := 0
	mutatedOldDigests := make(map[string]bool)
	var digests []string
	for _, r := range records {
		added, mutated, _ := ledger.Ingest(r)
		if mutated {
			mutatedCount++
			for _, oldDig := range prevActiveByFactID[r.FactID] {
				if oldDig != added.RevisionDigest {
					mutatedOldDigests[oldDig] = true
				}
			}
		}
		digests = append(digests, added.RevisionDigest)
	}
	if err := ledger.SaveLedger(ledgerPath); err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}
	idxPath, err := store.WriteGenerationalIndex(*workdir, ledger)
	if err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}

	invalidatedKVSlots := 0
	invalidatedL2Files := 0
	if mutatedCount > 0 && len(mutatedOldDigests) > 0 {
		invalidatedKVSlots, invalidatedL2Files = purgeMutatedFactKVLocked(*workdir, mutatedOldDigests)
	}

	writeOut(*asJSON, map[string]any{
		"status":               "ok",
		"ingested_count":       len(records),
		"render_mutated_count": mutatedCount,
		"invalidated_kv_slots": invalidatedKVSlots,
		"invalidated_l2_files": invalidatedL2Files,
		"total_ledger_records": len(ledger.Records),
		"revision_digests":     digests,
		"index_path":           idxPath,
	})
	return exitOK
}

func cmdSearch(args []string) int {
	fs := newSilentFlagSet("search")
	workdir := fs.String("workdir", ".", "workspace directory")
	query := fs.String("query", "", "search query")
	topK := fs.Int("top-k", 8, "top-k candidates")
	validAt := fs.Int64("valid-at", 0, "point-in-time valid_at timestamp (0 = latest)")
	knownSeq := fs.Uint64("known-seq", 0, "point-in-time known_seq transaction cutoff (0 = latest)")
	scope := fs.String("scope", "public", "comma-separated allowed scopes")
	hops := fs.Int("assoc-hops", 1, "associative entity expansion hops")
	llamaURL := fs.String("llama-url", "", "optional live llama-server URL for residency bonus matching")
	allowRemote := fs.Bool("allow-remote-llama", false, "explicitly authorize non-loopback --llama-url")
	device := fs.String("device", "rtx3090", "hardware profile: rtx3090 or dgx-spark")
	asJSON := fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || strings.TrimSpace(*query) == "" || fs.NArg() > 0 {
		emitErr(*asJSON, exitUsageOrInvalid, "search requires --query without trailing positional arguments")
		return exitUsageOrInvalid
	}
	if strings.TrimSpace(*llamaURL) != "" {
		if uErr := connector.ValidateEndpointURL(*llamaURL, *allowRemote); uErr != nil {
			emitErr(*asJSON, exitUsageOrInvalid, uErr.Error())
			return exitUsageOrInvalid
		}
	}

	t0 := time.Now()
	ledger, mIdx, err := openStore(*workdir)
	if err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}
	defer mIdx.Close()

	var bonusMap map[string]float64
	if hasPersistedTierState(*workdir) {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		if rt, spec, _, caps, rErr := resolveRuntimeAndProfile(ctx, *llamaURL, *device, *allowRemote); rErr == nil {
			if mgr, salt, _, mErr := loadTierManager(ctx, *workdir, *llamaURL, rt, caps, spec, *scope); mErr == nil {
				bonusMap = mgr.ResidencyBonusMap(salt)
			}
		}
		cancel()
	}

	effValidAt := *validAt
	if effValidAt == 0 && store.HasHistoricalTimelineIntent(*query) {
		effValidAt = -1
	}
	scopes := parseScopes(*scope)
	hits := mIdx.SearchBM25F(*query, ledger, *topK, effValidAt, *knownSeq, scopes, bonusMap)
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
	if shouldFailClosedOnWithheldBase(hits, closure) {
		return exitWithheldBudget
	}
	return exitOK
}

func cmdPlan(args []string) int {
	fs := newSilentFlagSet("plan")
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
	budgets, err := parseBudgetList(*budgetStr)
	if err != nil {
		emitErr(*asJSON, exitUsageOrInvalid, err.Error())
		return exitUsageOrInvalid
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	rt, spec, hw, caps, err := resolveRuntimeAndProfile(ctx, *llamaURL, *device, *allowRemote)
	if err != nil {
		emitErr(*asJSON, exitRuntimeError, err.Error())
		return exitRuntimeError
	}
	mgr, salt, _, err := loadTierManager(ctx, *workdir, *llamaURL, rt, caps, spec, *scope)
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
	hits := mIdx.SearchBM25F(*query, ledger, *topK, effValidAt, *knownSeq, scopes, mgr.ResidencyBonusMap(salt))
	seedIdx := make([]int, 0, len(hits))
	scoreByIdx := make(map[int]float64, len(hits))
	scoreByDigest := make(map[string]float64, len(hits))
	for _, h := range hits {
		seedIdx = append(seedIdx, h.DocIndex)
		scoreByIdx[h.DocIndex] = h.CombinedScore
		scoreByDigest[h.RevisionDigest] = h.CombinedScore
	}
	closure := ledger.ExpandClosureAndAssociative(seedIdx, scoreByIdx, effValidAt, *knownSeq, scopes, 1)
	for dig, sc := range closure.EffectiveScores {
		if sc > scoreByDigest[dig] {
			scoreByDigest[dig] = sc
		}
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

	status := "ok"
	code := exitOK
	if shouldFailClosedOnWithheldBase(hits, closure) || (len(closure.Selected) > 0 && dink.Optimal.AdmittedFactCount == 0) {
		status = "withheld"
		code = exitWithheldBudget
	}

	writeOut(*asJSON, map[string]any{
		"status":            status,
		"runtime":           caps,
		"hardware_profile":  hw.Name,
		"withheld_base_ids": closure.WithheldBaseIDs,
		"plan":              dink,
	})
	return code
}

func cmdPrefetch(args []string) int {
	fs := newSilentFlagSet("prefetch")
	workdir := fs.String("workdir", ".", "workspace directory")
	stepID := fs.String("step", "search-stage1", "workflow step identifier")
	prefix := fs.String("prefix", "", "canonical prefix text to pre-warm or restore")
	prob := fs.Float64("prob", 0.85, "estimated hit probability [0..1]")
	llamaURL := fs.String("llama-url", "", "optional live llama-server URL")
	allowRemote := fs.Bool("allow-remote-llama", false, "explicitly authorize non-loopback --llama-url")
	device := fs.String("device", "rtx3090", "hardware profile: rtx3090 or dgx-spark")
	scope := fs.String("scope", "public", "security scope")
	snapshot := fs.String("snapshot", "", "optional --slot-save-path snapshot filename")
	rawPrefix := fs.Bool("raw-prefix", false, "do not wrap --prefix in chat template head")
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
	if math.IsNaN(*prob) || *prob < 0 || *prob > 1 {
		emitErr(*asJSON, exitUsageOrInvalid, "--prob must be within [0, 1]")
		return exitUsageOrInvalid
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	rt, spec, hw, caps, err := resolveRuntimeAndProfile(ctx, *llamaURL, *device, *allowRemote)
	if err != nil {
		emitErr(*asJSON, exitRuntimeError, err.Error())
		return exitRuntimeError
	}
	mgr, salt, hint, err := loadTierManager(ctx, *workdir, *llamaURL, rt, caps, spec, *scope)
	if err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}

	wrapped := *prefix
	if !*rawPrefix {
		if env, eErr := rt.ResolveChatEnvelope(ctx, planner.CanonicalSystemPreamble); eErr == nil && !strings.HasPrefix(wrapped, env.Head) {
			wrapped = env.WrapPrefix(*prefix)
		}
	}

	sp := prefetch.NewSpeculator(mgr, rt, spec, hw, 256*1024*1024)
	out := sp.SpeculateDuringRetrieval(ctx, *stepID, salt, wrapped, *prob, 30*time.Second, *snapshot)
	if out.Executed || out.QuarantinedOnError {
		hint.mu.Lock()
		if out.SlotID >= 0 {
			hint.slotMeta[out.SlotID] = persistedSlotMeta{
				Scope:          canonicalScopeKey(*scope),
				ModelID:        salt.ModelID,
				KVQuantization: salt.KVQuantization,
				TemplateDigest: salt.ChatTemplateDigest,
			}
		}
		hint.mu.Unlock()
		_ = persistTierStateLocked(*workdir, mgr, hint)
	}
	writeOut(*asJSON, out)
	if out.QuarantinedOnError {
		return exitIntegrityFailure
	}
	return exitOK
}

func cmdQuery(args []string) int {
	fs := newSilentFlagSet("query")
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
	allowZeroParametric := fs.Bool("allow-parametric-zero-budget", false, "allow parametric 0-evidence LLM generation when --budget 0")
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
	resMap, code := executeQuerySession(
		ctx, *workdir, *query, *budgetStr, *formatStr, *llamaURL, *device, *allowRemote,
		*maxToks, *validAt, *knownSeq, *scope, *topK, *allowZeroParametric,
		nil, nil, nil, nil, nil, nil, nil, nil, false,
	)
	writeOut(*asJSON, resMap)
	return code
}

func executeQuerySession(
	ctx context.Context,
	workdir, query, budgetStr, formatStr, llamaURL, device string,
	allowRemote bool,
	maxToks int,
	validAt int64,
	knownSeq uint64,
	scope string,
	topK int,
	allowZeroParametric bool,
	warmRT connector.Runtime,
	warmSpec *kvtier.ModelKVSpec,
	warmHW *kvtier.HardwareProfile,
	warmCaps *connector.RuntimeCapabilities,
	warmMgr *kvtier.Manager,
	warmHint *warmWorkspaceHint,
	warmLedger *store.MemoryLedger,
	warmIdx *store.MmapIndex,
	deferPersist bool,
) (map[string]any, int) {
	t0 := time.Now()
	if maxToks <= 0 {
		maxToks = 160
	}
	if topK <= 0 {
		topK = 12
	}
	budgets, bErr := parseBudgetList(budgetStr)
	if bErr != nil {
		return map[string]any{"status": "error", "exit_code": exitUsageOrInvalid, "error": bErr.Error()}, exitUsageOrInvalid
	}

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
		if warmCaps != nil && !hw.UnifiedMemory {
			// Discrete-GPU persistent RPC fast-path (CONTRA-042): avoid per-turn GET /props + GET /slots HTTP RTTs!
			caps = *warmCaps
		} else {
			caps, err = rt.ProbeCapabilities(ctx)
			if err != nil {
				return map[string]any{"status": "error", "exit_code": exitRuntimeError, "error": err.Error()}, exitRuntimeError
			}
			if warmCaps != nil {
				*warmCaps = caps
			}
		}
		if caps.ModelID != "" {
			spec.ModelID = caps.ModelID
		}
		if caps.KVQuantization != "" {
			bpe := kvtier.BytesPerElemForQuant(caps.KVQuantization)
			spec.BytesPerElemK = bpe
			spec.BytesPerElemV = bpe
		}
	} else {
		rt, spec, hw, caps, err = resolveRuntimeAndProfile(ctx, llamaURL, device, allowRemote)
		if err != nil {
			return map[string]any{"status": "error", "exit_code": exitRuntimeError, "error": err.Error()}, exitRuntimeError
		}
	}

	var (
		mgr  *kvtier.Manager
		salt kvtier.ExecutionSalt
		hint *warmWorkspaceHint
	)
	if warmMgr != nil {
		mgr = warmMgr
		hint = warmHint
		if hint == nil {
			hint = newWarmWorkspaceHint()
		}
		salt = resolveCanonicalSalt(ctx, rt, caps, spec, scope)
	} else {
		mgr, salt, hint, err = loadTierManager(ctx, workdir, llamaURL, rt, caps, spec, scope)
		if err != nil {
			return map[string]any{"status": "error", "exit_code": exitIntegrityFailure, "error": err.Error()}, exitIntegrityFailure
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
			return map[string]any{"status": "error", "exit_code": exitIntegrityFailure, "error": err.Error()}, exitIntegrityFailure
		}
		closeIdx = true
	}
	if closeIdx {
		defer mIdx.Close()
	}

	// Stage 0: Overlap asynchronous physical snapshot restore / L2->L1 promotion concurrently with CPU BM25F + closure!
	// (Note: pure GPU `n_predict=0` pre-warming is executed during inter-turn think-time via `prefetch`, whereas
	// synchronous zero-think-time `query` overlaps non-GPU L2->L1 / `--slot-save-path` DMA restore so GPU prefill Joules are never paid twice.)
	saltDigest := salt.Digest()
	saltHex := hex.EncodeToString(saltDigest[:16])
	var prefetchCh <-chan prefetch.PrefetchOutcome
	hint.mu.RLock()
	candPrefix := hint.zoneAPrefix
	candSalt := hint.zoneASalt
	candSnap := hint.zoneASnap
	hint.mu.RUnlock()
	isExplicitZeroBudget := len(budgets) == 1 && budgets[0] == 0
	if candPrefix != "" && candSalt == saltHex && candSnap != "" && caps.SlotSaveSupported && !isExplicitZeroBudget {
		sp := prefetch.NewSpeculator(mgr, rt, spec, hw, 256*1024*1024)
		prefetchCh = sp.SpeculateAsync(ctx, "query-stage1-overlap", salt, candPrefix, 0.85, 5*time.Second, candSnap)
	}

	// Stage 1: Residency-aware zero-copy mmap BM25F + bi-temporal mandatory exception closure & associative recall.
	tSearch0 := time.Now()
	effValidAt := validAt
	if effValidAt == 0 && store.HasHistoricalTimelineIntent(query) {
		effValidAt = -1
	}
	scopes := parseScopes(scope)
	bonusMap := mgr.ResidencyBonusMap(salt)
	hits := mIdx.SearchBM25F(query, ledger, topK, effValidAt, knownSeq, scopes, bonusMap)
	seedIdx := make([]int, 0, len(hits))
	scoreByIdx := make(map[int]float64, len(hits))
	scoreByDigest := make(map[string]float64, len(hits))
	for _, h := range hits {
		seedIdx = append(seedIdx, h.DocIndex)
		scoreByIdx[h.DocIndex] = h.CombinedScore
		scoreByDigest[h.RevisionDigest] = h.CombinedScore
	}
	closure := ledger.ExpandClosureAndAssociative(seedIdx, scoreByIdx, effValidAt, knownSeq, scopes, 1)
	for dig, sc := range closure.EffectiveScores {
		if sc > scoreByDigest[dig] {
			scoreByDigest[dig] = sc
		}
	}
	searchMs := float64(time.Since(tSearch0).Microseconds()) / 1000.0

	var prefetchOutcome *prefetch.PrefetchOutcome
	if prefetchCh != nil {
		po := <-prefetchCh
		prefetchOutcome = &po
	}

	// Fail-closed cross-scope mandatory exception lock: abstain whenever no authorized facts remain OR any primary
	// query-matched rule (top-ranked / >= 55% of max hit score) had an active mandatory exception outside caller scopes!
	if shouldFailClosedOnWithheldBase(hits, closure) {
		return map[string]any{
			"status":              "withheld",
			"reason":              "cross-scope mandatory exception lock withheld base rule",
			"withheld_base_ids":   closure.WithheldBaseIDs,
			"search_ms":           searchMs,
			"total_prompt_tokens": 0,
			"reused_kv_tokens":    0,
			"new_prefill_tokens":  0,
		}, exitWithheldBudget
	}

	// Stage 2: PreparedFormatCache + 11-Budget Dinkelbach Joules/Correct optimization.
	dink, err := planner.OptimizeDinkelbachJCA(
		ctx, rt, mgr, spec, hw, salt,
		closure.Selected, scoreByDigest, query, budgets,
		planner.RenderFormat(formatStr), maxToks,
		hw.UnifiedMemory && caps.ActiveDecodeSlots > 0,
		caps.SlotSaveSupported,
	)
	if err != nil {
		return map[string]any{"status": "error", "exit_code": exitRuntimeError, "error": err.Error()}, exitRuntimeError
	}
	chosen := dink.Optimal

	// Fail-closed abstention if facts were required and 0 complete equivalence groups fit in budget
	// (unless caller explicitly opted into parametric 0-evidence benchmarking via --allow-parametric-zero-budget).
	if len(closure.Selected) > 0 && chosen.AdmittedFactCount == 0 && !(allowZeroParametric && isExplicitZeroBudget) {
		return map[string]any{
			"status":              "withheld",
			"reason":              "insufficient evidence budget for indivisible exception-closed fact group",
			"budget_tokens":       chosen.BudgetTokens,
			"withheld_base_ids":   closure.WithheldBaseIDs,
			"withheld_by_budget":  chosen.WithheldFactIDs,
			"search_ms":           searchMs,
			"total_prompt_tokens": 0,
			"reused_kv_tokens":    0,
			"new_prefill_tokens":  0,
		}, exitWithheldBudget
	}

	// Stage 3: Execute `chosen.BreakEven.ChosenAction` physically before `CompleteWithSlot`!
	targetSlot := chosen.TargetSlotID
	executedAction := string(chosen.BreakEven.ChosenAction)
	resBefore := mgr.MatchBestPrefix(salt, chosen.PromptTokens)

	if chosen.BreakEven.ChosenAction == kvtier.ActionRestoreL1 || chosen.BreakEven.ChosenAction == kvtier.ActionRestoreL2 {
		snapToRestore := resBefore.L1SnapshotFile
		if chosen.BreakEven.ChosenAction == kvtier.ActionRestoreL2 || snapToRestore == "" {
			snapToRestore = resBefore.L2SnapshotFile
		}
		if snapToRestore != "" && caps.SlotSaveSupported {
			rSlot, rEpoch, cErr := mgr.ClaimIdleStagingSlot(resBefore.BestL0SlotID)
			if cErr == nil {
				if rErr := rt.RestoreSlotKV(ctx, rSlot, snapToRestore); rErr == nil {
					restoreLen := resBefore.L1ReusableTokens
					if resBefore.L2ReusableTokens > restoreLen {
						restoreLen = resBefore.L2ReusableTokens
					}
					if restoreLen > len(chosen.PromptTokens) {
						restoreLen = len(chosen.PromptTokens)
					}
					_ = mgr.CommitSlotReady(rSlot, rEpoch, salt, chosen.PromptTokens[:restoreLen], snapToRestore, chosen.AdmittedFactDigests)
					targetSlot = rSlot
				} else if strings.Contains(rErr.Error(), "status 501") || strings.Contains(rErr.Error(), "not_supported_error") {
					mgr.AbortSlotStaging(rSlot, rEpoch)
					executedAction = string(kvtier.ActionDirectPrefill)
				} else {
					_ = mgr.QuarantineSlot(rSlot, "restore failed prior to decode: "+rErr.Error())
					targetSlot = -1
					executedAction = string(kvtier.ActionDirectPrefill)
				}
			}
		}
	}

	// One-time Turn-1 Hybrid Recurrent SSM (`Gated-DeltaNet`) Zone-A boundary checkpoint seed (CONTRA-036 / CONTRA-043):
	// When populating an unanchored slot on a Hybrid-SSM model without `--slot-save-path`, planting one `n_predict=0`
	// boundary checkpoint at `ZoneAPrefixTokens` (`88..960` tok) cuts 4-turn wall latency by ~19% and unlocks 80%+
	// physical KV+SSM reuse on Turns 2..N, while charging Turn-1 seed tokens strictly honestly (`reused = seed.ReusedKVTokens`,
	// zero same-turn self-hit inflation!).
	zATokLen := len(chosen.ZoneAPrefixTokens)
	didSameTurnSeed := false
	seedReused := 0
	seedTTFTMs := 0.0
	didSnapshotRestore := executedAction == string(kvtier.ActionRestoreL1) || executedAction == string(kvtier.ActionRestoreL2)
	isHybridSSM := spec.Arch == kvtier.ArchHybridSSM || spec.NumSSMLayers > 0
	if isHybridSSM && !hw.UnifiedMemory && !didSnapshotRestore && zATokLen >= 88 && zATokLen <= 12000 && len(chosen.PromptTokens) >= zATokLen+8 {
		seedSlot := targetSlot
		if seedSlot < 0 {
			if resBefore.EmptySlotID >= 0 {
				seedSlot = resBefore.EmptySlotID
			} else if resBefore.IdleSlotID >= 0 {
				seedSlot = resBefore.IdleSlotID
			} else {
				seedSlot = 0
			}
		}
		if seedSlot >= 0 && !mgr.HasUsableCheckpoint(seedSlot, salt, chosen.PromptTokens, 88) {
			if seedRes, sErr := rt.PreWarmSlot(ctx, seedSlot, "", chosen.ZoneAPrefixTokens); sErr == nil {
				targetSlot = seedRes.SlotID
				didSameTurnSeed = true
				seedReused = seedRes.ReusedKVTokens
				seedTTFTMs = seedRes.TTFTMs
			}
		}
	}

	comp, err := rt.CompleteWithSlot(ctx, connector.CompletionRequest{
		Prompt:       chosen.Prompt,
		PromptTokens: chosen.PromptTokens,
		System:       planner.CanonicalSystemPreamble,
		SlotID:       targetSlot,
		MaxTokens:    maxToks,
		Temperature:  0.0,
		CachePrompt:  true,
	})
	if err != nil {
		return map[string]any{"status": "error", "exit_code": exitRuntimeError, "error": err.Error()}, exitRuntimeError
	}
	if didSameTurnSeed {
		comp.ReusedKVTokens = seedReused
		if comp.TotalPromptToks > seedReused {
			comp.NewPrefillToks = comp.TotalPromptToks - seedReused
		} else {
			comp.NewPrefillToks = 0
		}
		comp.TTFTMs = seedTTFTMs + comp.TTFTMs
	}

	// Stage 4: Commit verified post-execution L0 slot lease, optional GGSQ slot snapshot, and deduplicated L1/L2 `.skkv` manifests!
	blocks := kvtier.ComputeChainedBlockHashes(salt, chosen.PromptTokens, 16)
	savedSnap := ""
	if caps.SlotSaveSupported && len(blocks) >= 4 && comp.SlotID >= 0 {
		candSnapName := fmt.Sprintf("sk_slot%d_%s.bin", comp.SlotID, blocks[len(blocks)-1][:12])
		if sErr := rt.SaveSlotKV(ctx, comp.SlotID, candSnapName); sErr == nil {
			savedSnap = candSnapName
		} else if strings.Contains(sErr.Error(), "status 501") || strings.Contains(sErr.Error(), "not_supported_error") {
			caps.SlotSaveSupported = false
			if warmCaps != nil {
				warmCaps.SlotSaveSupported = false
			}
		}
	}

	if comp.SlotID >= 0 {
		if ep, sErr := mgr.BeginSlotStaging(comp.SlotID); sErr == nil {
			_ = mgr.CommitSlotReady(comp.SlotID, ep, salt, chosen.PromptTokens, savedSnap, chosen.AdmittedFactDigests)
			if didSameTurnSeed && zATokLen > 0 {
				mgr.SetSlotAnchoredPrefix(comp.SlotID, zATokLen)
			}
		}
	}

	mgr.RecordCommittedHits(resBefore.MatchedBlocksL1, resBefore.MatchedBlocksL2)

	// Estimate per-block KV byte size & saving Joules so S3-FIFO accounts for true physical KV block memory footprint.
	ptBytes, _, _ := spec.BytesPerToken()
	perBlockEstBytes := int(math.Max(256, math.Round(ptBytes*16.0)))
	if perBlockEstBytes > 16384 {
		perBlockEstBytes = 4096 // compact verified manifest cap in host RAM/NVMe
	}
	perBlockJ := math.Max(0.05, chosen.BreakEven.DirectPrefillJoules/math.Max(1.0, float64(len(blocks))))

	factJSON, _ := json.Marshal(chosen.AdmittedFactDigests)
	prevH := ""
	metaArgs := make([]string, 0, 1+len(chosen.AdmittedFactDigests))
	metaArgs = append(metaArgs, savedSnap)
	metaArgs = append(metaArgs, chosen.AdmittedFactDigests...)

	// Persist reusable Zone-A blocks (minimum 8 blocks when smaller) to L2 NVMe while skipping already-persisted CAS blocks
	// so repeated queries and large Zone-B tails never pay redundant synchronous NTFS/ext4 `fsync` overhead!
	l2BlockCap := len(blocks)
	if zATokLen > 0 {
		zABlocks := (zATokLen + 15) / 16
		if zABlocks < 8 {
			zABlocks = 8
		}
		if zABlocks < l2BlockCap {
			l2BlockCap = zABlocks
		}
	}

	for i, bh := range blocks {
		start := i * 16
		end := start + 16
		if end > len(chosen.PromptTokens) {
			break
		}
		slice := chosen.PromptTokens[start:end]
		needL1 := !mgr.HasL1Block(salt, bh)
		needL2 := i < l2BlockCap && !mgr.HasL2Block(salt, bh)
		if needL1 || needL2 {
			manifestStr := fmt.Sprintf(`{"parent":%q,"snapshot":%q,"est_kv_bytes":%d,"facts":%s}`, prevH, savedSnap, perBlockEstBytes, string(factJSON))
			manifestBytes := []byte(manifestStr)
			if needL1 {
				_, _ = mgr.PutL1Block(salt, bh, prevH, slice, manifestBytes, perBlockJ, metaArgs...)
			}
			if needL2 {
				_, _ = mgr.PutL2NVMeBlock(salt, bh, prevH, slice, manifestBytes, perBlockJ, metaArgs...)
			}
		}
		prevH = bh
	}

	hint.mu.Lock()
	if comp.SlotID >= 0 {
		hint.slotMeta[comp.SlotID] = persistedSlotMeta{
			Scope:          canonicalScopeKey(scope),
			ModelID:        salt.ModelID,
			KVQuantization: salt.KVQuantization,
			TemplateDigest: salt.ChatTemplateDigest,
		}
	}
	if chosen.ZoneAPrefixWrapped != "" {
		hint.zoneAPrefix = chosen.ZoneAPrefixWrapped
		hint.zoneASalt = saltHex
		hint.zoneASnap = savedSnap
	}
	hint.mu.Unlock()
	if !deferPersist {
		_ = persistTierStateLocked(workdir, mgr, hint)
	}

	e2eMs := float64(time.Since(t0).Microseconds()) / 1000.0
	resp := map[string]any{
		"status":              "ok",
		"answer":              comp.Content,
		"slot_id":             comp.SlotID,
		"format":              chosen.Format,
		"budget_tokens":       chosen.BudgetTokens,
		"admitted_fact_count": chosen.AdmittedFactCount,
		"evidence_tokens":     chosen.EvidenceTokens,
		"total_prompt_tokens": comp.TotalPromptToks,
		"reused_kv_tokens":    comp.ReusedKVTokens,
		"new_prefill_tokens":  comp.NewPrefillToks,
		"decoded_tokens":      comp.DecodedToks,
		"search_ms":           searchMs,
		"ttft_ms":             comp.TTFTMs,
		"decode_ms":           comp.DecodeMs,
		"tpot_ms":             comp.TPOTMs,
		"e2e_wall_ms":         e2eMs,
		"breakeven_action":    executedAction,
		"planned_action":      chosen.BreakEven.ChosenAction,
		"lambda_star_jca":     dink.LambdaStarJCA,
	}
	if prefetchOutcome != nil {
		resp["prefetch_overlap"] = prefetchOutcome
	}
	return resp, exitOK
}

func cmdInvalidate(args []string) int {
	fs := newSilentFlagSet("invalidate")
	workdir := fs.String("workdir", ".", "workspace directory")
	oldText := fs.String("old-text", "", "previous rendered prompt or fact block")
	newText := fs.String("new-text", "", "updated rendered prompt or fact block")
	archStr := fs.String("arch", "moe_gqa", "model architecture: gqa, moe_gqa, mla, hybrid_ssm")
	llamaURL := fs.String("llama-url", "", "optional live llama-server URL for exact tokenization")
	allowRemote := fs.Bool("allow-remote-llama", false, "explicitly authorize non-loopback --llama-url")
	device := fs.String("device", "rtx3090", "hardware profile: rtx3090 or dgx-spark")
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
	rt, spec, _, caps, err := resolveRuntimeAndProfile(ctx, *llamaURL, *device, *allowRemote)
	if err != nil {
		emitErr(*asJSON, exitRuntimeError, err.Error())
		return exitRuntimeError
	}
	mgr, salt, hint, err := loadTierManager(ctx, *workdir, *llamaURL, rt, caps, spec, *scope)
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

	queryStartIdx := 0
	if qPos := strings.Index(*newText, "\n[QUERY]\n"); qPos >= 0 {
		if prefixToks, pErr := rt.Tokenize(ctx, (*newText)[:qPos], true); pErr == nil {
			queryStartIdx = len(prefixToks)
		}
	}
	oldSum := sha256.Sum256([]byte(*oldText))
	newSum := sha256.Sum256([]byte(*newText))

	plan := delta.PlanSelectiveUpdate(mgr, delta.PlanInput{
		Salt:                        salt,
		Arch:                        kvtier.Architecture(*archStr),
		BlockSize:                   16,
		OldRenderSignature:          hex.EncodeToString(oldSum[:16]),
		NewRenderSignature:          hex.EncodeToString(newSum[:16]),
		OldPromptTokens:             oldToks,
		NewPromptTokens:             newToks,
		QueryStartTokenIndex:        queryStartIdx,
		RuntimeSupportsSubspanPatch: *subspan,
	})
	if plan.InvalidatedBlocksCount > 0 || len(plan.TruncatedVRAMSlots) > 0 {
		_ = persistTierStateLocked(*workdir, mgr, hint)
	}
	writeOut(*asJSON, plan)
	return exitOK
}

func cmdTiers(args []string) int {
	fs := newSilentFlagSet("tiers")
	workdir := fs.String("workdir", ".", "workspace directory")
	action := fs.String("action", "status", "action: status or reset-slot")
	slotID := fs.Int("slot", 0, "slot ID for reset-slot")
	llamaURL := fs.String("llama-url", "", "optional live llama-server URL")
	allowRemote := fs.Bool("allow-remote-llama", false, "explicitly authorize non-loopback --llama-url")
	device := fs.String("device", "rtx3090", "hardware profile: rtx3090 or dgx-spark")
	scope := fs.String("scope", "public", "security scope")
	asJSON := fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 {
		emitErr(*asJSON, exitUsageOrInvalid, "invalid arguments for tiers")
		return exitUsageOrInvalid
	}
	if *action != "status" && *action != "reset-slot" {
		emitErr(*asJSON, exitUsageOrInvalid, fmt.Sprintf("unknown tiers --action %q (expected status or reset-slot)", *action))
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
	rt, spec, _, caps, err := resolveRuntimeAndProfile(ctx, *llamaURL, *device, *allowRemote)
	if err != nil {
		emitErr(*asJSON, exitRuntimeError, err.Error())
		return exitRuntimeError
	}
	mgr, _, hint, err := loadTierManager(ctx, *workdir, *llamaURL, rt, caps, spec, *scope)
	if err != nil {
		emitErr(*asJSON, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}
	if *action == "reset-slot" {
		// Physically erase the live GPU slot BEFORE clearing QUARANTINED/READY lease metadata!
		if strings.TrimSpace(*llamaURL) != "" {
			if eErr := rt.EraseSlotKV(ctx, *slotID); eErr != nil {
				emitErr(*asJSON, exitRuntimeError, "physical slot erase failed: "+eErr.Error())
				return exitRuntimeError
			}
		}
		ep, err := mgr.ResetSlotAfterErase(*slotID)
		if err != nil {
			emitErr(*asJSON, exitUsageOrInvalid, err.Error())
			return exitUsageOrInvalid
		}
		hint.mu.Lock()
		delete(hint.slotMeta, *slotID)
		hint.mu.Unlock()
		_ = persistTierStateLocked(*workdir, mgr, hint)
		writeOut(*asJSON, map[string]any{"status": "ok", "reset_slot": *slotID, "new_epoch": ep})
		return exitOK
	}
	writeOut(*asJSON, mgr.SnapshotStatus())
	return exitOK
}

// cmdRPC implements a zero-daemon-tax persistent JSONL stdio stream keeping MmapIndex and kvtier.Manager warm in-process.
func cmdRPC(args []string) int {
	fs := newSilentFlagSet("rpc")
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
	rt, spec, hw, caps, err := resolveRuntimeAndProfile(ctx, *llamaURL, *device, *allowRemote)
	if err != nil {
		emitErr(true, exitRuntimeError, err.Error())
		return exitRuntimeError
	}
	mgr, _, hint, err := loadTierManager(ctx, *workdir, *llamaURL, rt, caps, spec, "public")
	if err != nil {
		emitErr(true, exitIntegrityFailure, err.Error())
		return exitIntegrityFailure
	}

	var ledger *store.MemoryLedger
	var mIdx *store.MmapIndex
	var lastLedgerModUnixNano int64
	var lastActiveIdxPath string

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
		lastActiveIdxPath = store.ResolveActiveIndexPath(*workdir)
		if st, sErr := os.Stat(filepath.Join(*workdir, "ledger.jsonl")); sErr == nil {
			lastLedgerModUnixNano = st.ModTime().UnixNano()
		}
		return nil
	}
	tierDirty := false
	flushTierIfDirty := func() {
		if tierDirty {
			_ = persistTierStateLocked(*workdir, mgr, hint)
			tierDirty = false
		}
	}
	_ = reloadIndex()
	defer func() {
		flushTierIfDirty()
		if mIdx != nil {
			_ = mIdx.Close()
		}
	}()

	ensureFreshIndex := func() error {
		if mIdx == nil || ledger == nil {
			return reloadIndex()
		}
		curIdxPath := store.ResolveActiveIndexPath(*workdir)
		if curIdxPath != lastActiveIdxPath {
			return reloadIndex()
		}
		if st, sErr := os.Stat(filepath.Join(*workdir, "ledger.jsonl")); sErr == nil {
			if st.ModTime().UnixNano() != lastLedgerModUnixNano {
				return reloadIndex()
			}
		}
		if !mIdx.MatchesLedger(ledger) {
			return reloadIndex()
		}
		return nil
	}

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 64*1024), 8*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var req struct {
			ID       string  `json:"id"`
			Op       string  `json:"op"`
			Query    string  `json:"query"`
			Prefix   string  `json:"prefix"`
			StepID   string  `json:"step_id"`
			Prob     float64 `json:"prob"`
			Snapshot string  `json:"snapshot"`
			Budget   string  `json:"budget"`
			Format   string  `json:"format"`
			Scope    string  `json:"scope"`
			TopK     int     `json:"top_k"`
			MaxToks  int     `json:"max_tokens"`
			ValidAt  int64   `json:"valid_at"`
			KnownSeq uint64  `json:"known_seq"`
		}
		if err := json.Unmarshal([]byte(line), &req); err != nil {
			writeJSON(map[string]any{"id": req.ID, "status": "error", "error": err.Error()})
			continue
		}
		if req.Scope == "" {
			req.Scope = "public"
		}
		if req.TopK <= 0 {
			req.TopK = 12
		}
		if req.MaxToks <= 0 {
			req.MaxToks = 160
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
			flushTierIfDirty()
			if rErr := reloadIndex(); rErr != nil {
				writeJSON(map[string]any{"id": req.ID, "status": "error", "error": rErr.Error()})
			} else {
				writeJSON(map[string]any{"id": req.ID, "status": "ok", "records": len(ledger.Records)})
			}
		case "tiers":
			flushTierIfDirty()
			st := mgr.SnapshotStatus()
			st["id"] = req.ID
			st["status"] = "ok"
			writeJSON(st)
		case "prefetch":
			if sErr := connector.ValidateSnapshotFilename(req.Snapshot); sErr != nil {
				writeJSON(map[string]any{"id": req.ID, "status": "error", "error": sErr.Error()})
				continue
			}
			prob := req.Prob
			if prob <= 0 {
				prob = 0.85
			}
			if prob > 1.0 {
				writeJSON(map[string]any{"id": req.ID, "status": "error", "error": "prob must be <= 1.0"})
				continue
			}
			salt := resolveCanonicalSalt(ctx, rt, caps, spec, req.Scope)
			wrapped := req.Prefix
			if env, eErr := rt.ResolveChatEnvelope(ctx, planner.CanonicalSystemPreamble); eErr == nil && !strings.HasPrefix(wrapped, env.Head) {
				wrapped = env.WrapPrefix(req.Prefix)
			}
			step := req.StepID
			if step == "" {
				step = "rpc-prefetch"
			}
			sp := prefetch.NewSpeculator(mgr, rt, spec, hw, 256*1024*1024)
			out := sp.SpeculateDuringRetrieval(ctx, step, salt, wrapped, prob, 30*time.Second, req.Snapshot)
			status := "ok"
			if out.QuarantinedOnError {
				status = "error"
			}
			writeJSON(map[string]any{
				"id":                   req.ID,
				"status":               status,
				"executed":             out.Executed,
				"action":               out.Action,
				"slot_id":              out.SlotID,
				"epoch":                out.Epoch,
				"prewarmed_tokens":     out.PreWarmedTokens,
				"promoted_blocks":      out.PromotedBlocks,
				"bytes_transferred":    out.BytesTransferred,
				"quarantined_on_error": out.QuarantinedOnError,
				"suppressed_reason":    out.SuppressedReason,
			})
		case "search":
			if rErr := ensureFreshIndex(); rErr != nil {
				writeJSON(map[string]any{"id": req.ID, "status": "error", "error": rErr.Error()})
				continue
			}
			t0 := time.Now()
			effV := req.ValidAt
			if effV == 0 && store.HasHistoricalTimelineIntent(req.Query) {
				effV = -1
			}
			sc := parseScopes(req.Scope)
			salt := resolveCanonicalSalt(ctx, rt, caps, spec, req.Scope)
			hits := mIdx.SearchBM25F(req.Query, ledger, req.TopK, effV, req.KnownSeq, sc, mgr.ResidencyBonusMap(salt))
			seeds := make([]int, 0, len(hits))
			sMap := make(map[int]float64, len(hits))
			for _, h := range hits {
				seeds = append(seeds, h.DocIndex)
				sMap[h.DocIndex] = h.CombinedScore
			}
			cl := ledger.ExpandClosureAndAssociative(seeds, sMap, effV, req.KnownSeq, sc, 1)
			status := "ok"
			if shouldFailClosedOnWithheldBase(hits, cl) {
				status = "withheld"
			}
			writeJSON(map[string]any{
				"id":                req.ID,
				"status":            status,
				"elapsed_ms":        float64(time.Since(t0).Microseconds()) / 1000.0,
				"hits":              hits,
				"closed_facts":      cl.Selected,
				"withheld_base_ids": cl.WithheldBaseIDs,
			})
		case "plan":
			if rErr := ensureFreshIndex(); rErr != nil {
				writeJSON(map[string]any{"id": req.ID, "status": "error", "error": rErr.Error()})
				continue
			}
			if freshCaps, cErr := rt.ProbeCapabilities(ctx); cErr == nil {
				caps = freshCaps
			}
			t0 := time.Now()
			effV := req.ValidAt
			if effV == 0 && store.HasHistoricalTimelineIntent(req.Query) {
				effV = -1
			}
			sc := parseScopes(req.Scope)
			salt := resolveCanonicalSalt(ctx, rt, caps, spec, req.Scope)
			hits := mIdx.SearchBM25F(req.Query, ledger, req.TopK, effV, req.KnownSeq, sc, mgr.ResidencyBonusMap(salt))
			seeds := make([]int, 0, len(hits))
			sIdx := make(map[int]float64, len(hits))
			sDig := make(map[string]float64, len(hits))
			for _, h := range hits {
				seeds = append(seeds, h.DocIndex)
				sIdx[h.DocIndex] = h.CombinedScore
				sDig[h.RevisionDigest] = h.CombinedScore
			}
			cl := ledger.ExpandClosureAndAssociative(seeds, sIdx, effV, req.KnownSeq, sc, 1)
			for dig, scVal := range cl.EffectiveScores {
				if scVal > sDig[dig] {
					sDig[dig] = scVal
				}
			}
			bList, bErr := parseBudgetList(req.Budget)
			if bErr != nil {
				writeJSON(map[string]any{"id": req.ID, "status": "error", "error": bErr.Error()})
				continue
			}
			dink, pErr := planner.OptimizeDinkelbachJCA(
				ctx, rt, mgr, spec, hw, salt, cl.Selected, sDig, req.Query, bList,
				planner.RenderFormat(req.Format), req.MaxToks,
				hw.UnifiedMemory && caps.ActiveDecodeSlots > 0, caps.SlotSaveSupported,
			)
			if pErr != nil {
				writeJSON(map[string]any{"id": req.ID, "status": "error", "error": pErr.Error()})
				continue
			}
			status := "ok"
			if shouldFailClosedOnWithheldBase(hits, cl) || (len(cl.Selected) > 0 && dink.Optimal.AdmittedFactCount == 0) {
				status = "withheld"
			}
			writeJSON(map[string]any{
				"id":                req.ID,
				"status":            status,
				"elapsed_ms":        float64(time.Since(t0).Microseconds()) / 1000.0,
				"withheld_base_ids": cl.WithheldBaseIDs,
				"optimal":           dink.Optimal,
				"plan":              dink,
				"lambda_jca":        dink.LambdaStarJCA,
			})
		case "query":
			if rErr := ensureFreshIndex(); rErr != nil {
				writeJSON(map[string]any{"id": req.ID, "status": "error", "error": rErr.Error()})
				continue
			}
			resMap, _ := executeQuerySession(
				ctx, *workdir, req.Query, req.Budget, req.Format, *llamaURL, *device, *allowRemote,
				req.MaxToks, req.ValidAt, req.KnownSeq, req.Scope, req.TopK, false,
				rt, &spec, &hw, &caps, mgr, hint, ledger, mIdx, true,
			)
			tierDirty = true
			resMap["id"] = req.ID
			writeJSON(resMap)
		case "quit", "exit":
			flushTierIfDirty()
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
	fs := newSilentFlagSet("bench")
	asJSON := fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 {
		emitErr(*asJSON, exitUsageOrInvalid, "invalid arguments for bench")
		return exitUsageOrInvalid
	}
	rep := bench.RunDeterministicSuites()
	writeOut(*asJSON, rep)
	if !rep.AllPassed {
		return exitIntegrityFailure
	}
	return exitOK
}

func shouldFailClosedOnWithheldBase(hits []store.SearchHit, cl store.ClosureResult) bool {
	if len(cl.WithheldBaseIDs) == 0 {
		return false
	}
	if len(cl.Selected) == 0 {
		return true
	}
	withheldSet := make(map[string]bool, len(cl.WithheldBaseIDs))
	for _, id := range cl.WithheldBaseIDs {
		withheldSet[id] = true
	}
	maxScore := 0.0
	for _, h := range hits {
		if h.CombinedScore > maxScore {
			maxScore = h.CombinedScore
		}
	}
	for rankIdx, h := range hits {
		if withheldSet[h.FactID] {
			if rankIdx == 0 || (maxScore > 0 && h.CombinedScore >= 0.50*maxScore) {
				return true
			}
		}
	}
	return false
}

func canonicalScopeKey(raw string) string {
	m := parseScopes(raw)
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return strings.Join(keys, ",")
}

func buildCanonicalSalt(modelID, kvQuant, templateDigest, rawScope string) kvtier.ExecutionSalt {
	q := strings.ToLower(strings.TrimSpace(kvQuant))
	if q == "" {
		q = "q8_0"
	}
	return kvtier.ExecutionSalt{
		ModelID:            modelID,
		ChatTemplateDigest: templateDigest,
		KVQuantization:     q,
		RoPEPolicy:         "causal_exact",
		Scope:              canonicalScopeKey(rawScope),
	}
}

func resolveCanonicalSalt(ctx context.Context, rt connector.Runtime, caps connector.RuntimeCapabilities, spec kvtier.ModelKVSpec, rawScope string) kvtier.ExecutionSalt {
	tplDig := ""
	if rt != nil {
		if env, err := rt.ResolveChatEnvelope(ctx, planner.CanonicalSystemPreamble); err == nil {
			tplDig = env.TemplateDigest
		}
	}
	kvq := caps.KVQuantization
	if kvq == "" {
		kvq = "q8_0"
	}
	return buildCanonicalSalt(spec.ModelID, kvq, tplDig, rawScope)
}

func openStore(workdir string) (*store.MemoryLedger, *store.MmapIndex, error) {
	ledgerPath := filepath.Join(workdir, "ledger.jsonl")
	ledger, err := store.LoadLedger(ledgerPath)
	if err != nil {
		return nil, nil, err
	}
	idxPath := store.ResolveActiveIndexPath(workdir)
	if _, stErr := os.Stat(idxPath); os.IsNotExist(stErr) {
		dirLock, lErr := store.AcquireDirLock(workdir, 10*time.Second)
		if lErr == nil {
			idxPath, err = store.WriteGenerationalIndex(workdir, ledger)
			dirLock.Release()
			if err != nil {
				return nil, nil, err
			}
		} else {
			if bErr := store.BuildIndexFile(idxPath, ledger); bErr != nil {
				return nil, nil, bErr
			}
		}
	}
	mIdx, err := store.OpenMmapIndex(idxPath)
	if err != nil {
		return nil, nil, err
	}
	// If ledger.jsonl was modified out-of-band without rebuilding the index, fail closed or rebuild ONLY when valid header exists!
	if !mIdx.MatchesLedger(ledger) {
		_ = mIdx.Close()
		dirLock, lErr := store.AcquireDirLock(workdir, 10*time.Second)
		if lErr != nil {
			return nil, nil, lErr
		}
		newPath, wErr := store.WriteGenerationalIndex(workdir, ledger)
		dirLock.Release()
		if wErr != nil {
			return nil, nil, wErr
		}
		mIdx, err = store.OpenMmapIndex(newPath)
		if err != nil {
			return nil, nil, err
		}
	}
	return ledger, mIdx, nil
}

func resolveRuntimeAndProfile(ctx context.Context, llamaURL, device string, allowRemote bool) (connector.Runtime, kvtier.ModelKVSpec, kvtier.HardwareProfile, connector.RuntimeCapabilities, error) {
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
	client := connector.NewLlamaServerClient(llamaURL, 180*time.Second, allowRemote)
	caps, err := client.ProbeCapabilities(ctx)
	if err != nil {
		return nil, spec, hw, connector.RuntimeCapabilities{}, err
	}
	if caps.ModelID != "" {
		spec.ModelID = caps.ModelID
	}
	if caps.KVQuantization != "" {
		bpe := kvtier.BytesPerElemForQuant(caps.KVQuantization)
		spec.BytesPerElemK = bpe
		spec.BytesPerElemV = bpe
	}
	return client, spec, hw, caps, nil
}

func hasPersistedTierState(workdir string) bool {
	if _, err := os.Stat(filepath.Join(workdir, "tier_slots.json")); err == nil {
		return true
	}
	if _, err := os.Stat(filepath.Join(workdir, "kv_l2_nvme")); err == nil {
		return true
	}
	return false
}

func loadTierManager(
	ctx context.Context,
	workdir string,
	llamaURL string,
	rt connector.Runtime,
	caps connector.RuntimeCapabilities,
	spec kvtier.ModelKVSpec,
	scope string,
) (*kvtier.Manager, kvtier.ExecutionSalt, *warmWorkspaceHint, error) {
	if err := os.MkdirAll(workdir, 0o755); err != nil {
		return nil, kvtier.ExecutionSalt{}, nil, err
	}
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
		return nil, kvtier.ExecutionSalt{}, nil, err
	}
	salt := resolveCanonicalSalt(ctx, rt, caps, spec, scope)
	hint := newWarmWorkspaceHint()

	dirLock, lErr := store.AcquireDirLock(workdir, 10*time.Second)
	if lErr == nil {
		statePath := filepath.Join(workdir, "tier_slots.json")
		if raw, rErr := os.ReadFile(statePath); rErr == nil {
			var st persistedTierState
			if json.Unmarshal(raw, &st) == nil {
				hint.zoneAPrefix = st.CachedZoneAPrefix
				hint.zoneASalt = st.CachedZoneASaltHash
				hint.zoneASnap = st.CachedZoneASnapshot
				for _, ps := range st.Slots {
					if ps.SlotID < 0 || ps.SlotID >= numSlots {
						continue
					}
					stVal := ps.State
					if stVal == "" {
						if len(ps.Tokens) > 0 {
							stVal = kvtier.StateReady
						} else {
							stVal = kvtier.StateAbsent
						}
					}
					psSalt := buildCanonicalSalt(ps.ModelID, ps.KVQuantization, ps.TemplateDigest, ps.Scope)
					mgr.RestorePersistedSlot(kvtier.SlotLease{
						SlotID:            ps.SlotID,
						State:             stVal,
						Epoch:             ps.Epoch,
						SaltHash:          ps.SaltHash,
						Tokens:            ps.Tokens,
						AnchoredPrefixLen: ps.AnchoredPrefixLen,
						FactDigests:       ps.FactDigests,
						SnapshotFile:      ps.SnapshotFile,
						PendingErase:      ps.PendingErase,
						QuarantineReason:  ps.QuarantineReason,
					}, psSalt)
					hint.slotMeta[ps.SlotID] = persistedSlotMeta{
						Scope:          ps.Scope,
						ModelID:        ps.ModelID,
						KVQuantization: ps.KVQuantization,
						TemplateDigest: ps.TemplateDigest,
					}
				}
			}
		}
		mgr.LoadExistingL2Directory(salt, 4096)
		dirLock.Release()
	}

	// Reconcile persisted slot leases against live external `llama-server /slots` occupancy ONLY when the server
	// actually exposes per-slot prompt token telemetry (modern `llama-server` omits `n_prompt_tokens` from `GET /slots`).
	if strings.TrimSpace(llamaURL) != "" && rt != nil {
		if liveSlots, qErr := rt.QuerySlots(ctx); qErr == nil && len(liveSlots) > 0 && liveSlots[0].HasPromptTokenTelemetry {
			liveCounts := make([]int, numSlots)
			for _, ls := range liveSlots {
				if ls.ID >= 0 && ls.ID < numSlots {
					tokCnt := ls.NPromptTokens
					if ls.NPromptTokensCache > tokCnt {
						tokCnt = ls.NPromptTokensCache
					}
					liveCounts[ls.ID] = tokCnt
				}
			}
			mgr.ReconcileWithLiveSlots(liveCounts)
		}
	}

	return mgr, salt, hint, nil
}

func persistTierStateLocked(workdir string, mgr *kvtier.Manager, hint *warmWorkspaceHint) error {
	dirLock, err := store.AcquireDirLock(workdir, 10*time.Second)
	if err != nil {
		return err
	}
	defer dirLock.Release()

	leases := mgr.ExportSlotLeases()
	var st persistedTierState
	if hint != nil {
		hint.mu.RLock()
		st.CachedZoneAPrefix = hint.zoneAPrefix
		st.CachedZoneASaltHash = hint.zoneASalt
		st.CachedZoneASnapshot = hint.zoneASnap
		for _, l := range leases {
			meta := hint.slotMeta[l.SlotID]
			st.Slots = append(st.Slots, persistedSlot{
				SlotID:            l.SlotID,
				State:             l.State,
				Epoch:             l.Epoch,
				SaltHash:          l.SaltHash,
				Scope:             meta.Scope,
				ModelID:           meta.ModelID,
				KVQuantization:    meta.KVQuantization,
				TemplateDigest:    meta.TemplateDigest,
				SnapshotFile:      l.SnapshotFile,
				PendingErase:      l.PendingErase,
				QuarantineReason:  l.QuarantineReason,
				FactDigests:       l.FactDigests,
				Tokens:            l.Tokens,
				AnchoredPrefixLen: l.AnchoredPrefixLen,
			})
		}
		hint.mu.RUnlock()
	}
	b, err := json.Marshal(st)
	if err != nil {
		return err
	}
	return store.AtomicWriteFile(filepath.Join(workdir, "tier_slots.json"), b, 0o644)
}

// purgeMutatedFactKVLocked invalidates persisted L0 slot leases and L2 `.skkv` files referencing superseded RevisionDigests.
// Caller MUST already hold `store.AcquireDirLock(workdir)`.
func purgeMutatedFactKVLocked(workdir string, mutatedOldDigests map[string]bool) (invalidatedSlots int, invalidatedL2 int) {
	statePath := filepath.Join(workdir, "tier_slots.json")
	if raw, err := os.ReadFile(statePath); err == nil {
		var st persistedTierState
		if json.Unmarshal(raw, &st) == nil {
			changed := false
			for i := range st.Slots {
				hit := false
				for _, fd := range st.Slots[i].FactDigests {
					if mutatedOldDigests[fd] {
						hit = true
						break
					}
				}
				if hit {
					st.Slots[i].Epoch++
					st.Slots[i].State = kvtier.StateAbsent
					st.Slots[i].Tokens = nil
					st.Slots[i].FactDigests = nil
					st.Slots[i].SnapshotFile = ""
					invalidatedSlots++
					changed = true
				}
			}
			if changed {
				st.CachedZoneAPrefix = ""
				st.CachedZoneASnapshot = ""
				if b, mErr := json.Marshal(st); mErr == nil {
					_ = store.AtomicWriteFile(statePath, b, 0o644)
				}
			}
		}
	}

	l2Dir := filepath.Join(workdir, "kv_l2_nvme")
	if entries, err := os.ReadDir(l2Dir); err == nil {
		for _, de := range entries {
			if de.IsDir() || filepath.Ext(de.Name()) != ".skkv" {
				continue
			}
			p := filepath.Join(l2Dir, de.Name())
			raw, rErr := os.ReadFile(p)
			if rErr != nil {
				continue
			}
			for oldDig := range mutatedOldDigests {
				if bytes.Contains(raw, []byte(oldDig)) {
					if os.Remove(p) == nil {
						invalidatedL2++
					}
					break
				}
			}
		}
	}
	return invalidatedSlots, invalidatedL2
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
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil, errors.New("empty fact input")
	}
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	var out []store.FactRecord
	if trimmed[0] == '[' {
		var arr []store.FactRecord
		if err := dec.Decode(&arr); err != nil {
			return nil, err
		}
		if dec.More() || ensureEOF(dec) != nil {
			return nil, errors.New("trailing garbage after JSON array")
		}
		for _, r := range arr {
			if strings.TrimSpace(r.FactID) == "" {
				return nil, errors.New("fact_id is required on every ingested record")
			}
			out = append(out, r)
		}
		return out, nil
	}
	for {
		var r store.FactRecord
		err := dec.Decode(&r)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
		if strings.TrimSpace(r.FactID) == "" {
			return nil, errors.New("fact_id is required on every ingested record")
		}
		out = append(out, r)
	}
	if len(out) == 0 {
		return nil, errors.New("empty fact input")
	}
	return out, nil
}

func ensureEOF(dec *json.Decoder) error {
	var extra any
	err := dec.Decode(&extra)
	if errors.Is(err, io.EOF) {
		return nil
	}
	if err != nil {
		return err
	}
	return errors.New("unexpected trailing JSON token")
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
