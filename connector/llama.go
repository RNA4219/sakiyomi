package connector

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

// SlotStatus represents live telemetry for one inference server slot (`GET /slots`).
type SlotStatus struct {
	ID                     int  `json:"id"`
	NCtx                   int  `json:"n_ctx"`
	IsProcessing           bool `json:"is_processing"`
	NPromptTokens          int  `json:"n_prompt_tokens"`
	NPromptTokensProcessed int  `json:"n_prompt_tokens_processed"`
	NPromptTokensCache     int  `json:"n_prompt_tokens_cache"`
}

// RuntimeCapabilities summarizes dynamically probed capabilities of a target inference endpoint.
type RuntimeCapabilities struct {
	Endpoint          string `json:"endpoint"`
	ModelID           string `json:"model_id"`
	TotalSlots        int    `json:"total_slots"`
	ContextLength     int    `json:"context_length"`
	ActiveDecodeSlots int    `json:"active_decode_slots"`
	SlotSaveSupported bool   `json:"slot_save_supported"`
	BuildInfo         string `json:"build_info,omitempty"`
}

// CompletionRequest specifies a slot-pinned, prefix-cached generation call.
type CompletionRequest struct {
	Prompt      string  `json:"prompt"`
	System      string  `json:"system,omitempty"`
	SlotID      int     `json:"slot_id"`
	MaxTokens   int     `json:"max_tokens"`
	Temperature float64 `json:"temperature"`
	CachePrompt bool    `json:"cache_prompt"`
}

// CompletionResult captures generated text plus ground-truth separated token & latency timings.
type CompletionResult struct {
	Content         string  `json:"content"`
	SlotID          int     `json:"slot_id"`
	TotalPromptToks int     `json:"total_prompt_tokens"` // T_total = T_reuse + T_new
	ReusedKVTooks   int     `json:"reused_kv_tokens"`    // T_reuse (`timings.cache_n`)
	NewPrefillToks  int     `json:"new_prefill_tokens"`  // T_new (`timings.prompt_n`)
	DecodedToks     int     `json:"decoded_tokens"`      // T_decode (`timings.predicted_n`)
	TTFTMs          float64 `json:"ttft_ms"`             // Prefill / first-token ms
	DecodeMs        float64 `json:"decode_ms"`           // Post-first-token decode ms
	TPOTMs          float64 `json:"tpot_ms"`             // Time per output token ms
	WallMs          float64 `json:"wall_ms"`
}

// Runtime defines the inference & exact tokenization contract shared by live HTTP servers and offline tests.
type Runtime interface {
	ProbeCapabilities(ctx context.Context) (RuntimeCapabilities, error)
	Tokenize(ctx context.Context, text string, addSpecial bool) ([]int32, error)
	QuerySlots(ctx context.Context) ([]SlotStatus, error)
	SaveSlotKV(ctx context.Context, slotID int, filename string) error
	RestoreSlotKV(ctx context.Context, slotID int, filename string) error
	EraseSlotKV(ctx context.Context, slotID int) error
	PreWarmSlot(ctx context.Context, slotID int, prompt string) (CompletionResult, error)
	CompleteWithSlot(ctx context.Context, req CompletionRequest) (CompletionResult, error)
}

// LlamaServerClient connects to a live `llama-server` HTTP instance without modifying server flags or ports.
type LlamaServerClient struct {
	BaseURL     string
	AllowRemote bool
	HTTPClient  *http.Client

	mu                sync.Mutex
	slotSaveKnown     bool
	slotSaveSupported bool
	cachedModelID     string
	tokenCache        map[string][]int32
	tokenCacheOrder   []string
}

// ValidateEndpointURL enforces loopback-only inference endpoints by default to prevent SSRF or prompt exfiltration.
func ValidateEndpointURL(rawURL string, allowRemote bool) error {
	u, err := url.Parse(strings.TrimSpace(rawURL))
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return fmt.Errorf("connector: invalid --llama-url %q (must be http:// or https://)", rawURL)
	}
	if allowRemote {
		return nil
	}
	host := strings.ToLower(u.Hostname())
	if host == "localhost" {
		return nil
	}
	ip := net.ParseIP(host)
	if ip != nil && ip.IsLoopback() {
		return nil
	}
	return fmt.Errorf("connector: non-loopback --llama-url host %q blocked by SSRF guard (pass --allow-remote-llama to authorize)", host)
}

// ValidateSnapshotFilename rejects path traversal or directory separators in --slot-save-path filenames.
func ValidateSnapshotFilename(name string) error {
	if name == "" {
		return nil
	}
	if strings.Contains(name, "..") || strings.ContainsAny(name, `/\:`) {
		return fmt.Errorf("connector: unsafe snapshot filename %q rejected", name)
	}
	return nil
}

// NewLlamaServerClient creates a client for `llama-server` enforcing loopback redirect SSRF checks by default.
func NewLlamaServerClient(baseURL string, timeout time.Duration, allowRemote ...bool) *LlamaServerClient {
	if timeout <= 0 {
		timeout = 180 * time.Second
	}
	remoteOK := len(allowRemote) > 0 && allowRemote[0]
	c := &LlamaServerClient{
		BaseURL:     strings.TrimRight(baseURL, "/"),
		AllowRemote: remoteOK,
		tokenCache:  make(map[string][]int32, 512),
	}
	c.HTTPClient = &http.Client{
		Timeout: timeout,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 5 {
				return errors.New("connector: too many HTTP redirects")
			}
			return ValidateEndpointURL(req.URL.String(), c.AllowRemote)
		},
	}
	return c
}

// ProbeCapabilities queries `/props` and `/slots` non-destructively.
func (c *LlamaServerClient) ProbeCapabilities(ctx context.Context) (RuntimeCapabilities, error) {
	var props struct {
		TotalSlots   int    `json:"total_slots"`
		ModelAlias   string `json:"model_alias"`
		ModelPath    string `json:"model_path"`
		SlotSavePath string `json:"slot_save_path"`
		BuildInfo    string `json:"build_info"`
	}
	if err := c.getJSON(ctx, "/props", &props); err != nil {
		return RuntimeCapabilities{}, err
	}
	slots, err := c.QuerySlots(ctx)
	if err != nil {
		return RuntimeCapabilities{}, err
	}
	modelID := props.ModelAlias
	if modelID == "" {
		modelID = props.ModelPath
	}
	nCtx := 0
	active := 0
	for _, s := range slots {
		if s.NCtx > nCtx {
			nCtx = s.NCtx
		}
		if s.IsProcessing {
			active++
		}
	}
	totalSlots := props.TotalSlots
	if totalSlots <= 0 {
		totalSlots = len(slots)
	}

	c.mu.Lock()
	if modelID != "" {
		c.cachedModelID = modelID
	}
	saveOK := props.SlotSavePath != ""
	if c.slotSaveKnown {
		saveOK = c.slotSaveSupported
	} else if !saveOK {
		// Modern llama-server omits slot_save_path from GET /props even when enabled;
		// allow optimistic first restore/save probe until a 501 response proves unsupported.
		saveOK = true
	}
	c.mu.Unlock()

	return RuntimeCapabilities{
		Endpoint:          c.BaseURL,
		ModelID:           modelID,
		TotalSlots:        totalSlots,
		ContextLength:     nCtx,
		ActiveDecodeSlots: active,
		SlotSaveSupported: saveOK,
		BuildInfo:         props.BuildInfo,
	}, nil
}

// Tokenize calls `POST /tokenize` on `llama-server` with an in-memory bounded exact-match cache.
func (c *LlamaServerClient) Tokenize(ctx context.Context, text string, addSpecial bool) ([]int32, error) {
	cacheKey := "0:" + text
	if addSpecial {
		cacheKey = "1:" + text
	}
	c.mu.Lock()
	if c.tokenCache != nil {
		if hit, ok := c.tokenCache[cacheKey]; ok {
			cp := make([]int32, len(hit))
			copy(cp, hit)
			c.mu.Unlock()
			return cp, nil
		}
	}
	c.mu.Unlock()

	payload := map[string]any{
		"content":     text,
		"add_special": addSpecial,
	}
	var resp struct {
		Tokens []int32 `json:"tokens"`
	}
	if err := c.postJSON(ctx, "/tokenize", payload, &resp); err != nil {
		return nil, err
	}

	c.mu.Lock()
	if c.tokenCache == nil {
		c.tokenCache = make(map[string][]int32, 512)
	}
	if _, exists := c.tokenCache[cacheKey]; !exists {
		for len(c.tokenCache) >= 4096 && len(c.tokenCacheOrder) > 0 {
			evKey := c.tokenCacheOrder[0]
			c.tokenCacheOrder = c.tokenCacheOrder[1:]
			delete(c.tokenCache, evKey)
		}
		c.tokenCacheOrder = append(c.tokenCacheOrder, cacheKey)
	}
	stored := make([]int32, len(resp.Tokens))
	copy(stored, resp.Tokens)
	c.tokenCache[cacheKey] = stored
	c.mu.Unlock()

	return resp.Tokens, nil
}

// QuerySlots calls `GET /slots` for live per-slot KV occupancy and processing state.
func (c *LlamaServerClient) QuerySlots(ctx context.Context) ([]SlotStatus, error) {
	var slots []SlotStatus
	if err := c.getJSON(ctx, "/slots", &slots); err != nil {
		return nil, err
	}
	return slots, nil
}

// SaveSlotKV triggers `POST /slots/{id}?action=save` when `--slot-save-path` is enabled on the server.
func (c *LlamaServerClient) SaveSlotKV(ctx context.Context, slotID int, filename string) error {
	path := fmt.Sprintf("/slots/%d?action=save", slotID)
	err := c.postJSON(ctx, path, map[string]any{"filename": filename}, nil)
	c.recordSlotSaveProbe(err)
	return err
}

// RestoreSlotKV triggers `POST /slots/{id}?action=restore` when `--slot-save-path` is enabled on the server.
func (c *LlamaServerClient) RestoreSlotKV(ctx context.Context, slotID int, filename string) error {
	path := fmt.Sprintf("/slots/%d?action=restore", slotID)
	err := c.postJSON(ctx, path, map[string]any{"filename": filename}, nil)
	c.recordSlotSaveProbe(err)
	return err
}

// EraseSlotKV triggers `POST /slots/{id}?action=erase` to clear a slot's KV cache.
func (c *LlamaServerClient) EraseSlotKV(ctx context.Context, slotID int) error {
	path := fmt.Sprintf("/slots/%d?action=erase", slotID)
	err := c.postJSON(ctx, path, map[string]any{}, nil)
	c.recordSlotSaveProbe(err)
	return err
}

func (c *LlamaServerClient) recordSlotSaveProbe(err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err == nil {
		c.slotSaveKnown = true
		c.slotSaveSupported = true
	} else if strings.Contains(err.Error(), "status 501") || strings.Contains(err.Error(), "not_supported_error") {
		c.slotSaveKnown = true
		c.slotSaveSupported = false
	}
}

// PreWarmSlot populates KV state on an idle GPU slot using `n_predict: 0` and `cache_prompt: true`.
func (c *LlamaServerClient) PreWarmSlot(ctx context.Context, slotID int, prompt string) (CompletionResult, error) {
	t0 := time.Now()
	body := map[string]any{
		"prompt":       prompt,
		"id_slot":      slotID,
		"n_predict":    0,
		"temperature":  0.0,
		"cache_prompt": true,
		"stream":       false,
	}
	var resp struct {
		IdSlot  int `json:"id_slot"`
		Timings struct {
			CacheN      int     `json:"cache_n"`
			PromptN     int     `json:"prompt_n"`
			PromptMs    float64 `json:"prompt_ms"`
			PredictedN  int     `json:"predicted_n"`
			PredictedMs float64 `json:"predicted_ms"`
		} `json:"timings"`
	}
	if err := c.postJSON(ctx, "/completion", body, &resp); err != nil {
		return CompletionResult{}, err
	}
	wall := float64(time.Since(t0).Microseconds()) / 1000.0
	return CompletionResult{
		SlotID:          slotID,
		TotalPromptToks: resp.Timings.CacheN + resp.Timings.PromptN,
		ReusedKVTooks:   resp.Timings.CacheN,
		NewPrefillToks:  resp.Timings.PromptN,
		TTFTMs:          resp.Timings.PromptMs,
		WallMs:          wall,
	}, nil
}

// CompleteWithSlot executes chat completion pinned to `req.SlotID` with `enable_thinking: false` and separated timings.
func (c *LlamaServerClient) CompleteWithSlot(ctx context.Context, req CompletionRequest) (CompletionResult, error) {
	t0 := time.Now()
	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = 160
	}
	var msgs []map[string]string
	if req.System != "" {
		msgs = append(msgs, map[string]string{"role": "system", "content": req.System})
	}
	msgs = append(msgs, map[string]string{"role": "user", "content": req.Prompt})

	c.mu.Lock()
	model := c.cachedModelID
	c.mu.Unlock()

	body := map[string]any{
		"messages":             msgs,
		"max_tokens":           maxTok,
		"temperature":          req.Temperature,
		"cache_prompt":         req.CachePrompt,
		"stream":               false,
		"chat_template_kwargs": map[string]any{"enable_thinking": false},
	}
	if model != "" {
		body["model"] = model
	}
	if req.SlotID >= 0 {
		body["id_slot"] = req.SlotID
	}

	var resp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
		Timings struct {
			CacheN      int     `json:"cache_n"`
			PromptN     int     `json:"prompt_n"`
			PromptMs    float64 `json:"prompt_ms"`
			PredictedN  int     `json:"predicted_n"`
			PredictedMs float64 `json:"predicted_ms"`
		} `json:"timings"`
	}
	if err := c.postJSON(ctx, "/v1/chat/completions", body, &resp); err != nil {
		return CompletionResult{}, err
	}
	wall := float64(time.Since(t0).Microseconds()) / 1000.0
	content := ""
	if len(resp.Choices) > 0 {
		content = strings.TrimSpace(resp.Choices[0].Message.Content)
	}
	reused := resp.Timings.CacheN
	newPrefill := resp.Timings.PromptN
	totalPrompt := reused + newPrefill
	if totalPrompt == 0 && resp.Usage.PromptTokens > 0 {
		totalPrompt = resp.Usage.PromptTokens
		newPrefill = totalPrompt
	}
	decoded := resp.Timings.PredictedN
	if decoded == 0 {
		decoded = resp.Usage.CompletionTokens
	}
	tpot := 0.0
	if decoded > 0 && resp.Timings.PredictedMs > 0 {
		tpot = resp.Timings.PredictedMs / float64(decoded)
	}
	ttft := resp.Timings.PromptMs
	if ttft <= 0 && wall > resp.Timings.PredictedMs {
		ttft = wall - resp.Timings.PredictedMs
	}
	return CompletionResult{
		Content:         content,
		SlotID:          req.SlotID,
		TotalPromptToks: totalPrompt,
		ReusedKVTooks:   reused,
		NewPrefillToks:  newPrefill,
		DecodedToks:     decoded,
		TTFTMs:          ttft,
		DecodeMs:        resp.Timings.PredictedMs,
		TPOTMs:          tpot,
		WallMs:          wall,
	}, nil
}

func (c *LlamaServerClient) getJSON(ctx context.Context, path string, out any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.BaseURL+path, nil)
	if err != nil {
		return err
	}
	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("connector: GET %s returned status %d: %s", path, resp.StatusCode, string(raw))
	}
	if out != nil {
		return json.Unmarshal(raw, out)
	}
	return nil
}

func (c *LlamaServerClient) postJSON(ctx context.Context, path string, payload any, out any) error {
	b, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+path, bytes.NewReader(b))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("connector: POST %s returned status %d: %s", path, resp.StatusCode, string(raw))
	}
	if out != nil && len(raw) > 0 {
		return json.Unmarshal(raw, out)
	}
	return nil
}

// OfflineMockRuntime provides deterministic BPE-like byte/CJK tokenization and simulated multi-slot KV caching
// for CI, unit tests, and fault-injection harnesses without requiring an external GPU server.
type OfflineMockRuntime struct {
	mu                sync.Mutex
	NumSlots          int
	SlotSaveSupported bool
	ActiveDecodeSlots int
	FailNextRestore   bool
	SlotTokens        map[int][]int32
	SavedSnapshots    map[string][]int32
}

// NewOfflineMockRuntime creates a deterministic mock runtime with numSlots simulated VRAM slots.
func NewOfflineMockRuntime(numSlots int, slotSaveSupported bool) *OfflineMockRuntime {
	if numSlots <= 0 {
		numSlots = 4
	}
	return &OfflineMockRuntime{
		NumSlots:          numSlots,
		SlotSaveSupported: slotSaveSupported,
		SlotTokens:        make(map[int][]int32),
		SavedSnapshots:    make(map[string][]int32),
	}
}

func (m *OfflineMockRuntime) ProbeCapabilities(_ context.Context) (RuntimeCapabilities, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return RuntimeCapabilities{
		Endpoint:          "offline://mock-runtime",
		ModelID:           "mock-bpe-q8kv",
		TotalSlots:        m.NumSlots,
		ContextLength:     49152,
		ActiveDecodeSlots: m.ActiveDecodeSlots,
		SlotSaveSupported: m.SlotSaveSupported,
	}, nil
}

// Tokenize implements a realistic deterministic BPE-like merger that intentionally merges adjacent CJK/punctuation
// boundary pairs so BPE boundary-shift tests exercise real whole-string vs split-zone divergence!
func (m *OfflineMockRuntime) Tokenize(_ context.Context, text string, addSpecial bool) ([]int32, error) {
	var out []int32
	if addSpecial {
		out = append(out, 1) // BOS
	}
	runes := []rune(text)
	i := 0
	for i < len(runes) {
		// Merge common 2..4-char ASCII or CJK+delimiter pairs into a single merged BPE token ID,
		// reproducing real subword boundary merges across concatenated zones.
		if i+1 < len(runes) && canBPEMergePair(runes[i], runes[i+1]) {
			h := uint32(2166136261)
			end := i + 2
			if end < len(runes) && isASCIIWord(runes[i]) && isASCIIWord(runes[i+1]) && isASCIIWord(runes[end]) {
				end++
			}
			for k := i; k < end; k++ {
				h ^= uint32(runes[k])
				h *= 16777619
			}
			out = append(out, int32((h&0x3fffffff)+256))
			i = end
			continue
		}
		out = append(out, int32(runes[i])+16)
		i++
	}
	return out, nil
}

func isASCIIWord(r rune) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9')
}

func canBPEMergePair(a, b rune) bool {
	if isASCIIWord(a) && isASCIIWord(b) {
		return true
	}
	// Boundary merge case: trailing space/colon/newline followed by word/CJK rune merges in BPE vocabularies (e.g. " X" or ":\n").
	if (a == ' ' || a == ':' || a == '|') && (isASCIIWord(b) || utf8.RuneLen(b) >= 3) {
		return true
	}
	return utf8.RuneLen(a) >= 3 && utf8.RuneLen(b) >= 3
}

func (m *OfflineMockRuntime) QuerySlots(_ context.Context) ([]SlotStatus, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]SlotStatus, m.NumSlots)
	for i := 0; i < m.NumSlots; i++ {
		toks := m.SlotTokens[i]
		out[i] = SlotStatus{
			ID:                 i,
			NCtx:               49152,
			IsProcessing:       i < m.ActiveDecodeSlots,
			NPromptTokens:      len(toks),
			NPromptTokensCache: len(toks),
		}
	}
	return out, nil
}

func (m *OfflineMockRuntime) SaveSlotKV(_ context.Context, slotID int, filename string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.SlotSaveSupported {
		return errors.New("connector: POST /slots returned status 501: not_supported_error")
	}
	cp := append([]int32(nil), m.SlotTokens[slotID]...)
	m.SavedSnapshots[filename] = cp
	return nil
}

func (m *OfflineMockRuntime) RestoreSlotKV(_ context.Context, slotID int, filename string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.SlotSaveSupported {
		return errors.New("connector: POST /slots returned status 501: not_supported_error")
	}
	if m.FailNextRestore {
		m.FailNextRestore = false
		return errors.New("connector: injected short-read I/O error during slot restore")
	}
	snap, ok := m.SavedSnapshots[filename]
	if !ok {
		return fmt.Errorf("connector: snapshot %q not found", filename)
	}
	m.SlotTokens[slotID] = append([]int32(nil), snap...)
	return nil
}

func (m *OfflineMockRuntime) EraseSlotKV(_ context.Context, slotID int) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.SlotSaveSupported {
		return errors.New("connector: POST /slots returned status 501: not_supported_error")
	}
	delete(m.SlotTokens, slotID)
	return nil
}

func (m *OfflineMockRuntime) PreWarmSlot(ctx context.Context, slotID int, prompt string) (CompletionResult, error) {
	toks, err := m.Tokenize(ctx, prompt, true)
	if err != nil {
		return CompletionResult{}, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if slotID < 0 || slotID >= m.NumSlots {
		slotID = 0
	}
	prev := m.SlotTokens[slotID]
	lcp := lcpTokens(prev, toks)
	m.SlotTokens[slotID] = toks
	newTok := len(toks) - lcp
	return CompletionResult{
		SlotID:          slotID,
		TotalPromptToks: len(toks),
		ReusedKVTooks:   lcp,
		NewPrefillToks:  newTok,
		TTFTMs:          0.35 * float64(newTok),
		WallMs:          0.35 * float64(newTok),
	}, nil
}

func (m *OfflineMockRuntime) CompleteWithSlot(ctx context.Context, req CompletionRequest) (CompletionResult, error) {
	full := req.Prompt
	if req.System != "" {
		full = req.System + "\n" + req.Prompt
	}
	toks, err := m.Tokenize(ctx, full, true)
	if err != nil {
		return CompletionResult{}, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	slotID := req.SlotID
	if slotID < 0 || slotID >= m.NumSlots {
		slotID = 0
	}
	lcp := 0
	if req.CachePrompt {
		lcp = lcpTokens(m.SlotTokens[slotID], toks)
		m.SlotTokens[slotID] = toks
	}
	newTok := len(toks) - lcp
	decTok := 24
	if req.MaxTokens > 0 && req.MaxTokens < decTok {
		decTok = req.MaxTokens
	}
	ttft := 1.0 + 0.30*float64(newTok)
	decMs := float64(decTok) * (8.0 + 0.0012*float64(len(toks)))
	return CompletionResult{
		Content:         "OK",
		SlotID:          slotID,
		TotalPromptToks: len(toks),
		ReusedKVTooks:   lcp,
		NewPrefillToks:  newTok,
		DecodedToks:     decTok,
		TTFTMs:          ttft,
		DecodeMs:        decMs,
		TPOTMs:          decMs / float64(decTok),
		WallMs:          ttft + decMs,
	}, nil
}

func lcpTokens(a, b []int32) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}
