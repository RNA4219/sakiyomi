package connector

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

const maxHTTPBodyBytes = 32 << 20 // 32 MiB response body cap

var safeSnapshotRe = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)

// DefaultStopSequences terminates raw `/completion` decoding cleanly across ChatML (Qwen), DeepSeek, and Llama templates.
var DefaultStopSequences = []string{
	"<|im_end|>",
	"<|endoftext|>",
	"<｜end▁of▁sentence｜>",
	"</s>",
}

// SlotStatus represents live telemetry for one inference server slot (`GET /slots`).
type SlotStatus struct {
	ID                      int  `json:"id"`
	NCtx                    int  `json:"n_ctx"`
	IsProcessing            bool `json:"is_processing"`
	NPromptTokens           int  `json:"n_prompt_tokens"`
	NPromptTokensProcessed  int  `json:"n_prompt_tokens_processed"`
	NPromptTokensCache      int  `json:"n_prompt_tokens_cache"`
	HasPromptTokenTelemetry bool `json:"-"`
}

// RuntimeCapabilities summarizes dynamically probed capabilities of a target inference endpoint.
type RuntimeCapabilities struct {
	Endpoint          string `json:"endpoint"`
	ModelID           string `json:"model_id"`
	KVQuantization    string `json:"kv_quantization,omitempty"`
	TotalSlots        int    `json:"total_slots"`
	ContextLength     int    `json:"context_length"`
	ActiveDecodeSlots int    `json:"active_decode_slots"`
	SlotSaveSupported bool   `json:"slot_save_supported"`
	BuildInfo         string `json:"build_info,omitempty"`
}

// ChatEnvelope captures the exact server-rendered Jinja chat template head/tail around user content
// so `Tokenize`, `PreWarmSlotTokens`, `ComputeChainedBlockHashes`, and `CompleteWithSlot` operate in ONE identical token space.
type ChatEnvelope struct {
	Head           string `json:"head"`
	Tail           string `json:"tail"`
	TemplateDigest string `json:"template_digest"`
}

// WrapPrompt wraps userBody inside the chat template envelope (`Head + userBody + Tail`).
func (e ChatEnvelope) WrapPrompt(userBody string) string {
	return e.Head + userBody + e.Tail
}

// WrapPrefix wraps an immutable prefix (`Head + prefixBody`) without the assistant generation suffix,
// guaranteeing `Tokens(WrapPrefix(P))` is a bit-exact prefix of `Tokens(WrapPrompt(P + TailBody))` up to BPE boundary!
func (e ChatEnvelope) WrapPrefix(prefixBody string) string {
	return e.Head + prefixBody
}

// CompletionRequest specifies a slot-pinned, prefix-cached generation call.
type CompletionRequest struct {
	Prompt       string  `json:"prompt"`
	PromptTokens []int32 `json:"-"` // Optional pre-tokenized exact prompt tokens (eliminates server re-tokenize drift)
	System       string  `json:"system,omitempty"`
	SlotID       int     `json:"slot_id"`
	MaxTokens    int     `json:"max_tokens"`
	Temperature  float64 `json:"temperature"`
	CachePrompt  bool    `json:"cache_prompt"`
}

// CompletionResult captures generated text plus ground-truth separated token & latency timings.
type CompletionResult struct {
	Content         string  `json:"content"`
	SlotID          int     `json:"slot_id"`
	TotalPromptToks int     `json:"total_prompt_tokens"` // T_total = T_reuse + T_new
	ReusedKVTokens  int     `json:"reused_kv_tokens"`    // T_reuse (`timings.cache_n`)
	NewPrefillToks  int     `json:"new_prefill_tokens"`  // T_new (`timings.prompt_n`)
	DecodedToks     int     `json:"decoded_tokens"`      // T_decode (`timings.predicted_n`)
	TTFTMs          float64 `json:"ttft_ms"`             // Prefill / first-token ms
	DecodeMs        float64 `json:"decode_ms"`           // Post-first-token decode ms
	TPOTMs          float64 `json:"tpot_ms"`             // Time per output token ms
	WallMs          float64 `json:"wall_ms"`
}

// Runtime defines the unified inference, chat-template, and exact tokenization contract.
type Runtime interface {
	ProbeCapabilities(ctx context.Context) (RuntimeCapabilities, error)
	ResolveChatEnvelope(ctx context.Context, systemPrompt string) (ChatEnvelope, error)
	Tokenize(ctx context.Context, text string, addSpecial bool) ([]int32, error)
	QuerySlots(ctx context.Context) ([]SlotStatus, error)
	SaveSlotKV(ctx context.Context, slotID int, filename string) error
	RestoreSlotKV(ctx context.Context, slotID int, filename string) error
	EraseSlotKV(ctx context.Context, slotID int) error
	PreWarmSlot(ctx context.Context, slotID int, prompt string, promptTokens ...[]int32) (CompletionResult, error)
	CompleteWithSlot(ctx context.Context, req CompletionRequest) (CompletionResult, error)
}

// LlamaServerClient connects to a live `llama-server` HTTP instance without modifying server flags or ports.
type LlamaServerClient struct {
	BaseURL     string
	AllowRemote bool
	HTTPClient  *http.Client

	mu                sync.Mutex
	urlErr            error
	slotSaveKnown     bool
	slotSaveSupported bool
	cachedModelID     string
	cachedKVQuant     string
	cachedPropsAt     time.Time
	cachedTotalSlots  int
	cachedBuildInfo   string
	cachedBasalt      bool
	cachedSavePath    string
	cachedNCtx        int
	envelopeCache     map[string]ChatEnvelope
	tokenCache        map[string][]int32
	tokenCacheOrder   []string
}

func isDisallowedRemoteIP(ip net.IP) bool {
	if ip == nil {
		return true
	}
	if v4 := ip.To4(); v4 != nil {
		ip = v4
		// Block cloud metadata 169.254.0.0/16, unspecified 0.0.0.0/8, multicast, broadcast
		if ip[0] == 0 || (ip[0] == 169 && ip[1] == 254) {
			return true
		}
	}
	return ip.IsUnspecified() || ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() || ip.IsMulticast()
}

// ValidateEndpointURL enforces clean base HTTP(S) URLs (no query/fragment smuggling) and loopback-only hosts by default.
func ValidateEndpointURL(rawURL string, allowRemote bool) error {
	trimmed := strings.TrimSpace(rawURL)
	if trimmed == "" {
		return errors.New("connector: empty --llama-url")
	}
	u, err := url.Parse(trimmed)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return fmt.Errorf("connector: invalid --llama-url %q (must be http:// or https://)", rawURL)
	}
	if u.User != nil {
		return errors.New("connector: embedded userinfo credentials in --llama-url blocked by SSRF guard")
	}
	host := strings.ToLower(u.Hostname())
	if host == "" {
		return errors.New("connector: missing hostname in --llama-url")
	}
	ip := net.ParseIP(host)
	if !allowRemote {
		isLoopback := host == "localhost" || (ip != nil && ip.IsLoopback())
		if !isLoopback {
			return fmt.Errorf("connector: non-loopback --llama-url host %q blocked by SSRF guard (pass --allow-remote-llama to authorize)", host)
		}
	} else if ip != nil && !ip.IsLoopback() && isDisallowedRemoteIP(ip) {
		return fmt.Errorf("connector: disallowed link-local/metadata/unspecified IP %q blocked by SSRF guard", host)
	}
	if u.RawQuery != "" || u.Fragment != "" {
		return fmt.Errorf("connector: query string and fragment in --llama-url %q blocked by SSRF guard", rawURL)
	}
	cleanPath := strings.TrimRight(u.Path, "/")
	if cleanPath != "" {
		return fmt.Errorf("connector: non-root path %q in --llama-url blocked by SSRF endpoint-smuggling guard", u.Path)
	}
	return nil
}

// ValidateSnapshotFilename rejects path traversal, directory separators, colons, or flag-like names in `--slot-save-path` filenames.
func ValidateSnapshotFilename(name string) error {
	if name == "" {
		return nil
	}
	if strings.Contains(name, "..") || strings.ContainsAny(name, `/\:`) || !safeSnapshotRe.MatchString(name) {
		return fmt.Errorf("connector: unsafe snapshot filename %q rejected", name)
	}
	return nil
}

// NewLlamaServerClient creates a client for `llama-server` enforcing initial URL validation + dial-time DNS-rebinding SSRF checks.
func NewLlamaServerClient(baseURL string, timeout time.Duration, allowRemote ...bool) *LlamaServerClient {
	if timeout <= 0 {
		timeout = 180 * time.Second
	}
	remoteOK := len(allowRemote) > 0 && allowRemote[0]
	uErr := ValidateEndpointURL(baseURL, remoteOK)

	dialer := &net.Dialer{Timeout: 10 * time.Second, KeepAlive: 30 * time.Second}
	transport := &http.Transport{
		MaxIdleConns:        32,
		MaxIdleConnsPerHost: 32,
		IdleConnTimeout:     60 * time.Second,
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			host, port, err := net.SplitHostPort(addr)
			if err != nil {
				return nil, err
			}
			ips, err := net.DefaultResolver.LookupIPAddr(ctx, host)
			if err != nil || len(ips) == 0 {
				return nil, fmt.Errorf("connector: resolve %q: %w", host, err)
			}
			for _, ipa := range ips {
				if !remoteOK && !ipa.IP.IsLoopback() {
					return nil, fmt.Errorf("connector: DNS rebinding SSRF guard blocked non-loopback IP %s for host %q", ipa.IP.String(), host)
				}
				if remoteOK && !ipa.IP.IsLoopback() && isDisallowedRemoteIP(ipa.IP) {
					return nil, fmt.Errorf("connector: SSRF guard blocked metadata/link-local IP %s", ipa.IP.String())
				}
			}
			return dialer.DialContext(ctx, network, net.JoinHostPort(ips[0].IP.String(), port))
		},
	}

	c := &LlamaServerClient{
		BaseURL:       strings.TrimRight(strings.TrimSpace(baseURL), "/"),
		AllowRemote:   remoteOK,
		urlErr:        uErr,
		envelopeCache: make(map[string]ChatEnvelope, 8),
		tokenCache:    make(map[string][]int32, 512),
	}
	c.HTTPClient = &http.Client{
		Timeout:   timeout,
		Transport: transport,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			return errors.New("connector: HTTP redirects are blocked by SSRF guard on inference endpoints")
		},
	}
	return c
}

// ProbeCapabilities queries `/props` (memoized for 60s across warm persistent sessions) and `/slots` non-destructively.
func (c *LlamaServerClient) ProbeCapabilities(ctx context.Context) (RuntimeCapabilities, error) {
	if c.urlErr != nil {
		return RuntimeCapabilities{}, c.urlErr
	}
	c.mu.Lock()
	haveWarmProps := !c.cachedPropsAt.IsZero() && time.Since(c.cachedPropsAt) < 60*time.Second && c.cachedModelID != ""
	modelID := c.cachedModelID
	kvQuant := c.cachedKVQuant
	totalSlots := c.cachedTotalSlots
	buildInfo := c.cachedBuildInfo
	basalt := c.cachedBasalt
	savePathProp := c.cachedSavePath
	nCtx := c.cachedNCtx
	c.mu.Unlock()

	if !haveWarmProps {
		var props struct {
			TotalSlots   int       `json:"total_slots"`
			ModelAlias   string    `json:"model_alias"`
			ModelPath    string    `json:"model_path"`
			SlotSavePath string    `json:"slot_save_path"`
			BuildInfo    string    `json:"build_info"`
			Basalt       *struct{} `json:"basalt"`
			DefaultGen   struct {
				Params struct {
					CacheTypeK string `json:"cache_type_k"`
					CacheTypeV string `json:"cache_type_v"`
				} `json:"params"`
			} `json:"default_generation_settings"`
		}
		if err := c.getJSON(ctx, "/props", &props); err != nil {
			return RuntimeCapabilities{}, err
		}
		modelID = props.ModelAlias
		if modelID == "" {
			modelID = props.ModelPath
		}
		basalt = props.Basalt != nil || strings.HasPrefix(props.BuildInfo, "basalt ")
		kvQuant = strings.TrimSpace(props.DefaultGen.Params.CacheTypeK)
		if basalt && kvQuant == "" {
			// Keep unreported KV formats out of the q8_0 execution namespace.
			kvQuant = "unknown"
		} else if kvQuant == "" {
			kvQuant = "q8_0"
		}
		totalSlots = props.TotalSlots
		buildInfo = props.BuildInfo
		savePathProp = props.SlotSavePath
	}

	slots, err := c.QuerySlots(ctx)
	if err != nil {
		return RuntimeCapabilities{}, err
	}
	active := 0
	for _, s := range slots {
		if s.NCtx > nCtx {
			nCtx = s.NCtx
		}
		if s.IsProcessing {
			active++
		}
	}
	if totalSlots <= 0 {
		totalSlots = len(slots)
	}

	c.mu.Lock()
	if modelID != "" {
		if c.cachedModelID != "" && (c.cachedModelID != modelID || c.cachedBasalt != basalt) {
			c.slotSaveKnown = false
			c.tokenCache = make(map[string][]int32, 512)
			c.tokenCacheOrder = nil
			c.envelopeCache = make(map[string]ChatEnvelope, 8)
		}
		c.cachedModelID = modelID
	}
	c.cachedKVQuant = kvQuant
	if !haveWarmProps {
		c.cachedPropsAt = time.Now()
		c.cachedTotalSlots = totalSlots
		c.cachedBuildInfo = buildInfo
		c.cachedBasalt = basalt
		c.cachedSavePath = savePathProp
		c.cachedNCtx = nCtx
	}
	saveOK := savePathProp != ""
	if basalt {
		// Basalt exposes GET /slots but no llama.cpp slot snapshot actions.
		saveOK = false
	} else if c.slotSaveKnown {
		saveOK = c.slotSaveSupported
	} else if !saveOK {
		// Modern llama-server omits slot_save_path from GET /props even when enabled;
		// allow one optimistic save/restore probe until HTTP 501 proves unsupported.
		saveOK = true
	}
	c.mu.Unlock()

	return RuntimeCapabilities{
		Endpoint:          c.BaseURL,
		ModelID:           modelID,
		KVQuantization:    kvQuant,
		TotalSlots:        totalSlots,
		ContextLength:     nCtx,
		ActiveDecodeSlots: active,
		SlotSaveSupported: saveOK,
		BuildInfo:         buildInfo,
	}, nil
}

// ResolveChatEnvelope queries `POST /apply-template` once per systemPrompt and caches the exact head/tail framing.
func (c *LlamaServerClient) ResolveChatEnvelope(ctx context.Context, systemPrompt string) (ChatEnvelope, error) {
	if c.urlErr != nil {
		return ChatEnvelope{}, c.urlErr
	}
	c.mu.Lock()
	key := c.cachedModelID + "\x00" + systemPrompt
	if env, ok := c.envelopeCache[key]; ok {
		c.mu.Unlock()
		return env, nil
	}
	c.mu.Unlock()

	const marker = "__SAKIYOMI_USER_CONTENT_8f4e2a__"
	var msgs []map[string]string
	if strings.TrimSpace(systemPrompt) != "" {
		msgs = append(msgs, map[string]string{"role": "system", "content": systemPrompt})
	}
	msgs = append(msgs, map[string]string{"role": "user", "content": marker})

	var resp struct {
		Prompt string `json:"prompt"`
	}
	err := c.postJSON(ctx, "/apply-template", map[string]any{
		"messages":             msgs,
		"chat_template_kwargs": map[string]any{"enable_thinking": false},
	}, &resp)

	var env ChatEnvelope
	if err == nil && strings.Contains(resp.Prompt, marker) {
		parts := strings.SplitN(resp.Prompt, marker, 2)
		env.Head = parts[0]
		env.Tail = parts[1]
	} else {
		// Fallback deterministic ChatML envelope if endpoint does not expose /apply-template.
		if strings.TrimSpace(systemPrompt) != "" {
			env.Head = "<|im_start|>system\n" + systemPrompt + "<|im_end|>\n<|im_start|>user\n"
		} else {
			env.Head = "<|im_start|>user\n"
		}
		env.Tail = "<|im_end|>\n<|im_start|>assistant\n"
	}
	sum := sha256.Sum256([]byte(env.Head + "\x00" + env.Tail))
	env.TemplateDigest = hex.EncodeToString(sum[:12])

	c.mu.Lock()
	c.envelopeCache[key] = env
	c.mu.Unlock()
	return env, nil
}

// Tokenize calls `POST /tokenize` on `llama-server` with a model-scoped bounded exact-match cache.
func (c *LlamaServerClient) Tokenize(ctx context.Context, text string, addSpecial bool) ([]int32, error) {
	if c.urlErr != nil {
		return nil, c.urlErr
	}
	c.mu.Lock()
	mID := c.cachedModelID
	cacheKey := mID + "|0:" + text
	if addSpecial {
		cacheKey = mID + "|1:" + text
	}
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

	// Only cache prompts <= 64 KiB to avoid unbounded string key retention.
	if len(text) <= 65536 {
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
	}

	return resp.Tokens, nil
}

// QuerySlots calls `GET /slots` for live per-slot KV occupancy and processing state.
func (c *LlamaServerClient) QuerySlots(ctx context.Context) ([]SlotStatus, error) {
	if c.urlErr != nil {
		return nil, c.urlErr
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.BaseURL+"/slots", nil)
	if err != nil {
		return nil, err
	}
	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, readErr := io.ReadAll(io.LimitReader(resp.Body, maxHTTPBodyBytes))
	if readErr != nil {
		return nil, readErr
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("connector: GET /slots returned status %d: %s", resp.StatusCode, string(raw))
	}
	var slots []SlotStatus
	if err := json.Unmarshal(raw, &slots); err != nil {
		return nil, err
	}
	hasTokTelemetry := bytes.Contains(raw, []byte(`"n_prompt_tokens"`)) || bytes.Contains(raw, []byte(`"n_prompt_tokens_cache"`))
	for i := range slots {
		slots[i].HasPromptTokenTelemetry = hasTokTelemetry
	}
	return slots, nil
}

// SaveSlotKV triggers `POST /slots/{id}?action=save` when `--slot-save-path` is enabled on the server.
func (c *LlamaServerClient) SaveSlotKV(ctx context.Context, slotID int, filename string) error {
	if c.urlErr != nil {
		return c.urlErr
	}
	if err := ValidateSnapshotFilename(filename); err != nil || filename == "" {
		if err != nil {
			return err
		}
		return errors.New("connector: SaveSlotKV requires non-empty snapshot filename")
	}
	path := fmt.Sprintf("/slots/%d?action=save", slotID)
	err := c.postJSON(ctx, path, map[string]any{"filename": filename}, nil)
	c.recordSlotSaveProbe(err)
	return err
}

// RestoreSlotKV triggers `POST /slots/{id}?action=restore` when `--slot-save-path` is enabled on the server.
func (c *LlamaServerClient) RestoreSlotKV(ctx context.Context, slotID int, filename string) error {
	if c.urlErr != nil {
		return c.urlErr
	}
	if err := ValidateSnapshotFilename(filename); err != nil || filename == "" {
		if err != nil {
			return err
		}
		return errors.New("connector: RestoreSlotKV requires non-empty snapshot filename")
	}
	path := fmt.Sprintf("/slots/%d?action=restore", slotID)
	err := c.postJSON(ctx, path, map[string]any{"filename": filename}, nil)
	c.recordSlotSaveProbe(err)
	return err
}

// EraseSlotKV triggers `POST /slots/{id}?action=erase` to clear a slot's KV cache, falling back automatically
// on HTTP 501 (stock `llama-server` without `--slots`) to a 1-token `n_predict=0` slot flush.
// Note: EraseSlotKV MUST NOT mutate `slotSaveSupported`!
func (c *LlamaServerClient) EraseSlotKV(ctx context.Context, slotID int) error {
	if c.urlErr != nil {
		return c.urlErr
	}
	path := fmt.Sprintf("/slots/%d?action=erase", slotID)
	err := c.postJSON(ctx, path, map[string]any{}, nil)
	if err != nil && (strings.Contains(err.Error(), "status 501") || strings.Contains(err.Error(), "not_supported_error")) {
		return c.postJSON(ctx, "/completion", map[string]any{
			"prompt":       []int32{198, 32},
			"id_slot":      slotID,
			"n_predict":    1,
			"temperature":  0.0,
			"cache_prompt": false,
			"stream":       false,
		}, nil)
	}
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

// PreWarmSlot populates KV state on an explicit idle GPU slot using `POST /completion` (`n_predict: 0`, `cache_prompt: true`)
// in the exact same token space as `CompleteWithSlot`.
func (c *LlamaServerClient) PreWarmSlot(ctx context.Context, slotID int, prompt string, promptTokens ...[]int32) (CompletionResult, error) {
	if c.urlErr != nil {
		return CompletionResult{}, c.urlErr
	}
	if slotID < 0 {
		return CompletionResult{}, errors.New("connector: PreWarmSlot requires explicit non-negative slotID")
	}
	t0 := time.Now()
	var promptField any = prompt
	if len(promptTokens) > 0 && len(promptTokens[0]) > 0 {
		promptField = promptTokens[0]
	}
	if ok, slots := c.basaltBackend(ctx); ok {
		// Basalt treats zero as the remaining context. Bound warming to one
		// token, count its cost and never expose it as a generated answer.
		res, err := c.basaltSession(ctx, slots, slotID, promptField, 1, 0)
		res.Content = ""
		return res, err
	}
	body := map[string]any{
		"prompt":       promptField,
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
	usedSlot := slotID
	if resp.IdSlot >= 0 {
		usedSlot = resp.IdSlot
	}
	return CompletionResult{
		SlotID:          usedSlot,
		TotalPromptToks: resp.Timings.CacheN + resp.Timings.PromptN,
		ReusedKVTokens:  resp.Timings.CacheN,
		NewPrefillToks:  resp.Timings.PromptN,
		TTFTMs:          resp.Timings.PromptMs,
		WallMs:          wall,
	}, nil
}

// CompleteWithSlot executes slot-pinned completion in the unified `/completion` token space so `PreWarmSlot`,
// `Tokenize`, and `CompleteWithSlot` share 100% bit-exact token IDs and causal KV prefix reuse.
func (c *LlamaServerClient) CompleteWithSlot(ctx context.Context, req CompletionRequest) (CompletionResult, error) {
	if c.urlErr != nil {
		return CompletionResult{}, c.urlErr
	}
	t0 := time.Now()
	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = 160
	}

	var promptField any
	if len(req.PromptTokens) > 0 {
		promptField = req.PromptTokens
	} else {
		// Wrap raw Prompt via cached `/apply-template` envelope if caller did not pre-tokenize.
		env, err := c.ResolveChatEnvelope(ctx, req.System)
		if err != nil {
			return CompletionResult{}, err
		}
		promptField = env.WrapPrompt(req.Prompt)
	}
	if ok, slots := c.basaltBackend(ctx); ok {
		return c.basaltSession(ctx, slots, req.SlotID, promptField, maxTok, req.Temperature)
	}

	body := map[string]any{
		"prompt":       promptField,
		"n_predict":    maxTok,
		"temperature":  req.Temperature,
		"cache_prompt": req.CachePrompt,
		"stream":       false,
		"stop":         DefaultStopSequences,
	}
	if req.SlotID >= 0 {
		body["id_slot"] = req.SlotID
	}

	var resp struct {
		Content string `json:"content"`
		IdSlot  int    `json:"id_slot"`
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
	reused := resp.Timings.CacheN
	newPrefill := resp.Timings.PromptN
	totalPrompt := reused + newPrefill
	decoded := resp.Timings.PredictedN
	tpot := 0.0
	if decoded > 0 && resp.Timings.PredictedMs > 0 {
		tpot = resp.Timings.PredictedMs / float64(decoded)
	}
	ttft := resp.Timings.PromptMs
	if ttft <= 0 && wall > resp.Timings.PredictedMs {
		ttft = wall - resp.Timings.PredictedMs
	}
	usedSlot := req.SlotID
	if resp.IdSlot >= 0 {
		usedSlot = resp.IdSlot
	}
	return CompletionResult{
		Content:         strings.TrimSpace(resp.Content),
		SlotID:          usedSlot,
		TotalPromptToks: totalPrompt,
		ReusedKVTokens:  reused,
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
	raw, readErr := io.ReadAll(io.LimitReader(resp.Body, maxHTTPBodyBytes))
	if readErr != nil {
		return readErr
	}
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
	return c.postBody(ctx, path, "application/json", b, out)
}

func (c *LlamaServerClient) postBody(ctx context.Context, path, contentType string, b []byte, out any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+path, bytes.NewReader(b))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", contentType)
	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	raw, readErr := io.ReadAll(io.LimitReader(resp.Body, maxHTTPBodyBytes))
	if readErr != nil {
		return readErr
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("connector: POST %s returned status %d: %s", path, resp.StatusCode, string(raw))
	}
	if out != nil && len(raw) > 0 {
		return json.Unmarshal(raw, out)
	}
	return nil
}

// OfflineMockRuntime provides deterministic chat-templated BPE-like tokenization and simulated multi-slot KV caching
// for CI, unit tests, and fault-injection harnesses without requiring an external GPU server.
type OfflineMockRuntime struct {
	mu                sync.Mutex
	NumSlots          int
	ModelID           string
	KVQuantization    string
	SlotSaveSupported bool
	ActiveDecodeSlots int
	FailNextRestore   bool
	TokenizeCalls     int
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
		ModelID:           "mock-bpe-q8kv",
		KVQuantization:    "q8_0",
		SlotSaveSupported: slotSaveSupported,
		SlotTokens:        make(map[int][]int32),
		SavedSnapshots:    make(map[string][]int32),
	}
}

func (m *OfflineMockRuntime) ProbeCapabilities(_ context.Context) (RuntimeCapabilities, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	kvq := m.KVQuantization
	if kvq == "" {
		kvq = "q8_0"
	}
	mID := m.ModelID
	if mID == "" {
		mID = "mock-bpe-q8kv"
	}
	return RuntimeCapabilities{
		Endpoint:          "offline://mock-runtime",
		ModelID:           mID,
		KVQuantization:    kvq,
		TotalSlots:        m.NumSlots,
		ContextLength:     49152,
		ActiveDecodeSlots: m.ActiveDecodeSlots,
		SlotSaveSupported: m.SlotSaveSupported,
	}, nil
}

// ResolveChatEnvelope wraps prompts in a realistic ChatML envelope so unit tests exercise the exact same
// chat-templated token space as live `llama-server /apply-template`.
func (m *OfflineMockRuntime) ResolveChatEnvelope(_ context.Context, systemPrompt string) (ChatEnvelope, error) {
	var head string
	if strings.TrimSpace(systemPrompt) != "" {
		head = "<|im_start|>system\n" + systemPrompt + "<|im_end|>\n<|im_start|>user\n"
	} else {
		head = "<|im_start|>user\n"
	}
	tail := "<|im_end|>\n<|im_start|>assistant\n"
	sum := sha256.Sum256([]byte(head + "\x00" + tail))
	return ChatEnvelope{
		Head:           head,
		Tail:           tail,
		TemplateDigest: hex.EncodeToString(sum[:12]),
	}, nil
}

// Tokenize implements a realistic deterministic BPE-like merger that intentionally merges adjacent CJK/punctuation
// boundary pairs so BPE boundary-shift tests exercise real whole-string vs split-zone divergence.
func (m *OfflineMockRuntime) Tokenize(_ context.Context, text string, addSpecial bool) ([]int32, error) {
	m.mu.Lock()
	m.TokenizeCalls++
	m.mu.Unlock()

	var out []int32
	if addSpecial {
		out = append(out, 1) // BOS
	}
	runes := []rune(text)
	i := 0
	for i < len(runes) {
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
			ID:                      i,
			NCtx:                    49152,
			IsProcessing:            i < m.ActiveDecodeSlots,
			NPromptTokens:           len(toks),
			NPromptTokensCache:      len(toks),
			HasPromptTokenTelemetry: true,
		}
	}
	return out, nil
}

func (m *OfflineMockRuntime) SaveSlotKV(_ context.Context, slotID int, filename string) error {
	if err := ValidateSnapshotFilename(filename); err != nil || filename == "" {
		if err != nil {
			return err
		}
		return errors.New("connector: empty snapshot filename")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if slotID < 0 || slotID >= m.NumSlots {
		return fmt.Errorf("connector: invalid slotID %d", slotID)
	}
	if !m.SlotSaveSupported {
		return errors.New("connector: POST /slots returned status 501: not_supported_error")
	}
	cp := append([]int32(nil), m.SlotTokens[slotID]...)
	m.SavedSnapshots[filename] = cp
	return nil
}

func (m *OfflineMockRuntime) RestoreSlotKV(_ context.Context, slotID int, filename string) error {
	if err := ValidateSnapshotFilename(filename); err != nil || filename == "" {
		if err != nil {
			return err
		}
		return errors.New("connector: empty snapshot filename")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if slotID < 0 || slotID >= m.NumSlots {
		return fmt.Errorf("connector: invalid slotID %d", slotID)
	}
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
	if slotID < 0 || slotID >= m.NumSlots {
		return fmt.Errorf("connector: invalid slotID %d", slotID)
	}
	delete(m.SlotTokens, slotID)
	return nil
}

func (m *OfflineMockRuntime) PreWarmSlot(ctx context.Context, slotID int, prompt string, promptTokens ...[]int32) (CompletionResult, error) {
	if slotID < 0 {
		return CompletionResult{}, errors.New("connector: PreWarmSlot requires explicit non-negative slotID")
	}
	var toks []int32
	if len(promptTokens) > 0 && len(promptTokens[0]) > 0 {
		toks = append([]int32(nil), promptTokens[0]...)
	} else {
		var err error
		toks, err = m.Tokenize(ctx, prompt, true)
		if err != nil {
			return CompletionResult{}, err
		}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if slotID >= m.NumSlots {
		return CompletionResult{}, fmt.Errorf("connector: slotID %d out of range [0..%d)", slotID, m.NumSlots)
	}
	prev := m.SlotTokens[slotID]
	lcp := lcpTokens(prev, toks)
	m.SlotTokens[slotID] = toks
	newTok := len(toks) - lcp
	return CompletionResult{
		SlotID:          slotID,
		TotalPromptToks: len(toks),
		ReusedKVTokens:  lcp,
		NewPrefillToks:  newTok,
		TTFTMs:          0.35 * float64(newTok),
		WallMs:          0.35 * float64(newTok),
	}, nil
}

func (m *OfflineMockRuntime) CompleteWithSlot(ctx context.Context, req CompletionRequest) (CompletionResult, error) {
	var toks []int32
	if len(req.PromptTokens) > 0 {
		toks = append([]int32(nil), req.PromptTokens...)
	} else {
		env, _ := m.ResolveChatEnvelope(ctx, req.System)
		var err error
		toks, err = m.Tokenize(ctx, env.WrapPrompt(req.Prompt), true)
		if err != nil {
			return CompletionResult{}, err
		}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	slotID := req.SlotID
	if slotID < 0 || slotID >= m.NumSlots {
		// Pick highest-LCP slot just like llama-server's similarity scheduler.
		bestSlot := 0
		bestLCP := -1
		for i := 0; i < m.NumSlots; i++ {
			if l := lcpTokens(m.SlotTokens[i], toks); l > bestLCP {
				bestLCP = l
				bestSlot = i
			}
		}
		slotID = bestSlot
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
		ReusedKVTokens:  lcp,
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
