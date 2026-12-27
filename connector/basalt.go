package connector

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
)

// basaltBackend shares the normal capability probe. Direct callers can use
// PreWarmSlot or CompleteWithSlot before probing. A llama.cpp endpoint which
// lacks /props or /slots can still serve its original /completion request.
func (c *LlamaServerClient) basaltBackend(ctx context.Context) (bool, int) {
	c.mu.Lock()
	fresh := !c.cachedPropsAt.IsZero() && time.Since(c.cachedPropsAt) < time.Minute
	c.mu.Unlock()
	if !fresh {
		if _, err := c.ProbeCapabilities(ctx); err != nil {
			return false, 0
		}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.cachedBasalt, c.cachedTotalSlots
}

// A single NDJSON input chunk preserves the supplied token IDs. The regular
// /v1/completions route accepts text only. Basalt ends ID sessions on the
// model's stop IDs and rejects string stops.
func (c *LlamaServerClient) basaltSession(ctx context.Context, slots, slotID int, prompt any, limit int, temperature float64) (CompletionResult, error) {
	if slotID >= 0 && (slots != 1 || slotID != 0) {
		return CompletionResult{}, errors.New("connector: Basalt cannot pin a numeric slot on this server")
	}
	started := time.Now()
	var ids []int32
	switch v := prompt.(type) {
	case []int32:
		ids = v
	case string:
		var err error
		ids, err = c.Tokenize(ctx, v, false)
		if err != nil {
			return CompletionResult{}, err
		}
	}
	if len(ids) == 0 || limit <= 0 {
		return CompletionResult{}, errors.New("connector: Basalt requires a nonempty prompt and a positive generation limit")
	}

	var body bytes.Buffer
	enc := json.NewEncoder(&body)
	if err := enc.Encode(map[string]any{"stream": false, "max_tokens": limit, "temperature": temperature}); err != nil {
		return CompletionResult{}, err
	}
	if err := enc.Encode(map[string]any{"prompt_tokens": ids}); err != nil {
		return CompletionResult{}, err
	}
	var reply struct {
		Chunks []struct {
			Text      string `json:"text"`
			Finish    string `json:"finish"`
			Prompt    int    `json:"prompt_tokens"`
			Generated *int   `json:"completion_tokens"`
			Reused    *int   `json:"reused"`
		} `json:"chunks"`
	}
	if err := c.postBody(ctx, "/v1/completions/stream", "application/x-ndjson", body.Bytes(), &reply); err != nil {
		return CompletionResult{}, err
	}
	if len(reply.Chunks) != 1 {
		return CompletionResult{}, fmt.Errorf("connector: Basalt returned %d chunks, expected one", len(reply.Chunks))
	}
	ch := reply.Chunks[0]
	if ch.Finish != "stop" && ch.Finish != "length" {
		return CompletionResult{}, fmt.Errorf("connector: incomplete Basalt session (%q)", ch.Finish)
	}
	if ch.Prompt != len(ids) || ch.Reused == nil || *ch.Reused < 0 || *ch.Reused > ch.Prompt ||
		ch.Generated == nil || *ch.Generated < 0 || *ch.Generated > limit {
		return CompletionResult{}, errors.New("connector: invalid Basalt prompt, reuse or generation counts")
	}
	// The response exposes no physical slot identifier or per-phase timings.
	// Only the single-slot server has an unambiguous slot. Do not synthesize
	// an L0 lease or TTFT from an arbitrary slot or the whole request latency.
	used := -1
	if slots == 1 {
		used = 0
	}
	return CompletionResult{
		Content: strings.TrimSpace(ch.Text), SlotID: used,
		TotalPromptToks: ch.Prompt, ReusedKVTokens: *ch.Reused, NewPrefillToks: ch.Prompt - *ch.Reused,
		DecodedToks: *ch.Generated, WallMs: float64(time.Since(started).Microseconds()) / 1000,
	}, nil
}
