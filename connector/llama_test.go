package connector

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestLlamaServerClientUnifiedTokenSpaceAndSSRFGuards(t *testing.T) {
	var sawTokensArray bool
	mux := http.NewServeMux()
	mux.HandleFunc("/props", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"total_slots":4,"model_alias":"test-model","build_info":"b1","default_generation_settings":{"params":{"cache_type_k":"q8_0"}}}`))
	})
	mux.HandleFunc("/slots", func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet {
			_, _ = w.Write([]byte(`[{"id":0,"n_ctx":32768,"is_processing":false,"n_prompt_tokens":128,"n_prompt_tokens_cache":128}]`))
			return
		}
		w.WriteHeader(http.StatusNotImplemented)
		_, _ = w.Write([]byte(`{"error":{"code":501,"type":"not_supported_error"}}`))
	})
	mux.HandleFunc("/slots/", func(w http.ResponseWriter, r *http.Request) {
		if strings.Contains(r.URL.RawQuery, "action=erase") {
			// Erase succeeds even when --slot-save-path is disabled!
			_, _ = w.Write([]byte(`{"id_slot":0}`))
			return
		}
		w.WriteHeader(http.StatusNotImplemented)
		_, _ = w.Write([]byte(`{"error":{"code":501,"type":"not_supported_error"}}`))
	})
	mux.HandleFunc("/apply-template", func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		userMsg := ""
		for _, m := range body.Messages {
			if m.Role == "user" {
				userMsg = m.Content
			}
		}
		resp := map[string]string{
			"prompt": "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\n" + userMsg + "<|im_end|>\n<|im_start|>assistant\n<think></think>",
		}
		_ = json.NewEncoder(w).Encode(resp)
	})
	mux.HandleFunc("/tokenize", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"tokens":[1,101,202,303]}`))
	})
	mux.HandleFunc("/completion", func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		if _, ok := req["prompt"].([]any); ok {
			sawTokensArray = true
		}
		_, _ = w.Write([]byte(`{"content":"Sato","id_slot":0,"timings":{"cache_n":96,"prompt_n":32,"prompt_ms":14.5,"predicted_n":4,"predicted_ms":40.0}}`))
	})

	srv := httptest.NewServer(mux)
	defer srv.Close()

	client := NewLlamaServerClient(srv.URL, 5*time.Second)
	ctx := context.Background()
	caps, err := client.ProbeCapabilities(ctx)
	if err != nil || caps.TotalSlots != 4 || !caps.SlotSaveSupported || caps.KVQuantization != "q8_0" {
		t.Fatalf("expected optimistic initial slot-save probe capability, got: %+v err=%v", caps, err)
	}
	if err := client.SaveSlotKV(ctx, 0, "snap.bin"); err == nil || !strings.Contains(err.Error(), "501") {
		t.Fatalf("expected 501 slot save error, got %v", err)
	}
	// Crucial regression check: EraseSlotKV succeeds with 200 OK and MUST NOT flip SlotSaveSupported back to true!
	if err := client.EraseSlotKV(ctx, 0); err != nil {
		t.Fatalf("unexpected erase error: %v", err)
	}
	capsAfterErase, err := client.ProbeCapabilities(ctx)
	if err != nil || capsAfterErase.SlotSaveSupported {
		t.Fatalf("expected SlotSaveSupported=false to persist even after EraseSlotKV 200 OK, got: %+v err=%v", capsAfterErase, err)
	}
	env, err := client.ResolveChatEnvelope(ctx, "SYS")
	if err != nil || env.TemplateDigest == "" || !strings.Contains(env.Tail, "<think></think>") {
		t.Fatalf("unexpected chat envelope: %+v err=%v", env, err)
	}
	toks, err := client.Tokenize(ctx, "hello", true)
	if err != nil || len(toks) != 4 {
		t.Fatalf("tokenize failed: %v %v", toks, err)
	}
	res, err := client.CompleteWithSlot(ctx, CompletionRequest{
		Prompt:       "who?",
		PromptTokens: []int32{1, 101, 202, 303},
		SlotID:       0,
		CachePrompt:  true,
	})
	if err != nil || !sawTokensArray || res.ReusedKVTokens != 96 || res.NewPrefillToks != 32 || res.Content != "Sato" {
		t.Fatalf("unexpected completion result: sawTokens=%v res=%+v err=%v", sawTokensArray, res, err)
	}

	// Verify URL path/query/fragment SSRF endpoint-smuggling rejection even on loopback!
	if err := ValidateEndpointURL("http://127.0.0.1:8080/slots/0?action=erase&x=", false); err == nil || !strings.Contains(err.Error(), "SSRF") {
		t.Fatalf("expected loopback query/path smuggling URL to be blocked by SSRF guard, got %v", err)
	}

	// Verify HTTP 307 redirect to non-loopback host is blocked by CheckRedirect SSRF guard!
	redirSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "http://169.254.169.254/latest/meta-data", http.StatusTemporaryRedirect)
	}))
	defer redirSrv.Close()
	rc := NewLlamaServerClient(redirSrv.URL, 3*time.Second)
	if _, err := rc.Tokenize(ctx, "secret prompt", true); err == nil || !strings.Contains(err.Error(), "SSRF") {
		t.Fatalf("expected 307 redirect to link-local metadata IP to be blocked by SSRF guard, got %v", err)
	}
}
