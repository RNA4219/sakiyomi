package connector

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestLlamaServerClientHTTPAnd501Detection(t *testing.T) {
	mux := http.NewServeMux()
	mux.HandleFunc("/props", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"total_slots":4,"model_alias":"test-model","build_info":"b1"}`))
	})
	mux.HandleFunc("/slots", func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet {
			_, _ = w.Write([]byte(`[{"id":0,"n_ctx":32768,"is_processing":false,"n_prompt_tokens":128,"n_prompt_tokens_cache":128}]`))
			return
		}
		w.WriteHeader(http.StatusNotImplemented)
		_, _ = w.Write([]byte(`{"error":{"code":501,"type":"not_supported_error"}}`))
	})
	mux.HandleFunc("/slots/", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNotImplemented)
		_, _ = w.Write([]byte(`{"error":{"code":501,"type":"not_supported_error"}}`))
	})
	mux.HandleFunc("/tokenize", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"tokens":[1,101,202,303]}`))
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"Sato"}}],"timings":{"cache_n":96,"prompt_n":32,"prompt_ms":14.5,"predicted_n":4,"predicted_ms":40.0}}`))
	})

	srv := httptest.NewServer(mux)
	defer srv.Close()

	client := NewLlamaServerClient(srv.URL, 5*time.Second)
	ctx := context.Background()
	caps, err := client.ProbeCapabilities(ctx)
	if err != nil || caps.TotalSlots != 4 || !caps.SlotSaveSupported {
		t.Fatalf("expected optimistic initial slot-save probe capability, got: %+v err=%v", caps, err)
	}
	if err := client.SaveSlotKV(ctx, 0, "snap.bin"); err == nil || !strings.Contains(err.Error(), "501") {
		t.Fatalf("expected 501 slot save error, got %v", err)
	}
	capsAfter501, err := client.ProbeCapabilities(ctx)
	if err != nil || capsAfter501.SlotSaveSupported {
		t.Fatalf("expected SlotSaveSupported=false after HTTP 501 probe, got: %+v err=%v", capsAfter501, err)
	}
	toks, err := client.Tokenize(ctx, "hello", true)
	if err != nil || len(toks) != 4 {
		t.Fatalf("tokenize failed: %v %v", toks, err)
	}
	res, err := client.CompleteWithSlot(ctx, CompletionRequest{Prompt: "who?", SlotID: 0, CachePrompt: true})
	if err != nil || res.ReusedKVTooks != 96 || res.NewPrefillToks != 32 || res.Content != "Sato" {
		t.Fatalf("unexpected completion result: %+v err=%v", res, err)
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
