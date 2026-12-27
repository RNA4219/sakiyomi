package connector

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync/atomic"
	"testing"
	"time"
)

func TestBasaltSlotWarmAndContinue(t *testing.T) {
	var sent atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/props":
			fmt.Fprint(w, `{"model_alias":"test","total_slots":1,"basalt":{"version":"0.11.0"}}`)
		case "/slots":
			fmt.Fprint(w, `[{"id":0,"n_ctx":262144,"is_processing":false}]`)
		case "/tokenize":
			fmt.Fprint(w, `{"tokens":[1,2]}`)
		case "/v1/completions/stream":
			n := sent.Add(1)
			var head struct {
				Max    int   `json:"max_tokens"`
				Stream *bool `json:"stream"`
				Stop   any   `json:"stop"`
			}
			var input struct {
				IDs []int32 `json:"prompt_tokens"`
			}
			d := json.NewDecoder(r.Body)
			if r.Method != "POST" || r.Header.Get("Content-Type") != "application/x-ndjson" ||
				d.Decode(&head) != nil || d.Decode(&input) != nil || d.Decode(new(any)) != io.EOF ||
				head.Stream == nil || *head.Stream || head.Stop != nil {
				t.Error("expected one non-streaming NDJSON session with token IDs and no string stops")
				http.Error(w, "bad payload", 400)
				return
			}
			if n == 1 {
				if head.Max != 1 || !slices.Equal(input.IDs, []int32{1, 2}) {
					t.Errorf("warm request %+v %+v", head, input)
				}
				fmt.Fprint(w, `{"chunks":[{"finish":"length","text":"discard","prompt_tokens":2,"reused":0,"completion_tokens":1}]}`)
			} else {
				if head.Max != 5 || !slices.Equal(input.IDs, []int32{1, 2, 3}) {
					t.Errorf("query request %+v %+v", head, input)
				}
				fmt.Fprint(w, `{"chunks":[{"finish":"stop","text":"OK","prompt_tokens":3,"reused":2,"completion_tokens":1}]}`)
			}
		default:
			t.Errorf("unexpected request %s", r.URL)
			http.NotFound(w, r)
		}
	}))
	defer s.Close()
	c := NewLlamaServerClient(s.URL, 2*time.Second)
	ctx := context.Background()
	warm, err := c.PreWarmSlot(ctx, 0, "hi")
	if err != nil || warm.Content != "" || warm.DecodedToks != 1 || warm.TotalPromptToks != 2 {
		t.Fatalf("warm %+v %v", warm, err)
	}
	caps, err := c.ProbeCapabilities(ctx)
	if err != nil || caps.KVQuantization != "unknown" || caps.SlotSaveSupported || caps.ContextLength != 262144 {
		t.Fatalf("caps %+v %v", caps, err)
	}
	got, err := c.CompleteWithSlot(ctx, CompletionRequest{PromptTokens: []int32{1, 2, 3}, SlotID: 0, MaxTokens: 5, CachePrompt: true})
	if err != nil || sent.Load() != 2 || got.Content != "OK" || got.TotalPromptToks != 3 || got.NewPrefillToks != 1 || got.ReusedKVTokens != 2 || got.SlotID != 0 || got.TTFTMs != 0 {
		t.Fatalf("completion %+v %v", got, err)
	}
	if _, err := c.PreWarmSlot(ctx, 1, "", []int32{1, 2}); err == nil || sent.Load() != 2 {
		t.Fatal("accepted a nonexistent slot")
	}
}

func TestBasaltNeverCommitsIncompleteWarm(t *testing.T) {
	for _, reply := range []string{
		`{}`,
		`{"chunks":[{"finish":"cancel","prompt_tokens":2,"reused":0,"completion_tokens":0}]}`,
		`{"chunks":[{"finish":"length","prompt_tokens":1,"reused":0,"completion_tokens":1}]}`,
		`{"chunks":[{"finish":"length","prompt_tokens":2,"reused":3,"completion_tokens":1}]}`,
		`{"chunks":[{"finish":"length","prompt_tokens":2,"completion_tokens":1}]}`,
	} {
		s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/props":
				fmt.Fprint(w, `{"build_info":"basalt 0.11.0","total_slots":1}`)
			case "/slots":
				fmt.Fprint(w, `[{"id":0}]`)
			case "/v1/completions/stream":
				fmt.Fprint(w, reply)
			default:
				t.Errorf("unexpected path %s", r.URL)
			}
		}))
		c := NewLlamaServerClient(s.URL, 2*time.Second)
		_, err := c.PreWarmSlot(context.Background(), 0, "", []int32{1, 2})
		s.Close()
		if err == nil {
			t.Fatalf("accepted incomplete warm %s", reply)
		}
	}
}
