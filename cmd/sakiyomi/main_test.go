package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func captureCLIJSON(t *testing.T, args []string) (int, map[string]any) {
	t.Helper()
	oldOut := os.Stdout
	rOut, wOut, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = wOut
	var buf bytes.Buffer
	done := make(chan struct{})
	go func() {
		_, _ = buf.ReadFrom(rOut)
		close(done)
	}()
	code := runCLI(args)
	_ = wOut.Close()
	os.Stdout = oldOut
	<-done
	_ = rOut.Close()
	var parsed map[string]any
	if s := strings.TrimSpace(buf.String()); s != "" {
		_ = json.Unmarshal([]byte(s), &parsed)
	}
	return code, parsed
}

func TestCLIEndToEndWarmKVInvalidationAndCrossScopeLock(t *testing.T) {
	dir := t.TempDir()
	factsFile := filepath.Join(dir, "seed.jsonl")
	seed := `{"fact_id":"f1","entity":"プロジェクトX","attribute":"担当者","value":"高橋","scope":"public","valid_from":100,"volatility":0.1}
{"fact_id":"f1","entity":"プロジェクトX","attribute":"担当者","value":"佐藤","scope":"public","valid_from":200,"volatility":0.1}
{"fact_id":"f2","entity":"KVスロット","attribute":"量子化下限","value":"q8_0","unit":"INT8","scope":"public","valid_from":100,"volatility":0.1}
{"fact_id":"r_base","entity":"本番変更","attribute":"自動実行","value":"許可","polarity":1,"scope":"public","valid_from":100}
{"fact_id":"r_exc","entity":"本番変更","attribute":"夜間凍結例外","value":"禁止","polarity":-1,"scope":"secops_only","valid_from":100,"exception_of":"r_base"}
{"fact_id":"r_side","entity":"本番変更","attribute":"ログ出力","value":"有効","polarity":1,"scope":"public","valid_from":100}
`
	if err := os.WriteFile(factsFile, []byte(seed), 0o644); err != nil {
		t.Fatal(err)
	}

	if code, j := captureCLIJSON(t, []string{"version", "--json"}); code != exitOK || j["version"] != "0.4.0" {
		t.Fatalf("version exit=%d json=%v", code, j)
	}
	if code, _ := captureCLIJSON(t, []string{"ingest", "--workdir", dir, "--input", factsFile, "--json"}); code != exitOK {
		t.Fatalf("ingest exit=%d", code)
	}
	if code, _ := captureCLIJSON(t, []string{"search", "--workdir", dir, "--query", "プロジェクトX 担当者", "--valid-at", "250", "--json"}); code != exitOK {
		t.Fatalf("search exit=%d", code)
	}
	if code, _ := captureCLIJSON(t, []string{"plan", "--workdir", dir, "--query", "プロジェクトX 担当者", "--budget", "auto", "--json"}); code != exitOK {
		t.Fatalf("plan exit=%d", code)
	}
	// Budget=0 when facts exist MUST fail closed with exitWithheldBudget (3)!
	if code, _ := captureCLIJSON(t, []string{"query", "--workdir", dir, "--query", "プロジェクトX 担当者", "--budget", "0", "--json"}); code != exitWithheldBudget {
		t.Fatalf("expected exitWithheldBudget (3) at budget=0, got %d", code)
	}
	// Cross-scope mandatory exception lock MUST fail closed with exit 3 EVEN when unrelated public side-fact `r_side` also matches!
	if code, j := captureCLIJSON(t, []string{"query", "--workdir", dir, "--query", "本番変更 自動実行 ログ出力", "--scope", "public", "--budget", "512", "--json"}); code != exitWithheldBudget {
		t.Fatalf("expected exitWithheldBudget (3) on cross-scope exception lock even with side fact, got code=%d json=%v", code, j)
	}
	if code, j := captureCLIJSON(t, []string{"plan", "--workdir", dir, "--query", "本番変更 自動実行 ログ出力", "--scope", "public", "--budget", "512", "--json"}); code != exitWithheldBudget {
		t.Fatalf("expected plan exitWithheldBudget (3) on cross-scope exception lock, got code=%d json=%v", code, j)
	}

	// Query 1 populates L0/L1/L2 tiers; superseding f1 via ingest MUST auto-invalidate cached L0/L2 state!
	if code, _ := captureCLIJSON(t, []string{"query", "--workdir", dir, "--query", "プロジェクトX 担当者", "--budget", "512", "--json"}); code != exitOK {
		t.Fatalf("query 512 exit=%d", code)
	}
	codeIng2, jIng2 := captureCLIJSON(t, []string{
		"ingest", "--workdir", dir,
		"--input", `{"fact_id":"f1","entity":"プロジェクトX","attribute":"担当者","value":"田中","scope":"public","valid_from":300,"volatility":0.1}`,
		"--json",
	})
	if codeIng2 != exitOK || jIng2["invalidated_kv_slots"].(float64) < 1 {
		t.Fatalf("expected supersede ingest to auto-invalidate stale KV slot, got code=%d json=%v", codeIng2, jIng2)
	}

	if code, _ := captureCLIJSON(t, []string{"invalidate", "--workdir", dir, "--old-text", "hello world", "--new-text", "hello world", "--json"}); code != exitOK {
		t.Fatalf("invalidate exit=%d", code)
	}
	if code, _ := captureCLIJSON(t, []string{"bench", "--json"}); code != exitOK {
		t.Fatalf("bench exit=%d", code)
	}

	// Verify persistent stdio RPC session mode: Turn-1 query -> Turn-2 warm KV hit (`reused_kv_tokens > 0`)!
	oldIn, oldOut := os.Stdin, os.Stdout
	rIn, wIn, _ := os.Pipe()
	rOut, wOut, _ := os.Pipe()
	os.Stdin, os.Stdout = rIn, wOut
	defer func() {
		os.Stdin, os.Stdout = oldIn, oldOut
	}()

	rpcPayload := strings.Join([]string{
		`{"id":"1","op":"ping"}`,
		`{"id":"2","op":"query","query":"プロジェクトX 現在の担当者は？","budget":"512"}`,
		`{"id":"3","op":"query","query":"プロジェクトX 担当者の名前は？","budget":"512"}`,
		`{"id":"4","op":"quit"}`,
	}, "\n") + "\n"
	_, _ = wIn.WriteString(rpcPayload)
	_ = wIn.Close()
	var outBuf bytes.Buffer
	rpcDone := make(chan struct{})
	go func() {
		_, _ = outBuf.ReadFrom(rOut)
		close(rpcDone)
	}()
	code := runCLI([]string{"rpc", "--workdir", dir})
	_ = wOut.Close()
	<-rpcDone
	_ = rOut.Close()
	if code != exitOK {
		t.Fatalf("rpc exit=%d", code)
	}
	lines := strings.Split(strings.TrimSpace(outBuf.String()), "\n")
	if len(lines) != 4 {
		t.Fatalf("expected 4 RPC JSONL responses, got %d: %s", len(lines), outBuf.String())
	}
	var turn2 map[string]any
	if err := json.Unmarshal([]byte(lines[2]), &turn2); err != nil || turn2["status"] != "ok" {
		t.Fatalf("unexpected rpc turn2 response: %s", lines[2])
	}
	if turn2["reused_kv_tokens"].(float64) <= 0 {
		t.Fatalf("expected warm Turn-2 RPC query to achieve reused_kv_tokens > 0, got %v", turn2)
	}
}
