package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCLIEndToEndAndExitCodes(t *testing.T) {
	dir := t.TempDir()
	factsFile := filepath.Join(dir, "seed.jsonl")
	seed := `{"fact_id":"f1","entity":"プロジェクトX","attribute":"担当者","value":"高橋","scope":"public","valid_from":100}
{"fact_id":"f1","entity":"プロジェクトX","attribute":"担当者","value":"佐藤","scope":"public","valid_from":200}
{"fact_id":"f2","entity":"KVスロット","attribute":"量子化下限","value":"q8_0","unit":"INT8","scope":"public","valid_from":100,"volatility":0.1}
`
	if err := os.WriteFile(factsFile, []byte(seed), 0o644); err != nil {
		t.Fatal(err)
	}

	if code := runCLI([]string{"version", "--json"}); code != exitOK {
		t.Fatalf("version exit=%d", code)
	}
	if code := runCLI([]string{"ingest", "--workdir", dir, "--input", factsFile, "--json"}); code != exitOK {
		t.Fatalf("ingest exit=%d", code)
	}
	if code := runCLI([]string{"search", "--workdir", dir, "--query", "プロジェクトX 担当者", "--valid-at", "250", "--json"}); code != exitOK {
		t.Fatalf("search exit=%d", code)
	}
	if code := runCLI([]string{"plan", "--workdir", dir, "--query", "プロジェクトX 担当者", "--budget", "auto", "--json"}); code != exitOK {
		t.Fatalf("plan exit=%d", code)
	}
	// Budget=0 when facts exist MUST fail closed with exitWithheldBudget (3)!
	if code := runCLI([]string{"query", "--workdir", dir, "--query", "プロジェクトX 担当者", "--budget", "0", "--json"}); code != exitWithheldBudget {
		t.Fatalf("expected exitWithheldBudget (3) at budget=0, got %d", code)
	}
	if code := runCLI([]string{"query", "--workdir", dir, "--query", "プロジェクトX 担当者", "--budget", "512", "--json"}); code != exitOK {
		t.Fatalf("query 512 exit=%d", code)
	}
	if code := runCLI([]string{"invalidate", "--workdir", dir, "--old-text", "hello world", "--new-text", "hello world", "--json"}); code != exitOK {
		t.Fatalf("invalidate exit=%d", code)
	}
	if code := runCLI([]string{"bench", "--json"}); code != exitOK {
		t.Fatalf("bench exit=%d", code)
	}

	// Verify stdio RPC batch session mode.
	oldIn, oldOut := os.Stdin, os.Stdout
	rIn, wIn, _ := os.Pipe()
	rOut, wOut, _ := os.Pipe()
	os.Stdin, os.Stdout = rIn, wOut
	defer func() {
		os.Stdin, os.Stdout = oldIn, oldOut
	}()

	_, _ = wIn.WriteString(`{"id":"1","op":"ping"}` + "\n" + `{"id":"2","op":"search","query":"KVスロット 量子化"}` + "\n" + `{"id":"3","op":"quit"}` + "\n")
	_ = wIn.Close()
	code := runCLI([]string{"rpc", "--workdir", dir})
	_ = wOut.Close()
	if code != exitOK {
		t.Fatalf("rpc exit=%d", code)
	}
	var outBuf bytes.Buffer
	_, _ = outBuf.ReadFrom(rOut)
	lines := strings.Split(strings.TrimSpace(outBuf.String()), "\n")
	if len(lines) != 3 {
		t.Fatalf("expected 3 RPC JSONL responses, got %d: %s", len(lines), outBuf.String())
	}
	var resp2 map[string]any
	if err := json.Unmarshal([]byte(lines[1]), &resp2); err != nil || resp2["status"] != "ok" {
		t.Fatalf("unexpected rpc search response: %s", lines[1])
	}
}
