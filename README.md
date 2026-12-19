# sakiyomi

[![CI](https://github.com/RNA4219/sakiyomi/actions/workflows/ci.yml/badge.svg)](https://github.com/RNA4219/sakiyomi/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Go 1.26](https://img.shields.io/badge/Go-1.26%20(CGO__ENABLED%3D0)-00ADD8.svg)](go.mod)

**Tiered KV-Cache Residency (`L0 VRAM / L1 DRAM / L2 NVMe`), Speculative Async KV Prefetching, Zero-Copy `mmap` Retrieval, and Dinkelbach `Joules per Correct Answer` Optimization Engine for Frozen LLMs.**

> **English** | [日本語](#sakiyomi日本語)

---

## Overview

Most RAG and agent-memory pipelines focus solely on reducing prompt text length, often breaking causal KV-cache prefixes across turns (forcing expensive GPU prefill recomputation) or pinning oversized contexts that inflate per-token decode memory-bandwidth costs.

**`sakiyomi`** (先読み, *lookahead / prefetch*) is a standalone, zero-dependency Go 1.26 static binary (`CGO_ENABLED=0`) that treats **zero-copy retrieval, bi-temporal long-term memory, cache-friendly context compression, 3-tier KV-cache residency, and inference energy** as a single joint optimization problem:

1. **3-Tier KV Residency & Epoch-Isolated Slot State Machine (`kvtier`)**:
   - Coordinates **`L0_VRAM`** (multi-slot GPU KV leases), **`L1_DRAM`** (host memory block/snapshot arena), and **`L2_NVME`** (cryptographically framed `.skkv` persistent blocks with `CRC32` + `SHA-256` + `ExecutionSalt` tenant/model isolation).
   - Enforces monotonic per-slot `epoch` leases (`ABSENT -> STAGING(epoch) -> READY(epoch)` or `QUARANTINED`) preventing TOCTOU late-callback corruption.
   - Implements scan-resistant **`S3-FIFO`** (`Small` / `Main` / `Ghost`) combined with **Ancestor-Closed Marginal-Joules Tree-Knapsack Eviction** (eliminating parent+child double counting and pricing `L1` duplicates of pinned `L0` prefixes at zero immediate hit delta).
2. **Cache-Residency-Aware Zero-Copy `mmap` Search & Bi-Temporal Memory (`store`)**:
   - Native OS virtual-memory `mmap` inverted index (`SKIDX001`) with **Binary Fuse 8** static membership filters, **Elias-Fano** compressed postings, and **Tie-Safe Block-Max WAND** (`BM25F` multi-field bilingual Japanese/English/code tokenizer with `0` top-k discrepancy vs. exhaustive scoring).
   - Immutable content-addressed `RevisionDigest` bi-temporal interval splitting, automatic timeline-intent detection, 1-hop associative entity expansion, and fail-closed cross-scope mandatory exception withholding (`Closure(S) ⊆ S`).
3. **2-Zone Equivalence-Class Prefix-Trie Ordering & Whole-Prompt Compression (`planner`)**:
   - Separates **Zone A (Query-Agnostic Canonical Immutable Prefix Slots)** from **Zone B (Query-Adaptive High-Density Delta Tail)** across `fact_dsl`, header-amortized `tsv`, and `prose`.
   - Permutes blocks to match live `L0/L1/L2` prefix trees *strictly within semantic equivalence classes* (never inverting chronological revisions or `rule -> exception` precedence) and tokenizes the **entire concatenated prompt** so subword boundary merges never shift causal KV positions.
   - Solves iterative **Dinkelbach Fractional Programming** across an 11-step context budget ladder (`0, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, Full`) to minimize **`Joules per Correct Answer`**, explicitly accounting for `(T_total, T_reuse, T_new, T_decode)` and per-step decode HBM/LPDDR5X bandwidth tax.
4. **Speculative Async KV Prefetching & Selective Delta Invalidation (`prefetch`, `delta`, `connector`)**:
   - Overlaps CPU retrieval and multi-step agent workflow DAG horizons with confidence-gated (`p > (M + G) / (S + M)` on both latency and Joules) `L2 -> L1 -> L0` restoration (`POST /slots/{id}?action=restore`) or idle-slot `n_predict=0` pre-warming, automatically suppressing speculation under Unified Memory (`UMA`) active-decode contention.
   - Applies compiler-style **Salsa Early Cutoff** (`0` KV blocks invalidated when metadata edits do not alter rendered tokens) and fails closed to exact causal block-boundary truncation whenever downstream reasoning exceeds `250` tokens, RoPE positions shift, or Hybrid Recurrent SSM layers are present.

---

## Architecture

```mermaid
flowchart LR
    Query["Query / Agent Step"] --> Store["store: Zero-Copy mmap BM25F + Bi-Temporal Closure"]
    Query --> Prefetch["prefetch: Workflow Horizon & Dual Time/Joule Gate"]
    Store --> Planner["planner: 2-Zone Equivalence-Class Prefix-Trie & Dinkelbach 11-Budget Optimizer"]
    KVTier["kvtier: L0 VRAM Epochs / L1 DRAM / L2 NVMe (.skkv) + S3-FIFO Tree Knapsack"] <--> Planner
    KVTier <--> Prefetch
    Delta["delta: Salsa Early Cutoff & Block-Subtree Invalidation (<250-tok Gate)"] --> KVTier
    Planner --> Conn["connector: llama-server Multi-Slot (/slots, /tokenize, save/restore, n_predict=0)"]
    Prefetch --> Conn
```

### Package Layout

| Package | Responsibility |
|---|---|
| `kvtier` | 3-tier (`L0_VRAM`, `L1_DRAM`, `L2_NVME`) KV manager, monotonic slot `epoch` state machine, `.skkv` framing, hardware break-even physics, and ancestor-closed `S3-FIFO` tree eviction |
| `store` | OS-native zero-copy `mmap` index (`SKIDX001`), `BinaryFuse8`, `Elias-Fano`, tie-safe `Block-Max WAND`, bilingual/code tokenizer, and bi-temporal exception-closed memory ledger |
| `connector` | Live `llama-server` HTTP connector (`/props`, `/slots`, `/tokenize`, slot `save`/`restore`/`erase`, `n_predict=0` pre-warm, loopback SSRF + redirect guards) and deterministic offline mock runtime |
| `planner` | 2-zone canonical framing, equivalence-class prefix-trie ordering, whole-prompt format auto-switching (`fact_dsl` / `tsv` / `prose`), and 11-budget iterative Dinkelbach `Joules/Correct` solver |
| `prefetch` | Workflow DAG step-horizon lookahead and byte-capped, confidence-gated speculative KV prefetching with UMA decode-contention suppression |
| `delta` | Salsa early-cutoff token signature check, chained block-hash divergence detection, and `<250`-token / Hybrid-SSM fail-closed delta recomputation planner |
| `bench` | 8-suite deterministic adversarial falsification harness (`sakiyomi bench`) |
| `cmd/sakiyomi` | Standalone CLI and zero-daemon-tax persistent `stdio` JSONL `rpc` stream |

---

## Build & Quickstart

Requires **Go 1.26+** (`0` external module dependencies; `CGO_ENABLED=0` across Linux, macOS, and Windows).

```bash
CGO_ENABLED=0 go build -o sakiyomi ./cmd/sakiyomi

# 1. Run built-in 8-suite deterministic falsification & invariant verification
./sakiyomi bench --json

# 2. Ingest versioned facts and build zero-copy mmap index (index.skidx)
./sakiyomi ingest --workdir ./workspace --input '[
  {"fact_id":"owner-alpha","entity":"ProjectAlpha","attribute":"Owner","value":"Takahashi","scope":"public","valid_from":100},
  {"fact_id":"owner-alpha","entity":"ProjectAlpha","attribute":"Owner","value":"Sato","scope":"public","valid_from":200}
]' --json

# 3. Zero-copy mmap BM25F search with bi-temporal interval resolution & exception closure
./sakiyomi search --workdir ./workspace --query "ProjectAlpha current Owner" --json
./sakiyomi search --workdir ./workspace --query "ProjectAlpha Owner" --valid-at 150 --json

# 4. Compute 11-budget Dinkelbach Joules/Correct execution plan
./sakiyomi plan --workdir ./workspace --query "ProjectAlpha current Owner" --budget auto --device rtx3090 --json

# 5. End-to-end slot-routed query against a local llama-server instance
./sakiyomi query --workdir ./workspace --llama-url http://127.0.0.1:8080 --query "Who owns ProjectAlpha?" --budget auto --json

# 6. Persistent zero-spawn-overhead JSONL stdio RPC session (0 W idle when closed, ~0.5 ms/op when open)
printf '{"id":"1","op":"ping"}\n{"id":"2","op":"search","query":"ProjectAlpha Owner"}\n{"id":"3","op":"quit"}\n' | ./sakiyomi rpc --workdir ./workspace
```

### Exit Code Contract

| Exit Code | Meaning |
|---:|---|
| `0` | Success (`status: "ok"`) |
| `2` | Usage, schema validation, path-traversal, or non-loopback SSRF guard rejection |
| `3` | Fail-closed evidence withholding (`budget < K_min` or hidden cross-scope mandatory exception) |
| `4` | Integrity or quarantine failure (`.skidx` / `.skkv` checksum mismatch, quarantined slot, failed bench) |
| `5` | Inference runtime communication or I/O failure |

---

## Measured Hardware Benchmarks

Evaluated on a 153-record bilingual technical + bi-temporal + exception-closure corpus (`~10.3k` full-context tokens, 12 multi-category QA queries) with `nvidia-smi` board power integration + host CPU energy:

### 1. Single-GPU Workstation (RTX 3090 24 GB PCIe 4.0, `llama-server` 4 VRAM Slots, INT8 `q8_0` KV)

| Pipeline | Budget | Accuracy | Stale Leak | Avg `T_total` | Avg `T_reuse` | Avg `T_new` | TTFT P50 | **`Joules / Correct`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cold Full Prefill (`cache_prompt=false`) | `Full` | `91.7%` | `0.0%` | `10,267.3` | `0.0` (`0.0%`) | `10,267.3` | `2,308.4 ms` | `1,162.7 J` |
| Prefix-Oblivious Query-Rewriting Compression | `Full` | `91.7%` | `0.0%` | `10,302.7` | `13.0` (`0.1%`) | `10,289.7` | `2,316.6 ms` | `1,168.6 J` |
| Standard Unaligned RAG (100% KV Hit, High Decode Tax) | `Full` | `91.7%` | `0.0%` | `10,267.3` | `10,263.3` (`100%`) | `4.0` | `63.6 ms` | `333.4 J` |
| Standard Unaligned RAG (Fragment Truncation) | `64` | `25.0%` | **`8.3%`** | `94.9` | `13.0` (`13.7%`) | `81.9` | `133.4 ms` | `359.4 J` |
| **`sakiyomi` (Tight Closure Threshold)** | **`128`** | **`100.0%`** | **`0.0%`** | **`199.7`** | `13.0` (`6.5%`) | `186.7` | `204.2 ms` | **`243.4 J`** |
| **`sakiyomi` (2-Zone + 4-Slot LCP Routing)** | **`2048..Full`** | **`100.0%`** | **`0.0%`** | **`358.3`** | **`191.4` (`53.4%`)** | **`166.9`** | **`133.8–138.5 ms`** | **`258.5 J` (`4.50x` reduction)** |
| **`sakiyomi` (Dinkelbach Auto)** | **`auto`** | **`100.0%`** | **`0.0%`** | **`358.3`** | **`191.4` (`53.4%`)** | **`166.9`** | **`147.2 ms`** | **`276.6 J` (`4.20x` reduction)** |

- **Physical `--slot-save-path` KV Snapshot Restore vs. Cold Prefill**: At `1,372` tokens (`243.9 MiB` KV state), `POST /slots/{id}?action=restore` completed in **`199.9 ms`** vs. **`1,844.2 ms`** cold prefill (**`9.23x` speedup**, `10.24 Gbps` effective throughput); at `316` tokens (`110.4 MiB`), **`92.8 ms`** vs. **`616.4 ms`** (**`6.64x` speedup**).
- **Zero-Spawn-Tax Persistent `rpc` Stream**: **`0.524 ms`** average search round-trip (`0 W` background idle power when closed).
- **Unified-Memory Workstation (128 GB Unified LPDDR5X, 262k Context)**: Completed the full 11-budget + Dinkelbach ladder with `0.0%` stale contamination (`165.4 J/correct` at `B=256`, `174.9 J/correct` under `auto`) while automatically suppressing background speculative traffic during active UMA decode contention.

---

# sakiyomi（日本語）

**凍結LLM向け 3階層KVキャッシュ・レジデンシ管理（`L0 VRAM / L1 DRAM / L2 NVMe`）・非同期KV先読み・ゼロコピー `mmap` 検索・Dinkelbach法 `Joules per Correct Answer` 最小化エンジン**

---

## 概要

従来のRAGや長期記憶システムは「入力テキスト文字数の削減」のみに注目しがちであり、クエリ依存の先頭圧縮によってマルチターンのKVプレフィックス一致を破壊して毎回GPU Prefill再計算（`T_new`）を発生させるか、逆に巨大文脈をキャッシュ常駐させてDecodeステップ毎のHBM/LPDDR5Xメモリ帯域税を肥大化させるというトレードオフを抱えていました。

**`sakiyomi`（先読み）** は、外部依存ゼロの Go 1.26 単一静的バイナリ（`CGO_ENABLED=0`、MITライセンス）として、**ゼロコピー高速検索・二時制長期記憶・キャッシュ親和型コンテキスト圧縮・3階層KVキャッシュ制御・推論消費ジュール**を一体最適化するエンジンです。

### 主要機能

1. **3階層KVキャッシュ管理と単調エポック隔離状態機械（`kvtier`）**:
   - `L0_VRAM`（GPU推論スロット）、`L1_DRAM`（ホストRAMブロック／スナップショット領域）、`L2_NVME`（`CRC32` + `SHA-256` + モデル/スコープ `ExecutionSalt` 付き `.skkv` 永続ストア）を一元管理します。
   - スロット毎に単調増加 `epoch` リース（`ABSENT -> STAGING(epoch) -> READY(epoch)` または `QUARANTINED`）を強制し、非同期復元時のTOCTOU遅延コールバック汚染を遮断します。
   - 走査耐性を持つ **`S3-FIFO`** と **祖先閉包付き限界ジュール木構造ナップサック退避** を統合し、親子ノードの節約量二重計上や `L0` 常駐中の `L1` 重複コピー過大評価を排除します。
2. **ゼロコピー `mmap` 索引（`SKIDX001`）と例外閉包付き二時制記憶（`store`）**:
   - OS仮想メモリ `mmap` 上で直接動作する **Binary Fuse 8** フィルタ＋**Elias-Fano** 圧縮ポスティング＋同点安全 **Block-Max WAND**（日英・コード識別子対応 `BM25F`、全件走査との top-k 乖離 `0`）を提供します。
   - 不変 `RevisionDigest` による二時制区間分割（「現在の担当」と「変更前の担当」の厳密分離）、1ホップ連想グラフ展開、および権限外スコープに必須例外が存在する場合のフェイルクローズ保留（`Closure(S) ⊆ S`）を保証します。
3. **2ゾーン同値類 Prefix-Trie 順序編成と11段階予算 Dinkelbach 最適化（`planner`）**:
   - **Zone A（クエリ非依存の不変正規化Prefixスロット）** と **Zone B（クエリ適応型の高密度差分テール：`fact_dsl` / ヘッダ償却 `tsv` / `prose` 自動切替）** に分離し、時系列順序および `基本規則 -> 例外` の意味順序を壊さない同値類内部制約の下でライブKVキャッシュ一致長（`T_reuse`）を最大化します。
   - 連結境界でのBPEサブワードマージずれを防ぐため、必ず**組み立て後の全文プロンプト**に対してトークン列とブロックハッシュを計算し、11段階予算（`0, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, Full`）上で **`Joules per Correct Answer`（正答1件あたり消費ジュール）** を最小化します。
4. **検索並列の非同期KVプリフェッチと選択的差分無効化（`prefetch`, `delta`, `connector`）**:
   - CPU検索やエージェント次ステップ予測と並行して、時間・ジュールの二重損益分岐条件 `p > (M + G) / (S + M)` を満たす場合のみ `L2 -> L1 -> L0` 復元やアイドルスロット `n_predict=0` 事前ウォームを実行します（統合メモリUMAでのデコード稼働中は帯域競合を避けるため自動抑止）。
   - 知識更新時は **Salsa型早期打ち切り**（レンダリング後トークン不変ならKV無効化ゼロ）と、下流推論距離 `250` トークン未満・位置シフトゼロ・非Hybrid-SSM時のみを許可する安全ゲート付きブロック分岐切り詰めを行います。

---

## ビルドと基本的な使い方

```bash
CGO_ENABLED=0 go build -o sakiyomi ./cmd/sakiyomi

# 8系統の決定論的反証テストスイート実行
./sakiyomi bench --json

# 事実データの投入とゼロコピー mmap 索引構築
./sakiyomi ingest --workdir ./workspace --input '[
  {"fact_id":"owner-alpha","entity":"ProjectAlpha","attribute":"担当者","value":"高橋","scope":"public","valid_from":100},
  {"fact_id":"owner-alpha","entity":"ProjectAlpha","attribute":"担当者","value":"佐藤","scope":"public","valid_from":200}
]' --json

# 現在状態 vs 変更前履歴の検索
./sakiyomi search --workdir ./workspace --query "ProjectAlpha の現在の担当者は誰か" --json
./sakiyomi search --workdir ./workspace --query "ProjectAlpha の変更前の担当者は誰か" --json

# ローカル llama-server と連動したスロット最適ルーティング推論
./sakiyomi query --workdir ./workspace --llama-url http://127.0.0.1:8080 --query "ProjectAlpha の現在の担当者は？" --budget auto --json
```

---

## ライセンス

[MIT License](LICENSE) © 2026 RNA4219
