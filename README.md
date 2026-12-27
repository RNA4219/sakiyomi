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
   - Coordinates **`L0_VRAM`** (multi-slot GPU KV leases), **`L1_DRAM`** (host memory block/snapshot arena), and **`L2_NVME`** (cryptographically framed `.skkv` persistent blocks with `CRC32` + `SHA-256` + `ExecutionSalt` model/template/quantization/scope isolation).
   - Enforces atomic slot claiming (`ClaimIdleStagingSlot`) and monotonic per-slot `epoch` leases (`ABSENT -> STAGING(epoch) -> READY(epoch)` or `QUARANTINED`) preventing TOCTOU late-callback corruption.
   - Implements steady-state scan-resistant **`S3-FIFO`** (`Small` / `Main` / `Ghost`) combined with exact post-order **Ancestor-Closed Marginal-Joules Tree-Knapsack Dynamic Programming** (eliminating parent+child double counting and pricing `L1` duplicates of pinned `L0` prefixes at zero immediate hit delta).
2. **Cache-Residency-Aware Zero-Copy `mmap` Search & Bi-Temporal Memory (`store`)**:
   - Native OS virtual-memory generational `mmap` inverted index (`SKIDX002`) with embedded ledger digest validation, **Binary Fuse 8** static membership filters, **Elias-Fano** compressed postings, OS kernel file locking (`LockFileEx` / `flock`), and **Tie-Safe Block-Max WAND** (`BM25F` multi-field bilingual Japanese/English/code tokenizer with live `L0/L1/L2` residency bonuses and `0` top-k discrepancy vs. exhaustive scoring).
   - Full Allen interval-splitting immutable `RevisionDigest` bi-temporal ledger, automatic timeline-intent detection, 1-hop associative entity expansion, and transitive fail-closed cross-scope mandatory exception withholding (`Closure(S) ⊆ S`).
3. **2-Zone Topological Prefix-Trie Ordering & Pareto-Pruned Dinkelbach 11-Budget Optimizer (`planner`)**:
   - Separates **Zone A (Query-Agnostic Canonical Immutable Prefix Slots)** from **Zone B (Query-Adaptive Lossless Delta Tail)** using a demand-sliced concurrent `PreparedFormatCache` (pre-tokenizing only positive-utility slices upfront, executing in-memory prefix-residency ordering with `0` per-candidate `/tokenize` RPCs, and keeping `fact_dsl` framing sticky), dual-regime canonical cluster-prefix & recency-tail anchor placement, and deduplicated content-addressed L2 `.skkv` writes.
   - Orders blocks internally via deterministic **Kahn Topological Sort** over chronological and `rule -> exception` dependencies, routes multi-topic traffic across `N` GPU slots with **Boilerplate-Subtracted Multi-Slot Affinity** (preventing universal system-preamble matches from collapsing an `N`-slot server onto `Slot 0`), and operates in a unified `/apply-template` + `/completion` integer-token space.
   - Solves iterative **Dinkelbach Fractional Programming** across an 11-step context budget ladder (`0, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, Full`) with exact Pareto early pruning once `100%` of positive-utility evidence mass is covered, calibrated concise-decode energy, and Lost-in-the-Middle dilution modeling to minimize **`Joules per Correct Answer`**.
4. **Speculative Async KV Prefetching, Hybrid-SSM Boundary Seeding & Selective Delta Invalidation (`prefetch`, `delta`, `connector`)**:
   - Overlaps CPU retrieval and multi-step agent workflow DAG horizons (`SpeculateAsync`) with energy-conserving (`p * E_saved > E_spec`) `L2 -> L1 -> L0` snapshot restoration (`POST /slots/{id}?action=restore`) and one-time Turn-1 `n_predict=0` Hybrid Recurrent SSM Zone-A boundary seeding (charging Turn-1 seed tokens strictly without self-hit inflation), suppressing speculation under Unified Memory (`UMA`) active-decode contention.
   - Applies **Salsa Early Cutoff** (`0` KV blocks invalidated when metadata edits do not alter rendered tokens or execution salt) and fails closed to exact causal block-boundary truncation whenever downstream reasoning reaches `>= 250` tokens, trailing `[QUERY]` spans risk semantic shadowing, RoPE positions shift, or Hybrid Recurrent SSM layers are present.

---

## Architecture

```mermaid
flowchart LR
    Query["Query / Agent Step"] --> Store["store: Zero-Copy Generational mmap BM25F + Allen Bi-Temporal Closure"]
    Query --> Prefetch["prefetch: SpeculateAsync Overlap & Energy-Conserving Gate"]
    Store --> Planner["planner: Kahn Topological 2-Zone Prefix-Trie & Dinkelbach 11-Budget Solver"]
    KVTier["kvtier: L0 VRAM Epochs / L1 DRAM / L2 NVMe (.skkv) + S3-FIFO Tree Knapsack DP"] <--> Planner
    KVTier <--> Prefetch
    Delta["delta: Salsa Early Cutoff, Query-Shadowing Guard & <250-tok Gate"] --> KVTier
    Planner --> Conn["connector: Unified /apply-template + /completion Integer-Token Multi-Slot Client"]
    Prefetch --> Conn
```

### Package Layout

| Package | Responsibility |
|---|---|
| `kvtier` | 3-tier (`L0_VRAM`, `L1_DRAM`, `L2_NVME`) KV manager, atomic slot `epoch` state machine, `.skkv` framing, affine Roofline break-even physics, and post-order Tree-Knapsack DP `S3-FIFO` eviction |
| `store` | OS-native generational zero-copy `mmap` index (`SKIDX002`), kernel FD locking (`LockFileEx`/`flock`), `BinaryFuse8`, `Elias-Fano`, tie-safe `Block-Max WAND`, bilingual/code tokenizer, and Allen bi-temporal exception-closed ledger |
| `connector` | Unified `/apply-template` + `/completion` integer-token `llama-server` client (`/props`, `/slots`, `/tokenize`, slot `save`/`restore`/`erase` with HTTP 501 flush fallback, DNS-rebinding & path-smuggling SSRF guards) and deterministic mock runtime |
| `planner` | Demand-sliced `PreparedFormatCache`, dual-regime canonical cluster-prefix & recency-tail 2-zone framing, boilerplate-subtracted multi-slot routing, and Pareto-pruned 11-budget Dinkelbach `Joules/Correct` solver |
| `prefetch` | Workflow DAG step-horizon lookahead and byte-capped, energy-conserving async speculative KV prefetching (`SpeculateAsync`) with UMA decode-contention suppression |
| `delta` | Salsa early-cutoff token/salt signature check, `[QUERY]` semantic-shadowing guard, chained block-hash subtree invalidation, and `<250`-token / Hybrid-SSM fail-closed delta recomputation planner |
| `bench` | 10-suite deterministic adversarial falsification harness (`sakiyomi bench`) |
| `cmd/sakiyomi` | Standalone CLI (`v0.4.1`) and zero-daemon-tax persistent `stdio` JSONL `rpc` stream (`~1.44 ms` roundtrip search over 625-fact corpus, memoized `/props` & session-coalesced tier persistence) |

---

## Build & Quickstart

Requires **Go 1.26+** (`0` external module dependencies; `CGO_ENABLED=0` across Linux, macOS, and Windows).

```bash
CGO_ENABLED=0 go build -o sakiyomi ./cmd/sakiyomi

# 1. Run built-in 10-suite deterministic falsification & invariant verification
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
./sakiyomi query --workdir ./workspace --llama-url http://127.0.0.1:8080 --query "Who owns ProjectAlpha?" --budget 512 --json

# 6. Persistent zero-spawn-overhead JSONL stdio RPC session (0 W idle when closed, ~0.80 ms/op when open)
printf '{"id":"1","op":"ping"}\n{"id":"2","op":"search","query":"ProjectAlpha Owner"}\n{"id":"3","op":"quit"}\n' | ./sakiyomi rpc --workdir ./workspace
```

### Basalt (single slot)

Point `--llama-url` at the server root. The connector detects Basalt via `/props` and sends exact token IDs in a one-chunk NDJSON request to `/v1/completions/stream`. The server must expose `/slots`, `/apply-template` and `/tokenize` too. A gateway exposing only chat completions is insufficient.

On Basalt 0.11, a zero generation limit means the remaining context. A warm-up therefore allows **one** output token and discards its text. The server reports prompt totals and reuse counts. Per-phase timings are unavailable (zero in the CLI). Unknown KV precision is labeled `unknown`. Numeric slot pinning is limited to slot 0 on a single-slot server. The connector disables llama.cpp snapshot actions in capability planning.

### Exit Code Contract

| Exit Code | Meaning |
|---:|---|
| `0` | Success (`status: "ok"`) |
| `2` | Usage, schema validation, path-traversal, or SSRF guard rejection |
| `3` | Fail-closed evidence withholding (`budget < K_min` or hidden cross-scope mandatory exception) |
| `4` | Integrity or quarantine failure (`.skidx` / `.skkv` checksum mismatch, quarantined slot, failed bench) |
| `5` | Inference runtime communication or I/O failure |

---

## Measured Hardware Benchmarks (`v0.4.1` — 3,168 Live Hardware Evaluations)

Evaluated under a strict apples-to-apples fairness protocol on an expanded **625-fact / 637-revision** 8-domain bilingual technical + Allen bi-temporal + 2-hop exception-closure + associative multi-hop benchmark (`~13.3k` retrieved full-context tokens, **3,168 live LLM/engine evaluations** across **64 multi-turn QA queries on RTX 3090** [8 topic sessions × 8 turns: 56 answerable + 8 mandatory abstention, served in two 4-tenant concurrent round-robin waves `Wave A: S1..S4 × 8` and `Wave B: S5..S8 × 8` over 4 GPU slots] and **24 multi-turn QA queries on Unified-Memory ARM64** [8 sessions × 3 turns: 21 answerable + 3 mandatory abstention]):
- All baseline chunks are pre-tokenized *outside* the `100 ms` `nvidia-smi` power measurement window (`0` extra `/tokenize` HTTP calls during baseline power integration), formatted with explicit `[valid_from..valid_to]` temporal intervals and cross-scope notices, ranked by IDF-weighted BM25 with newest-`valid_from` tie-breaking, and given oracle 4-slot session hints (`slot_hint = 0..3`) — whereas **`sakiyomi` receives zero slot hints** and routes/evicts all 8 sessions across 4 GPU slots autonomously via boilerplate-subtracted LCP + 4-way `(UpdatedAtUnixMs, Epoch)` LRU replacement.
- `Dinkelbach auto` is measured *first* on cold runtime caches, all GPU KV slots and workspace tier states are physically flushed between every `(pipeline, budget)` sweep, and paired statistical significance is verified via **1,000-resample session-stratified bootstrap 95% confidence intervals** across the 8 session clusters.

### 1. Discrete GPU Workstation (`RTX 3090 24 GB PCIe 4.0`, Hybrid Gated-DeltaNet + GQA 35B MoE, 4 Slots, INT8 `q8_0` KV — 64 Queries × 45 Sweeps = 2,880 Live Evaluations)

| Budget | `sakiyomi` Acc (`Ans`/`Abs`) | `sakiyomi` `T_reuse / T_total` | `sakiyomi` TTFT P50 | **`sakiyomi` `J / Correct`** | Standard Unaligned RAG `J / Correct` (Acc, `T_reuse%`) | Prefix-Oblivious Compress `J / Correct` (Acc) | Cold Full Prefill `J / Correct` (Acc) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `12.5%` (`0%`/`100%`) | `0.0 / 0.0` (fail-closed) | `0.0 ms` | `6.4 J`* | `494.4 J` (`12.5%`, `0.0%`) | `584.3 J` (`12.5%`) | `510.6 J` (`12.5%`) |
| `32` | `12.5%` (`0%`/`100%`) | `0.0 / 0.0` (`< K_min`) | `0.0 ms` | `5.6 J`* | `364.3 J` (`14.1%`, `63.4%`) | `373.4 J` (`14.1%`) | `471.2 J` (`14.1%`) |
| `64` | `20.3%` (`8.9%`/`100%`) | `8.7 / 23.1` (`37.8%`) | `163.2 ms` | **`68.2 J`** | `184.5 J` (`64.1%`, `5.4%`) | `184.2 J` (`67.2%`) | `184.4 J` (`64.1%`) |
| `128` | `65.6%` (`60.7%`/`100%`) | `40.5 / 159.7` (`25.4%`) | `255.1 ms` | `161.3 J` | `157.6 J` (`87.5%`, `5.3%`) | `158.1 J` (`89.1%`) | `157.5 J` (`87.5%`) |
| `256` | `98.4%` (`98.2%`/`100%`) | `49.2 / 291.7` (`16.9%`) | `291.6 ms` | `159.8 J` | `154.5 J` (`98.4%`, `0.0%`) | `158.5 J` (`100%`) | `152.8 J` (`98.4%`) |
| **`512`** | **`100.0%` (`100%`/`100%`)** | **`159.2 / 509.4` (`31.2%`)** | **`321.1 ms`** | **`174.2 J`** | `171.0 J` (`98.4%`, `0.0%`) | `169.7 J` (`100%`) | `169.2 J` (`98.4%`) |
| **`1024`** | `98.4%` (`98.2%`/`100%`) | **`359.4 / 966.4` (`37.2%`)** | **`274.4 ms`** | **`173.1 J`** | `199.1 J` (`98.4%`, `0.0%`) | `204.5 J` (`100%`) | `195.2 J` (`98.4%`) |
| **`2048`** | **`100.0%` (`100%`/`100%`)** | **`809.8 / 1,950.6` (`41.5%`)** | **`310.2 ms`** | **`211.2 J`** | `264.4 J` (`100%`, `2.6%`) | `278.7 J` (`100%`) | `272.5 J` (`98.4%`) |
| **`4096`** | **`100.0%` (`100%`/`100%`)** | **`2,454.3 / 3,836.0` (`64.0%`)** | **`291.9 ms`** | **`248.0 J`** | `412.9 J` (`96.9%`, `2.4%`) | `420.8 J` (`100%`) | `418.0 J` (`96.9%`) |
| **`8192`** | **`100.0%` (`100%`/`100%`)** | **`5,408.0 / 7,611.1` (`71.1%`)** | **`293.3 ms`** | **`340.3 J`** | `686.3 J` (`100%`, `3.5%`) | `717.3 J` (`100%`) | `700.9 J` (`100%`) |
| `Full` | **`100.0%` (`100%`/`100%`)** | `819.6 / 13,306.3` (`6.2%`) | `3,280.3 ms` | `1,265.4 J` | `1,016.3 J` (`96.9%`, `3.6%`) | `1,029.9 J` (`100%`) | `1,126.0 J` (`95.3%`) |
| **`auto` (Dinkelbach)** | **`100.0%` (`100%`/`100%`)** | **`150.8 / 445.7` (`33.8%`)** | **`258.4 ms`** | **`152.3 J` (Global Best — `7.39x` vs Cold Full)** | — | — | — |

*\*At `B=0` and `B=32 (< K_min)`, `sakiyomi` deterministically withholds answerable queries (`0` LLM calls, `0.0%` stale contamination across all budgets, `100%` abstention safety). Across 2,880 evaluations and 1,000 session-cluster paired bootstrap resamples:*
- **`Dinkelbach auto` (`152.3 J`, `64/64 = 100.0%`)** achieves the global minimum `Joules / Correct` across all pipelines and viable budgets — **`7.39x` better than `Cold Full Prefill` (95% CI: `[6.54x, 8.20x]`, `+4.69%` higher accuracy, `97.1%–98.2%` fewer prefilled tokens)** and **`6.67x` better than `Standard Unaligned RAG Full` (95% CI: `[5.80x, 7.56x]`, `+3.12%` higher accuracy)**.
- **Multi-Tenant `2k–8k` KV Reuse Advantage**: Under concurrent 4-tenant interleaving + 8-session LRU slot rotation, `sakiyomi` achieves **`1.25x` lower JCA at `B=2048` (95% CI: `[1.09x, 1.45x]`)**, **`1.67x` lower JCA + `+3.12%` higher accuracy at `B=4096` (`64.0%` KV reuse, `291.9 ms` TTFT)**, and **`2.02x` lower JCA at `B=8192` (`71.1%` KV reuse, `293.3 ms` TTFT; 95% CI: `[1.67x, 2.53x]` vs Standard RAG and `[1.67x, 2.57x]` vs Cold Prefill)**.

### 2. Physical GPU VRAM (`-ngl 99`) `--slot-save-path` Snapshot Restore & Hybrid-SSM Think-Time Pre-Warm (`RTX 3090`)

- **Physical PCIe/NVMe -> GPU VRAM KV Tensor Restore (`sakiyomi prefetch --snapshot` after full dual-slot `action=erase`)**:
  - `422` tokens (`107.5 MiB` `q8_0` KV): **`70.1 ms`** restore vs. `325.9 ms` cold prefill (**`4.65x` speedup**, `12.87 Gbps`, `post_restore_verified_cache_n = 422 / 422`).
  - `1,766` tokens (`180.1 MiB` `q8_0` KV): **`167.2 ms`** restore vs. `594.6 ms` cold prefill (**`3.56x` speedup**, `9.04 Gbps`, `post_restore_verified_cache_n = 1,766 / 1,766`).
  - `3,609` tokens (`210.8 MiB` `q8_0` KV): **`172.9 ms`** restore vs. `1,101.0 ms` cold prefill (**`6.37x` speedup**, `10.23 Gbps`, `post_restore_verified_cache_n = 3,609 / 3,609`).
- **Hybrid Recurrent SSM (`Gated-DeltaNet`) BPE-Exact Zone-A Inter-Turn Pre-Warm**:
  - Pre-warming `ZoneA + "\n[QUERY]\n"` with `n_predict=0` achieves **`97.0%–99.4%` physical KV+SSM reuse** and **`2.88x` (`277.3 -> 96.2 ms` @ `700 tok`), `5.17x` (`453.3 -> 87.7 ms` @ `1,921 tok`), and `10.82x` (`874.8 -> 80.8 ms` @ `3,757 tok`) foreground TTFT speedups**.

### 3. Unified-Memory ARM64 Workstation (`Linux aarch64`, 128 GB Unified LPDDR5X, MLA 262k Context — 24 Queries × 12 Sweeps = 288 Live Evaluations)

| Budget | Accuracy (`Ans`/`Abs`) | Avg `T_total` | Avg `T_reuse` | TTFT P50 | Avg Board Power | **`Joules / Correct`** |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `12.5%` (`0%`/`100%`) | `0.0` | `0.0` | `0.0 ms` | `53.3 W` | `2.2 J`* |
| `32` | `12.5%` (`0%`/`100%`) | `0.0` | `0.0` | `0.0 ms` | `45.4 W` | `1.9 J`* |
| `64` | `16.7%` (`4.8%`/`100%`) | `25.2` | `0.0` | `1,081.7 ms` | `50.8 W` | `77.9 J` |
| `128` | `62.5%` (`57.1%`/`100%`) | `150.6` | `0.0` | `1,129.7 ms` | `54.7 W` | `113.6 J` |
| `256` | `95.8%` (`95.2%`/`100%`) | `274.5` | `0.0` | `1,471.9 ms` | `54.8 W` | `117.6 J` |
| **`512`** | **`100.0%` (`100%`/`100%`)** | **`491.8`** | **`50.9` (`10.3%`)** | **`2,223.6 ms`** | **`42.9 W`** | **`150.4 J` (`21.3x` reduction vs `Full`)** |
| **`1024`** | **`100.0%` (`100%`/`100%`)** | **`952.1`** | **`221.6` (`23.3%`)** | **`4,065.9 ms`** | `40.8 W` | **`212.0 J`** |
| **`2048`** | **`100.0%` (`100%`/`100%`)** | **`1,934.8`** | **`201.6` (`10.4%`)** | **`7,682.4 ms`** | `55.1 W` | **`405.7 J`** |
| **`4096`** | **`100.0%` (`100%`/`100%`)** | **`3,800.4`** | **`914.1` (`24.1%`)** | `14,452.5 ms` | `60.3 W` | **`674.0 J`** |
| **`8192`** | **`100.0%` (`100%`/`100%`)** | **`7,560.1`** | **`1,935.1` (`25.6%`)** | `29,170.5 ms` | `62.9 W` | **`1,337.1 J`** |
| `Full` | `87.5%` (`85.7%`/`100%`) | `11,093.2` | `0.0` (`0.0%`) | `51,928.1 ms` | `64.0 W` | `3,203.0 J` (Lost-in-the-Middle dilution) |
| **`auto` (Dinkelbach)** | **`100.0%` (`100%`/`100%`)** | **`421.5`** | **`36.3` (`8.6%`)** | **`1,786.3 ms`** | **`51.6 W`** | **`121.7 J` (`26.32x` vs `Full` / `-19.1%` vs `B=512`)** |

*\*On the 24-query 8-domain suite, fixed `B=256` misses 2-hop exception closure (`23/24 = 95.8%`) while fixed `Full` (`11.1k` tokens) suffers real Lost-in-the-Middle degradation (`21/24 = 87.5%`, `3,203.0 J`). `Dinkelbach auto` adaptively expands budgets only on multi-hop/exception queries, achieving **`24/24 = 100.0%` accuracy at `121.7 J / Correct` (`26.32x` lower energy and `29.1x` faster TTFT than `Full`, and `19.1%` lower energy than the cheapest `100%`-accurate fixed budget `B=512`)**.*

---

# sakiyomi（日本語）

**凍結LLM向け 3階層KVキャッシュ・レジデンシ管理（`L0 VRAM / L1 DRAM / L2 NVMe`）・非同期KV先読み・ゼロコピー `mmap` 検索・Dinkelbach法 `Joules per Correct Answer` 最小化エンジン**

---

## 概要

従来のRAGや長期記憶システムは「入力テキスト文字数の削減」のみに注目しがちであり、クエリ依存の先頭圧縮によってマルチターンのKVプレフィックス一致を破壊して毎回GPU Prefill再計算（`T_new`）を発生させるか、逆に巨大文脈をキャッシュ常駐させてDecodeステップ毎のHBM/LPDDR5Xメモリ帯域税を肥大化させるというトレードオフを抱えていました。

**`sakiyomi`（先読み）** は、外部依存ゼロの Go 1.26 単一静的バイナリ（`CGO_ENABLED=0`、MITライセンス）として、**ゼロコピー高速検索・二時制長期記憶・キャッシュ親和型コンテキスト圧縮・3階層KVキャッシュ制御・推論消費ジュール**を一体最適化するエンジンです。

### 主要機能（`v0.4.1`）

1. **3階層KVキャッシュ管理と単調エポック隔離状態機械（`kvtier`）**:
   - `L0_VRAM`（GPU推論スロット）、`L1_DRAM`（ホストRAMブロック／スナップショット領域）、`L2_NVME`（重複 `fsync` 排除・ロック外一時書込済みの `CRC32` + `SHA-256` + モデル/テンプレート/量子化/スコープ `ExecutionSalt` 付き `.skkv` 永続ストア）を一元管理します。
   - アトミックな空きスロット確保（`ClaimIdleStagingSlot`）と単調増加 `epoch` リース（`ABSENT -> STAGING(epoch) -> READY(epoch)` または `QUARANTINED`）、および `Slot 0` を含む全スロット公平な4ウェイ `(UpdatedAtUnixMs, Epoch)` LRU退避により、多セッション巡回時の縮退と非同期復元時のTOCTOU競合を遮断します。
   - 定常状態でも走査汚染に強い **`S3-FIFO`** と **後順走査による厳密な祖先閉包木構造ナップサック動的計画法（Tree-Knapsack DP）** を統合し、親子ノードの節約量二重計上や `L0` 常駐中の `L1` 重複コピー過大評価を排除します。
2. **世代管理ゼロコピー `mmap` 索引（`SKIDX002`）とAllen区間分割二時制記憶（`store`）**:
   - OSカーネルファイルロック（Windows `LockFileEx` / POSIX `flock`）と世代番号付き不変 `mmap` セグメントにより、並列更新中も安全に動作する **Binary Fuse 8** フィルタ＋**Elias-Fano** 圧縮ポスティング＋`L0/L1/L2` 所在ボーナス連動 **Block-Max WAND**（日英・コード識別子対応 `BM25F`、全件走査との top-k 乖離 `0`、625事実コーパスでの `stdio-rpc` 往復平均 `1.44 ms`）を提供します。
   - 完全なAllen区間分割（左右残余区間の自動生成）による不変 `RevisionDigest` 二時制台帳、伝播スコア（`EffectiveScores`）付き1ホップ連想グラフ展開、および2ホップ以上の推移的必須例外が権限外スコープに存在する場合のフェイルクローズ保留（`Closure(S) ⊆ S`）を保証します。
3. **需要スライス遅延トークン化・クラスタ基準二相Zone-A編成・パレート枝刈り Dinkelbach 最適化（`planner`）**:
   - `/apply-template` と整数トークン配列 `/completion` による統一トークン空間上で、正効用スライスのみを先行トークン化する需要スライス型 `PreparedFormatCache`（メモリ内レジデンシ順序評価で追加 `/tokenize` RPC ゼロ）と、非コアクラスタ基準スコア（`clusterRefSc`）による3帯域分離＋二相編成（共有クラスタ正規順序を先頭、対象エンティティを `[QUERY]` 直前のRecency末尾へ配置）により、**異エンティティ間の高いKVプレフィックス共有と長文脈 Lost-in-the-Middle 回避**を同時に達成します。
   - 共通システム定型文のみの一致による `Slot 0` へのトラフィック縮退を防ぐ **定型文減算型マルチスロット自律LCPルーティング（スロットヒント不要）** と、正効用証拠の充足時点で支配される高予算ノイズ評価を打ち切る **パレート早期枝刈り付き11段階予算 Dinkelbach 法** により **`Joules per Correct Answer`** を大域最小化します。
4. **検索並列の非同期KVプリフェッチ・Turn-1 Hybrid-SSM境界シード・差分無効化（`prefetch`, `delta`, `connector`）**:
   - CPU検索と並行する `SpeculateAsync` および Hybrid Recurrent SSM 向けの自己ヒット除外会計付き Turn-1 `n_predict=0` Zone-A境界チェックポイント確立（`88..12,000` tok 対応、`HasUsableCheckpoint` で冗長再シードを抑止）を実行し、統合メモリ（UMA）デコード稼働中は帯域競合を自動抑止します。
   - 知識更新時は **Salsa型早期打ち切り** に加え、末尾 `[QUERY]` スパンの意味遮蔽（Semantic Shadowing）検知・下流推論距離 `250` トークン境界・Hybrid Recurrent SSM 接合禁止ゲートに基づき安全にブロック分岐を切り詰めます。

---

## 実機ベンチマーク結果サマリ（`v0.4.1` 拡張3,168評価・公平比較プロトコル）

- **RTX 3090（24 GB PCIe 4.0、4スロット、8ドメイン625事実・64問×45スイープ＝2,880実機評価、1,000回セッション層化ブートストラップ95%信頼区間）**:
  - ベースライン側にオラクル4スロットヒントを与える一方、`sakiyomi` は**スロットヒント一切なしの自律ルーティング**で2ウェーブの4並列テナント交互クエリ（`Wave A: S1..S4 × 8`, `Wave B: S5..S8 × 8`）を処理し、**`Dinkelbach auto` で `100.0%`（64/64）正答・旧値汚染 `0.0%`・KV再利用 `33.8%`・TTFT P50 `258.4 ms` にて全方式・全有効予算最小の `152.3 J/correct`** を達成（Cold Full `1,126.0 J` / `95.3%` 比 **`7.39倍` 省エネ［95% CI: `6.54x〜8.20x`］・`+4.69%` 精度向上**、標準非整列RAG Full `1,016.3 J` / `96.9%` 比 **`6.67倍` 省エネ［95% CI: `5.80x〜7.56x`］**）。
  - `2k〜8k` 長文脈マルチテナント環境でも、`B=2048` で **`211.2 J`（標準RAG比 `1.25倍` 省エネ［95% CI: `1.09x〜1.45x`］）**、`B=4096` で **KV再利用 `64.0%`・TTFT P50 `291.9 ms`・`248.0 J`（標準RAG `412.9 J` / `96.9%` 比 `1.67倍` 省エネ＋精度向上）**、`B=8192` で **KV再利用 `71.1%`・TTFT P50 `293.3 ms`・`340.3 J`（標準RAG `686.3 J` 比 `2.02倍` 省エネ［95% CI: `1.67x〜2.53x`］）** を実証しました。
  - 実GPU VRAM（`-ngl 99 --slot-save-path`）での両スロット消去後 `sakiyomi prefetch --snapshot` 物理復元にて、`3,609 tok`（`210.8 MiB`）を **`172.9 ms`** で復元（Cold Prefill `1,101.0 ms` 比 **`6.37倍高速化`**、復元後 `cache_n = 3,609 / 3,609`）。Hybrid Recurrent SSM ターン間 `n_predict=0` 先読みでも **`97.0%〜99.4%` の実KV+SSM再利用**と **`2.88倍〜10.82倍` の前面TTFT高速化**（`3,757 tok` 時 `874.8 ms -> 80.8 ms`）を確認。
- **統合メモリ ARM64 ワークステーション（`Linux aarch64`、128 GB Unified LPDDR5X、MLA 262k文脈、24問×12予算＝288実機評価）**:
  - ネイティブ `linux/arm64` バイナリで内蔵10反証スイート全通過（`10/10`）。固定 `B=256` が2ホップ例外で `95.8%`（23/24）、固定 `Full`（`11.1k` tok）が Lost-in-the-Middle 希釈で `87.5%`（21/24・`3,203.0 J/correct`）へ低下する中、**`Dinkelbach auto` は全問正解 `100.0%`（24/24）・旧値汚染 `0.0%`・`121.7 J/correct`（`Full` 比 `26.32倍` 省エネ・TTFT `29.1倍` 高速、100%正答の最小固定予算 `B=512` `150.4 J` 比でも `-19.1%` 省エネ）** を達成しました。

---

## ビルドと基本的な使い方

```bash
CGO_ENABLED=0 go build -o sakiyomi ./cmd/sakiyomi

# 10系統の決定論的反証テストスイート実行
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
./sakiyomi query --workdir ./workspace --llama-url http://127.0.0.1:8080 --query "ProjectAlpha の現在の担当者は？" --budget 512 --json
```

---

### Basaltに接続する場合

`--llama-url` にBasalt本体のベースURLを渡します。チャット専用のプロキシ経由では必要なAPIを呼べません。Basalt 0.11の単一スロットでは、先読み時の生成上限を1トークンにして出力を破棄します。0を指定すると残りの文脈が生成上限になるためです。再利用数はサーバーの応答から取得します。TTFTなどの区間別時間は取得できないため、CLIの0は未計測を表します。スロットの保存と復元は無効です。

## ライセンス

[MIT License](LICENSE) © 2026 RNA4219
