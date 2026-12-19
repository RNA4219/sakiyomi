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
3. **2-Zone Topological Prefix-Trie Ordering & Dinkelbach 11-Budget Optimizer (`planner`)**:
   - Separates **Zone A (Query-Agnostic Canonical Immutable Prefix Slots)** from **Zone B (Query-Adaptive Lossless Delta Tail)** across `fact_dsl`, header-amortized `tsv`, and `prose` using a shared `O(G)` `PreparedFormatCache`.
   - Orders blocks internally via deterministic **Kahn Topological Sort** over chronological and `rule -> exception` dependencies, aligns Zone A prefixes to live `L0 > L1 > L2` residency without `[QUERY]` BPE boundary bleed, and operates in a unified `/apply-template` + `/completion` integer-token space.
   - Solves iterative **Dinkelbach Fractional Programming** across an 11-step context budget ladder (`0, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, Full`) with rank-discounted utility and Lost-in-the-Middle dilution modeling to minimize **`Joules per Correct Answer`**.
4. **Speculative Async KV Prefetching & Selective Delta Invalidation (`prefetch`, `delta`, `connector`)**:
   - Overlaps CPU retrieval and multi-step agent workflow DAG horizons (`SpeculateAsync`) with energy-conserving (`p * E_saved > E_spec`) `L2 -> L1 -> L0` snapshot restoration (`POST /slots/{id}?action=restore`) or inter-turn `n_predict=0` Zone-A anchor pre-warming, suppressing speculation under Unified Memory (`UMA`) active-decode contention.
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
| `planner` | `O(G)` `PreparedFormatCache`, Kahn-topological 2-zone canonical framing, lossless format auto-switching (`fact_dsl` / `tsv` / `prose`), and 11-budget iterative Dinkelbach `Joules/Correct` solver |
| `prefetch` | Workflow DAG step-horizon lookahead and byte-capped, energy-conserving async speculative KV prefetching (`SpeculateAsync`) with UMA decode-contention suppression |
| `delta` | Salsa early-cutoff token/salt signature check, `[QUERY]` semantic-shadowing guard, chained block-hash subtree invalidation, and `<250`-token / Hybrid-SSM fail-closed delta recomputation planner |
| `bench` | 8-suite deterministic adversarial falsification harness (`sakiyomi bench`) |
| `cmd/sakiyomi` | Standalone CLI (`v0.2.0`) and zero-daemon-tax persistent `stdio` JSONL `rpc` stream with automatic out-of-band ledger reload |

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
./sakiyomi query --workdir ./workspace --llama-url http://127.0.0.1:8080 --query "Who owns ProjectAlpha?" --budget 512 --json

# 6. Persistent zero-spawn-overhead JSONL stdio RPC session (0 W idle when closed, ~1.1 ms/op when open)
printf '{"id":"1","op":"ping"}\n{"id":"2","op":"search","query":"ProjectAlpha Owner"}\n{"id":"3","op":"quit"}\n' | ./sakiyomi rpc --workdir ./workspace
```

### Exit Code Contract

| Exit Code | Meaning |
|---:|---|
| `0` | Success (`status: "ok"`) |
| `2` | Usage, schema validation, path-traversal, or SSRF guard rejection |
| `3` | Fail-closed evidence withholding (`budget < K_min` or hidden cross-scope mandatory exception) |
| `4` | Integrity or quarantine failure (`.skidx` / `.skkv` checksum mismatch, quarantined slot, failed bench) |
| `5` | Inference runtime communication or I/O failure |

---

## Measured Hardware Benchmarks (`v0.2.0`)

Evaluated under a strict apples-to-apples fairness protocol on a **297-record** bilingual technical + bi-temporal + exception-closure corpus (`~13.4k` full-context tokens, 16 multi-turn QA queries across 4 sessions: 14 answerable + 2 mandatory abstention):
- All baseline chunks are pre-tokenized *outside* the `100 ms` `nvidia-smi` power measurement window (`0` extra `/tokenize` HTTP calls during baseline power integration) and ranked by IDF-weighted BM25 with newest-`valid_from` tie-breaking across the identical 4-slot server pool and `/apply-template` + `/completion` unified token space.
- All GPU KV slots and workspace tier states are physically flushed between every `(pipeline, budget)` sweep (`0` cross-budget KV leakage).

### 1. Discrete GPU Workstation (`RTX 3090 24 GB PCIe 4.0`, Hybrid Gated-DeltaNet + GQA 35B MoE, 4 Slots, INT8 `q8_0` KV)

| Budget | `sakiyomi` Acc (`Ans`/`Abs`) | `sakiyomi` `T_reuse / T_total` | `sakiyomi` TTFT P50 | **`sakiyomi` `J / Correct`** | Standard Unaligned RAG `J / Correct` (Acc, `T_reuse%`) | Prefix-Oblivious Compress `J / Correct` (Acc) | Cold Full Prefill `J / Correct` (Acc) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `12.5%` (`0%`/`100%`) | `0.0 / 0.0` (fail-closed) | `0.0 ms` | `10.7 J`* | `547.8 J` (`12.5%`, `0.0%`) | `565.7 J` (`12.5%`) | `529.7 J` (`12.5%`) |
| `32` | `12.5%` (`0%`/`100%`) | `0.0 / 0.0` (`< K_min`) | `0.0 ms` | `26.1 J`* | `425.2 J` (`18.8%`, `0.0%`) | `485.1 J` (`18.8%`) | `392.8 J` (`18.8%`) |
| `64` | `31.3%` (`21%`/`100%`) | `0.0 / 61.4` (`0.0%`) | `154.2 ms` | **`88.7 J`** | `177.5 J` (`68.8%`, `0.0%`) | `177.4 J` (`68.8%`) | `168.7 J` (`68.8%`) |
| `128` | `75.0%` (`71%`/`100%`) | `0.0 / 157.2` (`0.0%`) | `168.3 ms` | **`132.0 J`** | `162.2 J` (`87.5%`, `5.1%`) | `150.5 J` (`87.5%`) | `157.7 J` (`87.5%`) |
| `256` | `93.8%` (`93%`/`100%`) | `0.0 / 285.2` (`0.0%`) | `193.4 ms` | **`146.3 J`** | `149.6 J` (`100%`, `0.0%`) | `157.2 J` (`100%`) | `146.2 J` (`100%`) |
| **`512`** | **`100.0%` (`100%`/`100%`)** | **`163.3 / 493.9` (`33.1%`)** | **`233.6 ms`** | **`143.6 J` (Global Best @ 100%)** | `171.0 J` (`100%`, `0.0%`) | `171.1 J` (`100%`) | `165.7 J` (`100%`) |
| `1024` | `93.8%` (`93%`/`100%`) | `0.0 / 951.9` (`0.0%`) | `332.7 ms` | **`189.7 J`** | `205.2 J` (`100%`, `0.0%`) | `202.7 J` (`100%`) | `196.2 J` (`100%`) |
| `2048` | `93.8%` (`93%`/`100%`) | `22.2 / 1,852.4` (`1.2%`) | `562.0 ms` | `289.4 J` | `284.6 J` (`100%`, `0.0%`) | `282.5 J` (`100%`) | `277.3 J` (`100%`) |
| `4096` | **`100.0%` (`100%`/`100%`)** | `143.4 / 3,629.3` (`4.0%`) | `1,025.5 ms` | `460.5 J` | `415.3 J` (`100%`, `1.9%`) | `408.9 J` (`100%`) | `420.4 J` (`100%`) |
| `8192` | `93.8%` (`93%`/`100%`) | `2,324.0 / 7,219.1` (`32.2%`) | `1,585.5 ms` | `726.1 J` | `547.9 J` (`100%`, `25.8%`) | `570.9 J` (`100%`) | `704.7 J` (`100%`) |
| `Full` | **`100.0%` (`100%`/`100%`)** | `1,927.3 / 12,630.4` (`15.3%`) | `3,524.4 ms` | `1,166.4 J` | `646.3 J` (`100%`, `46.3%`) | `1,062.9 J` (`100%`) | `1,074.1 J` (`100%`) |
| **`auto` (Dinkelbach)** | **`93.8%` (`93%`/`100%`)** | `18.4 / 733.7` (`2.5%`) | **`329.0 ms`** | **`265.4 J` (`4.05x` vs Cold Full)** | — | — | — |

*\*At `B=0` and `B=32 (< K_min)`, `sakiyomi` deterministically withholds answerable queries (`0` LLM calls, `0%` stale/hallucinated answers, `100%` abstention safety).*

### 2. Physical GPU VRAM (`-ngl 99`) `--slot-save-path` Snapshot Restore & Hybrid-SSM Think-Time Pre-Warm (`RTX 3090`)

- **Physical PCIe/NVMe -> GPU VRAM KV Tensor Restore (`sakiyomi prefetch --snapshot` after full dual-slot `action=erase`)**:
  - `422` tokens (`107.5 MiB` `q8_0` KV): **`74.6 ms`** restore vs. `115.6 ms` cold prefill (**`1.55x` speedup**, `12.09 Gbps`, `post_restore_verified_cache_n = 422 / 422`).
  - `1,766` tokens (`180.1 MiB` `q8_0` KV): **`131.4 ms`** restore vs. `316.1 ms` cold prefill (**`2.41x` speedup**, `11.50 Gbps`, `post_restore_verified_cache_n = 1,766 / 1,766`).
  - `3,609` tokens (`210.8 MiB` `q8_0` KV): **`154.6 ms`** restore vs. `567.4 ms` cold prefill (**`3.67x` speedup**, `11.44 Gbps`, `post_restore_verified_cache_n = 3,609 / 3,609`).
- **Hybrid Recurrent SSM (`Gated-DeltaNet`) BPE-Exact Zone-A Inter-Turn Pre-Warm**:
  - Because recurrent SSM layers cannot rewind post-decode state to arbitrary uncheckpointed mid-prompt tokens, `sakiyomi` pre-warms `ZoneA + "\n[QUERY]\n"` with `n_predict=0` during inter-turn think-time, achieving **`97.0%–99.4%` physical KV+SSM reuse** and **`2.53x` (`251.9 -> 99.6 ms` @ `700 tok`), `5.32x` (`447.5 -> 84.1 ms` @ `1,921 tok`), and `9.57x` (`869.0 -> 90.8 ms` @ `3,757 tok`) foreground TTFT speedups**.

### 3. Unified-Memory ARM64 Workstation (`Linux aarch64`, 128 GB Unified LPDDR5X, MLA 262k Context, Continuous `100 ms` Power Sampling)

| Budget | Accuracy (`Ans`/`Abs`) | Avg `T_total` | Avg `T_reuse` | TTFT P50 | Avg Board Power | **`Joules / Correct`** |
|---:|---:|---:|---:|---:|---:|---:|
| `64` | `37.5%` (`29%`/`100%`) | `72.5` | `0.0` | `1,057.9 ms` | `43.8 W` | `111.8 J` |
| `128` | `75.0%` (`71%`/`100%`) | `162.2` | `0.0` | `1,151.6 ms` | `48.1 W` | `108.5 J` |
| `256` | `87.5%` (`86%`/`100%`) | `256.6` | `0.0` | `1,513.9 ms` | `49.2 W` | `121.4 J` |
| **`512`** | **`100.0%` (`100%`/`100%`)** | **`489.0`** | **`33.2` (`6.8%`)** | **`2,177.6 ms`** | **`51.8 W`** | **`131.7 J` (`20.3x` reduction vs `Full`)** |
| `1024` | `87.5%` (`86%`/`100%`) | `935.2` | `0.0` | `4,097.9 ms` | `55.3 W` | `255.9 J` |
| `2048` | `87.5%` (`86%`/`100%`) | `1,829.2` | `0.0` | `7,313.1 ms` | `57.6 W` | `484.0 J` |
| `4096` | `100.0%` (`100%`/`100%`) | `3,615.0` | `0.0` | `13,927.1 ms` | `59.9 W` | `805.4 J` |
| `8192` | `100.0%` (`100%`/`100%`) | `7,217.8` | `0.0` | `28,574.3 ms` | `62.6 W` | `1,644.1 J` |
| `Full` | `100.0%` (`100%`/`100%`) | `11,284.5` | `0.0` | `42,067.3 ms` | `64.2 W` | `2,677.4 J` |
| **`auto` (Dinkelbach)** | **`87.5%` (`86%`/`100%`)** | **`828.5`** | `0.0` | **`3,825.2 ms`** | **`54.8 W`** | **`256.8 J` (`10.4x` reduction vs `Full`)** |

---

# sakiyomi（日本語）

**凍結LLM向け 3階層KVキャッシュ・レジデンシ管理（`L0 VRAM / L1 DRAM / L2 NVMe`）・非同期KV先読み・ゼロコピー `mmap` 検索・Dinkelbach法 `Joules per Correct Answer` 最小化エンジン**

---

## 概要

従来のRAGや長期記憶システムは「入力テキスト文字数の削減」のみに注目しがちであり、クエリ依存の先頭圧縮によってマルチターンのKVプレフィックス一致を破壊して毎回GPU Prefill再計算（`T_new`）を発生させるか、逆に巨大文脈をキャッシュ常駐させてDecodeステップ毎のHBM/LPDDR5Xメモリ帯域税を肥大化させるというトレードオフを抱えていました。

**`sakiyomi`（先読み）** は、外部依存ゼロの Go 1.26 単一静的バイナリ（`CGO_ENABLED=0`、MITライセンス）として、**ゼロコピー高速検索・二時制長期記憶・キャッシュ親和型コンテキスト圧縮・3階層KVキャッシュ制御・推論消費ジュール**を一体最適化するエンジンです。

### 主要機能（`v0.2.0`）

1. **3階層KVキャッシュ管理と単調エポック隔離状態機械（`kvtier`）**:
   - `L0_VRAM`（GPU推論スロット）、`L1_DRAM`（ホストRAMブロック／スナップショット領域）、`L2_NVME`（ロック外一時書込＋`fsync`済みの `CRC32` + `SHA-256` + モデル/テンプレート/量子化/スコープ `ExecutionSalt` 付き `.skkv` 永続ストア）を一元管理します。
   - アトミックな空きスロット確保（`ClaimIdleStagingSlot`）と単調増加 `epoch` リース（`ABSENT -> STAGING(epoch) -> READY(epoch)` または `QUARANTINED`）により、非同期復元時のTOCTOU競合と遅延コールバック汚染を遮断します。
   - 定常状態でも走査汚染に強い **`S3-FIFO`** と **後順走査による厳密な祖先閉包木構造ナップサック動的計画法（Tree-Knapsack DP）** を統合し、親子ノードの節約量二重計上や `L0` 常駐中の `L1` 重複コピー過大評価を排除します。
2. **世代管理ゼロコピー `mmap` 索引（`SKIDX002`）とAllen区間分割二時制記憶（`store`）**:
   - OSカーネルファイルロック（Windows `LockFileEx` / POSIX `flock`）と世代番号付き不変 `mmap` セグメントにより、並列更新中も安全に動作する **Binary Fuse 8** フィルタ＋**Elias-Fano** 圧縮ポスティング＋`L0/L1/L2` 所在ボーナス連動 **Block-Max WAND**（日英・コード識別子対応 `BM25F`、全件走査との top-k 乖離 `0`）を提供します。
   - 完全なAllen区間分割（左右残余区間の自動生成）による不変 `RevisionDigest` 二時制台帳、1ホップ連想グラフ展開、および推移的必須例外が権限外スコープに存在する場合のフェイルクローズ保留（`Closure(S) ⊆ S`）を保証します。
3. **Kahnトポロジカル2ゾーン編成と11段階予算 Dinkelbach 最適化（`planner`）**:
   - `/apply-template` と整数トークン配列 `/completion` による統一トークン空間上で、`O(G)` `PreparedFormatCache` を用いて **Zone A（クエリ非依存の不変正規化Prefix）** と **Zone B（欠落ゼロの `fact_dsl` / `tsv` / `prose` 高密度差分テール）** を高速評価します。
   - Kahnトポロジカルソートで時系列・`規則 -> 例外` 順序を厳密保持しつつライブ `L0 > L1 > L2` 一致長を最大化し、順位割引効用と Lost-in-the-Middle 希釈ペナルティを組み込んだ11段階予算（`0..8192, Full`）Dinkelbach法で **`Joules per Correct Answer`** を最小化します。
4. **検索並列の非同期KVプリフェッチとクエリ遮蔽防止付き差分無効化（`prefetch`, `delta`, `connector`）**:
   - CPU検索と並行する `SpeculateAsync` およびターン間 `n_predict=0` Zone-A事前チェックポイント化をエネルギー保存則ゲート（`p * E_saved > E_spec`）下で実行し、統合メモリ（UMA）デコード稼働中は帯域競合を自動抑止します。
   - 知識更新時は **Salsa型早期打ち切り** に加え、末尾 `[QUERY]` スパンの意味遮蔽（Semantic Shadowing）検知・下流推論距離 `250` トークン境界・Hybrid Recurrent SSM 接合禁止ゲートに基づき安全にブロック分岐を切り詰めます。

---

## 実機ベンチマーク結果サマリ（`v0.2.0` 公平比較プロトコル）

- **RTX 3090（24 GB PCIe 4.0、4スロット、全スロット予算間フラッシュ・ベースライン事前トークナイズ済）**:
  - `B=512` にて **`100.0%`（16/16）正答・旧値汚染 `0.0%`・実KV再利用 `33.1%`（`163.3 / 493.9 tok`）・全パイプライン中最小の `143.6 J/correct`** を達成（同予算・同正答率の非整列標準RAG `171.0 J/correct`、`0.0%` 再利用に対して消費エネルギーを削減、Cold Full `1,074.1 J/correct` 比 **`7.48倍` 省エネ**）。
  - 実GPU VRAM（`-ngl 99 --slot-save-path`）での両スロット消去後 `sakiyomi prefetch --snapshot` 物理復元にて、`3,609 tok`（`210.8 MiB`）を **`154.6 ms`** で復元（Cold Prefill `567.4 ms` 比 **`3.67倍高速化`**、`11.44 Gbps`、復元後 `cache_n = 3,609 / 3,609`）。
  - Hybrid Recurrent SSM（`Gated-DeltaNet`）モデルに対するターン間 `ZoneA + "\n[QUERY]\n"` `n_predict=0` 先読みにて、**`97.0%〜99.4%` の実KV+SSM再利用**と **`2.53倍〜9.57倍` の前面TTFT高速化**（`3,757 tok` 時 `869.0 ms -> 90.8 ms`）を実証。
- **統合メモリ ARM64 ワークステーション（`Linux aarch64`、128 GB Unified LPDDR5X、MLA 262k文脈、`100 ms` 連続電力積分）**:
  - ネイティブ `linux/arm64` バイナリで内蔵8反証スイート全通過（`8/8`）、`B=512` にて **`100.0%` 正答・`131.7 J/correct`**（`Full` `2,677.4 J/correct` 比 **`20.3倍` のエネルギー効率改善・`19.3倍` のTTFT短縮**）、`Dinkelbach auto` にて **`256.8 J/correct`**（`Full` 比 **`10.4倍` 省エネ**）を達成。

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
./sakiyomi query --workdir ./workspace --llama-url http://127.0.0.1:8080 --query "ProjectAlpha の現在の担当者は？" --budget 512 --json
```

---

## ライセンス

[MIT License](LICENSE) © 2026 RNA4219
