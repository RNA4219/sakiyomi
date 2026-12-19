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
| `cmd/sakiyomi` | Standalone CLI (`v0.4.0`) and zero-daemon-tax persistent `stdio` JSONL `rpc` stream (`~0.80 ms` roundtrip search, memoized `/props` & session-coalesced tier persistence) |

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

### Exit Code Contract

| Exit Code | Meaning |
|---:|---|
| `0` | Success (`status: "ok"`) |
| `2` | Usage, schema validation, path-traversal, or SSRF guard rejection |
| `3` | Fail-closed evidence withholding (`budget < K_min` or hidden cross-scope mandatory exception) |
| `4` | Integrity or quarantine failure (`.skidx` / `.skkv` checksum mismatch, quarantined slot, failed bench) |
| `5` | Inference runtime communication or I/O failure |

---

## Measured Hardware Benchmarks (`v0.4.0`)

Evaluated under a strict apples-to-apples fairness protocol on a **148-fact / 297-measurement** bilingual technical + bi-temporal + exception-closure benchmark (`~13.4k` full-context tokens, 16 multi-turn QA queries across 4 sessions: 14 answerable + 2 mandatory abstention):
- All baseline chunks are pre-tokenized *outside* the `100 ms` `nvidia-smi` power measurement window (`0` extra `/tokenize` HTTP calls during baseline power integration) and ranked by IDF-weighted BM25 with newest-`valid_from` tie-breaking across the identical 4-slot server pool and `/apply-template` + `/completion` unified token space.
- `Dinkelbach auto` is measured *first* on cold runtime caches, and all GPU KV slots and workspace tier states are flushed between every `(pipeline, budget)` sweep.

### 1. Discrete GPU Workstation (`RTX 3090 24 GB PCIe 4.0`, Hybrid Gated-DeltaNet + GQA 35B MoE, 4 Slots, INT8 `q8_0` KV)

| Budget | `sakiyomi` Acc (`Ans`/`Abs`) | `sakiyomi` `T_reuse / T_total` | `sakiyomi` TTFT P50 | **`sakiyomi` `J / Correct`** | Standard Unaligned RAG `J / Correct` (Acc, `T_reuse%`) | Prefix-Oblivious Compress `J / Correct` (Acc) | Cold Full Prefill `J / Correct` (Acc) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `12.5%` (`0%`/`100%`) | `0.0 / 0.0` (fail-closed) | `0.0 ms` | `11.0 J`* | `509.6 J` (`12.5%`, `0.0%`) | `567.9 J` (`12.5%`) | `554.4 J` (`12.5%`) |
| `32` | `12.5%` (`0%`/`100%`) | `0.0 / 0.0` (`< K_min`) | `0.0 ms` | `8.5 J`* | `386.2 J` (`18.8%`, `0.0%`) | `395.1 J` (`18.8%`) | `385.7 J` (`18.8%`) |
| `64` | `31.3%` (`21%`/`100%`) | `17.7 / 51.3` (`34.5%`) | `149.1 ms` | **`78.4 J`** | `174.9 J` (`68.8%`, `0.0%`) | `175.5 J` (`68.8%`) | `172.7 J` (`68.8%`) |
| `128` | `75.0%` (`71%`/`100%`) | `48.9 / 132.5` (`36.9%`) | `161.9 ms` | **`130.6 J`** | `155.5 J` (`87.5%`, `5.1%`) | `153.1 J` (`87.5%`) | `157.9 J` (`87.5%`) |
| **`256`** | **`100.0%` (`100%`/`100%`)** | **`111.4 / 249.6` (`44.6%`)** | **`168.9 ms`** | **`120.9 J`** | `145.1 J` (`100%`, `0.0%`) | `158.9 J` (`100%`) | `143.3 J` (`100%`) |
| **`512`** | **`100.0%` (`100%`/`100%`)** | **`243.6 / 483.8` (`50.3%`)** | **`217.5 ms`** | **`132.2 J`** | `163.5 J` (`100%`, `0.0%`) | `171.4 J` (`100%`) | `168.6 J` (`100%`) |
| **`1024`** | **`100.0%` (`100%`/`100%`)** | **`582.5 / 921.4` (`63.2%`)** | **`257.7 ms`** | **`141.3 J`** | `198.1 J` (`100%`, `0.0%`) | `201.2 J` (`100%`) | `200.2 J` (`100%`) |
| **`2048`** | **`100.0%` (`100%`/`100%`)** | **`939.6 / 1,838.2` (`51.1%`)** | **`375.7 ms`** | **`192.8 J`** | `282.7 J` (`100%`, `0.0%`) | `284.8 J` (`100%`) | `284.4 J` (`100%`) |
| `4096` | **`100.0%` (`100%`/`100%`)** | **`909.4 / 3,610.8` (`25.2%`)** | `761.1 ms` | **`336.1 J`** | `401.8 J` (`100%`, `1.9%`) | `414.2 J` (`100%`) | `422.1 J` (`100%`) |
| `8192` | **`100.0%` (`100%`/`100%`)** | **`2,697.9 / 7,212.5` (`37.4%`)** | `1,356.8 ms` | **`487.8 J`** | `542.0 J` (`100%`, `25.8%`) | `571.0 J` (`100%`) | `704.6 J` (`100%`) |
| `Full` | **`100.0%` (`100%`/`100%`)** | **`4,565.9 / 12,882.8` (`35.4%`)** | `1,914.5 ms` | `849.5 J` | `639.1 J` (`100%`, `46.3%`) | `661.3 J` (`100%`) | `1,078.7 J` (`100%`) |
| **`auto` (Dinkelbach)** | **`100.0%` (`100%`/`100%`)** | **`140.7 / 216.6` (`65.0%`)** | **`166.4 ms`** | **`105.0 J` (Global Best — `10.28x` vs Cold Full)** | — | — | — |

*\*At `B=0` and `B=32 (< K_min)`, `sakiyomi` deterministically withholds answerable queries (`0` LLM calls, `0%` stale/hallucinated answers, `100%` abstention safety). `Dinkelbach auto` achieves the global minimum `105.0 J / Correct` across all pipelines and fixed budgets at `100.0%` (`16/16`) accuracy with `65.0%` physical KV+SSM reuse, and `sakiyomi v0.4.0` beats all three baselines in `Joules / Correct` across every fixed budget from `B=64` through `B=8192`.*

### 2. Physical GPU VRAM (`-ngl 99`) `--slot-save-path` Snapshot Restore & Hybrid-SSM Think-Time Pre-Warm (`RTX 3090`)

- **Physical PCIe/NVMe -> GPU VRAM KV Tensor Restore (`sakiyomi prefetch --snapshot` after full dual-slot `action=erase`)**:
  - `422` tokens (`107.5 MiB` `q8_0` KV): **`72.0 ms`** restore vs. `121.0 ms` cold prefill (**`1.68x` speedup**, `12.54 Gbps`, `post_restore_verified_cache_n = 422 / 422`).
  - `1,766` tokens (`180.1 MiB` `q8_0` KV): **`166.5 ms`** restore vs. `321.2 ms` cold prefill (**`1.93x` speedup**, `9.07 Gbps`, `post_restore_verified_cache_n = 1,766 / 1,766`).
  - `3,609` tokens (`210.8 MiB` `q8_0` KV): **`172.7 ms`** restore vs. `560.8 ms` cold prefill (**`3.25x` speedup**, `10.24 Gbps`, `post_restore_verified_cache_n = 3,609 / 3,609`).
- **Hybrid Recurrent SSM (`Gated-DeltaNet`) BPE-Exact Zone-A Inter-Turn Pre-Warm**:
  - Pre-warming `ZoneA + "\n[QUERY]\n"` with `n_predict=0` achieves **`97.0%–99.4%` physical KV+SSM reuse** and **`2.41x` (`251.9 -> 104.6 ms` @ `700 tok`), `4.83x` (`449.3 -> 93.0 ms` @ `1,921 tok`), and `8.65x` (`867.5 -> 100.3 ms` @ `3,757 tok`) foreground TTFT speedups**.

### 3. Unified-Memory ARM64 Workstation (`Linux aarch64`, 128 GB Unified LPDDR5X, MLA 262k Context, Continuous `100 ms` Power Sampling)

| Budget | Accuracy (`Ans`/`Abs`) | Avg `T_total` | Avg `T_reuse` | TTFT P50 | Avg Board Power | **`Joules / Correct`** |
|---:|---:|---:|---:|---:|---:|---:|
| `64` | `37.5%` (`29%`/`100%`) | `54.2` | `0.0` | `1,014.7 ms` | `48.6 W` | `65.4 J` |
| `128` | `87.5%` (`86%`/`100%`) | `144.8` | `0.0` | `1,073.8 ms` | `51.8 W` | `72.2 J` |
| **`256`** | **`100.0%` (`100%`/`100%`)** | **`223.1`** | `0.0` | **`1,280.2 ms`** | **`51.7 W`** | **`93.7 J` (`22.5x` reduction vs `Full`)** |
| **`512`** | **`100.0%` (`100%`/`100%`)** | **`468.9`** | **`34.8` (`7.4%`)** | **`1,949.5 ms`** | **`52.9 W`** | **`126.9 J` (`16.6x` reduction vs `Full`)** |
| **`1024`** | **`100.0%` (`100%`/`100%`)** | **`898.9`** | **`199.2` (`22.2%`)** | **`3,670.6 ms`** | `54.9 W` | **`185.2 J`** |
| **`2048`** | **`100.0%` (`100%`/`100%`)** | **`1,834.4`** | **`601.5` (`32.8%`)** | **`7,356.1 ms`** | `57.6 W` | **`296.8 J`** |
| **`4096`** | **`100.0%` (`100%`/`100%`)** | **`3,616.5`** | **`1,368.9` (`37.9%`)** | `14,060.5 ms` | `59.6 W` | **`522.1 J`** |
| **`8192`** | **`100.0%` (`100%`/`100%`)** | **`7,204.6`** | **`1,923.1` (`26.7%`)** | `28,427.1 ms` | `62.3 W` | **`1,226.6 J`** |
| `Full` | **`100.0%` (`100%`/`100%`)** | `11,456.4` | **`2,650.9` (`23.1%`)** | `42,355.2 ms` | `64.3 W` | `2,106.7 J` |
| **`auto` (Dinkelbach)** | **`100.0%` (`100%`/`100%`)** | **`201.9`** | `0.0` | **`1,231.4 ms`** | `56.5 W` | **`96.6 J` (`21.8x` vs Warm Full / `28.2x` vs Cold Full)** |

---

# sakiyomi（日本語）

**凍結LLM向け 3階層KVキャッシュ・レジデンシ管理（`L0 VRAM / L1 DRAM / L2 NVMe`）・非同期KV先読み・ゼロコピー `mmap` 検索・Dinkelbach法 `Joules per Correct Answer` 最小化エンジン**

---

## 概要

従来のRAGや長期記憶システムは「入力テキスト文字数の削減」のみに注目しがちであり、クエリ依存の先頭圧縮によってマルチターンのKVプレフィックス一致を破壊して毎回GPU Prefill再計算（`T_new`）を発生させるか、逆に巨大文脈をキャッシュ常駐させてDecodeステップ毎のHBM/LPDDR5Xメモリ帯域税を肥大化させるというトレードオフを抱えていました。

**`sakiyomi`（先読み）** は、外部依存ゼロの Go 1.26 単一静的バイナリ（`CGO_ENABLED=0`、MITライセンス）として、**ゼロコピー高速検索・二時制長期記憶・キャッシュ親和型コンテキスト圧縮・3階層KVキャッシュ制御・推論消費ジュール**を一体最適化するエンジンです。

### 主要機能（`v0.4.0`）

1. **3階層KVキャッシュ管理と単調エポック隔離状態機械（`kvtier`）**:
   - `L0_VRAM`（GPU推論スロット）、`L1_DRAM`（ホストRAMブロック／スナップショット領域）、`L2_NVME`（重複 `fsync` 排除・ロック外一時書込済みの `CRC32` + `SHA-256` + モデル/テンプレート/量子化/スコープ `ExecutionSalt` 付き `.skkv` 永続ストア）を一元管理します。
   - アトミックな空きスロット確保（`ClaimIdleStagingSlot`）と単調増加 `epoch` リース（`ABSENT -> STAGING(epoch) -> READY(epoch)` または `QUARANTINED`）により、非同期復元時のTOCTOU競合と遅延コールバック汚染を遮断します。
   - 定常状態でも走査汚染に強い **`S3-FIFO`** と **後順走査による厳密な祖先閉包木構造ナップサック動的計画法（Tree-Knapsack DP）** を統合し、親子ノードの節約量二重計上や `L0` 常駐中の `L1` 重複コピー過大評価を排除します。
2. **世代管理ゼロコピー `mmap` 索引（`SKIDX002`）とAllen区間分割二時制記憶（`store`）**:
   - OSカーネルファイルロック（Windows `LockFileEx` / POSIX `flock`）と世代番号付き不変 `mmap` セグメントにより、並列更新中も安全に動作する **Binary Fuse 8** フィルタ＋**Elias-Fano** 圧縮ポスティング＋`L0/L1/L2` 所在ボーナス連動 **Block-Max WAND**（日英・コード識別子対応 `BM25F`、全件走査との top-k 乖離 `0`、`stdio-rpc` 往復平均 `0.80 ms`）を提供します。
   - 完全なAllen区間分割（左右残余区間の自動生成）による不変 `RevisionDigest` 二時制台帳、1ホップ連想グラフ展開、および推移的必須例外が権限外スコープに存在する場合のフェイルクローズ保留（`Closure(S) ⊆ S`）を保証します。
3. **需要スライス遅延トークン化・二相Zone-A編成・パレート枝刈り Dinkelbach 最適化（`planner`）**:
   - `/apply-template` と整数トークン配列 `/completion` による統一トークン空間上で、正効用スライスのみを先行トークン化する需要スライス型 `PreparedFormatCache`（メモリ内レジデンシ順序評価で追加 `/tokenize` RPC ゼロ）と、多シャード時に共有クラスタ正規順序を先頭・対象エンティティを `[QUERY]` 直前（Recency末尾）へ配置する二相編成により、**異エンティティ間のKVプレフィックス共有と長文脈 Lost-in-the-Middle 回避**を同時に達成します。
   - 共通システム定型文のみの一致による `Slot 0` へのトラフィック縮退を防ぐ **定型文減算型マルチスロットLCPルーティング** と、正効用証拠の充足時点で支配される高予算ノイズ評価を打ち切る **パレート早期枝刈り付き11段階予算 Dinkelbach 法** により **`Joules per Correct Answer`** を大域最小化します。
4. **検索並列の非同期KVプリフェッチ・Turn-1 Hybrid-SSM境界シード・差分無効化（`prefetch`, `delta`, `connector`）**:
   - CPU検索と並行する `SpeculateAsync` および Hybrid Recurrent SSM 向けの自己ヒット除外会計付き Turn-1 `n_predict=0` Zone-A境界チェックポイント確立（`HasUsableCheckpoint` で冗長再シードを抑止）を実行し、統合メモリ（UMA）デコード稼働中は帯域競合を自動抑止します。
   - 知識更新時は **Salsa型早期打ち切り** に加え、末尾 `[QUERY]` スパンの意味遮蔽（Semantic Shadowing）検知・下流推論距離 `250` トークン境界・Hybrid Recurrent SSM 接合禁止ゲートに基づき安全にブロック分岐を切り詰めます。

---

## 実機ベンチマーク結果サマリ（`v0.4.0` 公平比較プロトコル）

- **RTX 3090（24 GB PCIe 4.0、4スロット、コールド先行 `auto` 計測・全スロット予算間フラッシュ・ベースライン事前トークナイズ済）**:
  - `B=256`〜`Full` および `Dinkelbach auto` の全8領域すべてで **`100.0%`（16/16）正答・旧値汚染 `0.0%`** を達成し、**`Dinkelbach auto` が実KV+SSM再利用 `65.0%`（`140.7 / 216.6 tok`）・TTFT P50 `166.4 ms` にて全パイプライン・全予算最小の `105.0 J/correct`**（Cold Full `1,078.7 J/correct` 比 **`10.28倍` 省エネ**、固定予算最良 `B=256` `120.9 J/correct` すら下回る大域最小値）を達成しました。さらに `B=64`〜`B=8192` の全固定予算で非整列標準RAG・Prefix非考慮圧縮・Cold Fullのすべてを `Joules/Correct` で圧倒しています（`B=1024` で実KV再利用 **`63.2%`・`141.3 J` vs 標準RAG `198.1 J`**）。
  - 実GPU VRAM（`-ngl 99 --slot-save-path`）での両スロット消去後 `sakiyomi prefetch --snapshot` 物理復元にて、`3,609 tok`（`210.8 MiB`）を **`172.7 ms`** で復元（Cold Prefill `560.8 ms` 比 **`3.25倍高速化`**、復元後 `cache_n = 3,609 / 3,609`）。
  - Hybrid Recurrent SSM（`Gated-DeltaNet`）モデルに対するターン間 `ZoneA + "\n[QUERY]\n"` `n_predict=0` 先読みにて、**`97.0%〜99.4%` の実KV+SSM再利用**と **`2.41倍〜8.65倍` の前面TTFT高速化**（`3,757 tok` 時 `867.5 ms -> 100.3 ms`）を実証。
- **統合メモリ ARM64 ワークステーション（`Linux aarch64`、128 GB Unified LPDDR5X、MLA 262k文脈、`100 ms` 連続電力積分）**:
  - ネイティブ `linux/arm64` バイナリで内蔵10反証スイート全通過（`10/10`）、**`B=256`〜`Full` および `Dinkelbach auto` の全8領域すべてで `100.0%`（8/8）正答・旧値汚染 `0.0%`** を達成（`B=256` で **`93.7 J/correct`**、`Dinkelbach auto` で **`96.6 J/correct`・TTFT P50 `1,231.4 ms`**、`B=4096` でも実KV再利用 **`37.9%`** により `522.1 J/correct` を達成）。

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

## ライセンス

[MIT License](LICENSE) © 2026 RNA4219
