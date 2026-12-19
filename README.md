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
   - Separates **Zone A (Query-Agnostic Canonical Immutable Prefix Slots)** from **Zone B (Query-Adaptive Lossless Delta Tail)** using a concurrent `O(G)` `PreparedFormatCache` (in-memory prefix-residency ordering with `0` per-candidate `/tokenize` RPCs and sticky `fact_dsl` canonical framing), lexical entity-name grounding, and deduplicated content-addressed L2 `.skkv` writes.
   - Orders blocks internally via deterministic **Kahn Topological Sort** over chronological and `rule -> exception` dependencies, routes multi-topic traffic across `N` GPU slots with **Boilerplate-Subtracted Multi-Slot Affinity** (preventing universal system-preamble matches from collapsing an `N`-slot server onto `Slot 0`), and operates in a unified `/apply-template` + `/completion` integer-token space.
   - Solves iterative **Dinkelbach Fractional Programming** across an 11-step context budget ladder (`0, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, Full`) with calibrated concise-decode energy, distractor noise-floor pruning, and Lost-in-the-Middle dilution modeling to minimize **`Joules per Correct Answer`**.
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
| `planner` | Concurrent `O(G)` `PreparedFormatCache`, entity-grounded Kahn-topological 2-zone canonical framing, boilerplate-subtracted multi-slot routing, and 11-budget iterative Dinkelbach `Joules/Correct` solver |
| `prefetch` | Workflow DAG step-horizon lookahead and byte-capped, energy-conserving async speculative KV prefetching (`SpeculateAsync`) with UMA decode-contention suppression |
| `delta` | Salsa early-cutoff token/salt signature check, `[QUERY]` semantic-shadowing guard, chained block-hash subtree invalidation, and `<250`-token / Hybrid-SSM fail-closed delta recomputation planner |
| `bench` | 9-suite deterministic adversarial falsification harness (`sakiyomi bench`) |
| `cmd/sakiyomi` | Standalone CLI (`v0.3.0`) and zero-daemon-tax persistent `stdio` JSONL `rpc` stream (`~0.51 ms` P50 search) with automatic out-of-band ledger reload |

---

## Build & Quickstart

Requires **Go 1.26+** (`0` external module dependencies; `CGO_ENABLED=0` across Linux, macOS, and Windows).

```bash
CGO_ENABLED=0 go build -o sakiyomi ./cmd/sakiyomi

# 1. Run built-in 9-suite deterministic falsification & invariant verification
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

## Measured Hardware Benchmarks (`v0.3.0`)

Evaluated under a strict apples-to-apples fairness protocol on a **148-fact / 297-measurement** bilingual technical + bi-temporal + exception-closure benchmark (`~13.4k` full-context tokens, 16 multi-turn QA queries across 4 sessions: 14 answerable + 2 mandatory abstention):
- All baseline chunks are pre-tokenized *outside* the `100 ms` `nvidia-smi` power measurement window (`0` extra `/tokenize` HTTP calls during baseline power integration) and ranked by IDF-weighted BM25 with newest-`valid_from` tie-breaking across the identical 4-slot server pool and `/apply-template` + `/completion` unified token space.
- All GPU KV slots and workspace tier states are physically flushed between every `(pipeline, budget)` sweep (`0` cross-budget KV leakage).

### 1. Discrete GPU Workstation (`RTX 3090 24 GB PCIe 4.0`, Hybrid Gated-DeltaNet + GQA 35B MoE, 4 Slots, INT8 `q8_0` KV)

| Budget | `sakiyomi` Acc (`Ans`/`Abs`) | `sakiyomi` `T_reuse / T_total` | `sakiyomi` TTFT P50 | **`sakiyomi` `J / Correct`** | Standard Unaligned RAG `J / Correct` (Acc, `T_reuse%`) | Prefix-Oblivious Compress `J / Correct` (Acc) | Cold Full Prefill `J / Correct` (Acc) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `12.5%` (`0%`/`100%`) | `0.0 / 0.0` (fail-closed) | `0.0 ms` | `3.7 J`* | `522.9 J` (`12.5%`, `0.0%`) | `556.4 J` (`12.5%`) | `566.7 J` (`12.5%`) |
| `32` | `12.5%` (`0%`/`100%`) | `0.0 / 0.0` (`< K_min`) | `0.0 ms` | `8.1 J`* | `388.6 J` (`18.8%`, `0.0%`) | `390.7 J` (`18.8%`) | `413.9 J` (`18.8%`) |
| `64` | `31.3%` (`21%`/`100%`) | `0.0 / 61.8` (`0.0%`) | `153.8 ms` | **`86.3 J`** | `168.0 J` (`68.8%`, `4.4%`) | `174.1 J` (`68.8%`) | `172.1 J` (`68.8%`) |
| `128` | `75.0%` (`71%`/`100%`) | `0.0 / 144.1` (`0.0%`) | `155.2 ms` | **`113.2 J`** | `154.4 J` (`87.5%`, `7.0%`) | `150.3 J` (`87.5%`) | `163.6 J` (`87.5%`) |
| **`256`** | **`100.0%` (`100%`/`100%`)** | **`11.8 / 268.9` (`4.4%`)** | **`179.4 ms`** | **`126.3 J` (Global Best @ 100%)** | `149.1 J` (`100%`, `0.0%`) | `160.2 J` (`100%`) | `153.8 J` (`100%`) |
| **`512`** | **`100.0%` (`100%`/`100%`)** | **`35.9 / 498.0` (`7.2%`)** | **`224.0 ms`** | **`141.1 J`** | `172.2 J` (`100%`, `0.0%`) | `177.4 J` (`100%`) | `177.5 J` (`100%`) |
| `1024` | **`100.0%` (`100%`/`100%`)** | `0.0 / 942.0` (`0.0%`) | `311.8 ms` | **`165.9 J`** | `204.0 J` (`100%`, `0.0%`) | `203.8 J` (`100%`) | `204.2 J` (`100%`) |
| `2048` | **`100.0%` (`100%`/`100%`)** | `18.7 / 1,839.8` (`1.0%`) | `534.7 ms` | **`232.5 J`** | `291.0 J` (`100%`, `0.0%`) | `287.5 J` (`100%`) | `285.6 J` (`100%`) |
| `4096` | **`100.0%` (`100%`/`100%`)** | **`812.1 / 3,616.8` (`22.4%`)** | `922.7 ms` | **`308.4 J`** | `412.3 J` (`100%`, `1.9%`) | `420.9 J` (`100%`) | `427.2 J` (`100%`) |
| `8192` | **`100.0%` (`100%`/`100%`)** | **`1,679.1 / 7,218.5` (`23.3%`)** | `1,609.6 ms` | **`531.9 J`** | `556.3 J` (`100%`, `25.8%`) | `584.3 J` (`100%`) | `705.6 J` (`100%`) |
| `Full` | **`100.0%` (`100%`/`100%`)** | **`3,114.9 / 12,883.0` (`24.2%`)** | `2,866.2 ms` | `983.4 J` | `645.4 J` (`100%`, `46.3%`) | `672.6 J` (`100%`) | `1,075.4 J` (`100%`) |
| **`auto` (Dinkelbach)** | **`100.0%` (`100%`/`100%`)** | `0.0 / 235.9` (`0.0%`) | **`176.4 ms`** | **`182.6 J` (`5.89x` vs Cold Full)** | — | — | — |

*\*At `B=0` and `B=32 (< K_min)`, `sakiyomi` deterministically withholds answerable queries (`0` LLM calls, `0%` stale/hallucinated answers, `100%` abstention safety). Across every single budget from `B=256` through `B=8192`, `sakiyomi v0.3.0` achieves `100.0%` (`16/16`) accuracy while beating all three baselines in `Joules / Correct`.*

### 2. Physical GPU VRAM (`-ngl 99`) `--slot-save-path` Snapshot Restore & Hybrid-SSM Think-Time Pre-Warm (`RTX 3090`)

- **Physical PCIe/NVMe -> GPU VRAM KV Tensor Restore (`sakiyomi prefetch --snapshot` after full dual-slot `action=erase`)**:
  - `422` tokens (`107.5 MiB` `q8_0` KV): **`67.1 ms`** restore vs. `126.0 ms` cold prefill (**`1.88x` speedup**, `13.43 Gbps`, `post_restore_verified_cache_n = 422 / 422`).
  - `1,766` tokens (`180.1 MiB` `q8_0` KV): **`155.9 ms`** restore vs. `318.9 ms` cold prefill (**`2.05x` speedup**, `9.69 Gbps`, `post_restore_verified_cache_n = 1,766 / 1,766`).
  - `3,609` tokens (`210.8 MiB` `q8_0` KV): **`173.1 ms`** restore vs. `548.7 ms` cold prefill (**`3.17x` speedup**, `10.21 Gbps`, `post_restore_verified_cache_n = 3,609 / 3,609`).
- **Hybrid Recurrent SSM (`Gated-DeltaNet`) BPE-Exact Zone-A Inter-Turn Pre-Warm**:
  - Because recurrent SSM layers cannot rewind post-decode state to arbitrary uncheckpointed mid-prompt tokens below the runtime's automatic snapshot interval, `sakiyomi` pre-warms `ZoneA + "\n[QUERY]\n"` with `n_predict=0` during inter-turn think-time, achieving **`97.0%–99.4%` physical KV+SSM reuse** and **`2.22x` (`246.6 -> 111.2 ms` @ `700 tok`), `4.71x` (`445.3 -> 94.5 ms` @ `1,921 tok`), and `8.46x` (`871.2 -> 103.0 ms` @ `3,757 tok`) foreground TTFT speedups**.

### 3. Unified-Memory ARM64 Workstation (`Linux aarch64`, 128 GB Unified LPDDR5X, MLA 262k Context, Continuous `100 ms` Power Sampling)

| Budget | Accuracy (`Ans`/`Abs`) | Avg `T_total` | Avg `T_reuse` | TTFT P50 | Avg Board Power | **`Joules / Correct`** |
|---:|---:|---:|---:|---:|---:|---:|
| `64` | `37.5%` (`29%`/`100%`) | `73.4` | `0.0` | `1,013.1 ms` | `49.3 W` | `106.1 J` |
| `128` | `87.5%` (`86%`/`100%`) | `163.8` | `0.0` | `1,068.1 ms` | `52.4 W` | `91.0 J` |
| **`256`** | **`100.0%` (`100%`/`100%`)** | **`258.8`** | `0.0` | **`1,452.6 ms`** | **`52.8 W`** | **`107.9 J` (`25.3x` reduction vs `Full`)** |
| **`512`** | **`100.0%` (`100%`/`100%`)** | **`482.4`** | **`35.1` (`7.3%`)** | **`2,141.0 ms`** | **`54.3 W`** | **`137.4 J` (`19.8x` reduction vs `Full`)** |
| `1024` | **`100.0%` (`100%`/`100%`)** | `912.6` | `0.0` | `3,829.2 ms` | `57.8 W` | `234.9 J` |
| `2048` | **`100.0%` (`100%`/`100%`)** | `1,836.1` | `0.0` | `7,446.5 ms` | `60.0 W` | `432.0 J` |
| `4096` | `87.5%` (`86%`/`100%`) | `3,626.4` | `0.0` | `14,222.4 ms` | `62.7 W` | `978.2 J` |
| `8192` | `87.5%` (`86%`/`100%`) | `7,206.6` | `0.0` | `28,949.7 ms` | `63.7 W` | `1,905.7 J` |
| `Full` | `100.0%` (`100%`/`100%`) | `11,459.4` | `0.0` | `42,803.6 ms` | `64.4 W` | `2,726.7 J` |
| **`auto` (Dinkelbach)** | **`100.0%` (`100%`/`100%`)** | **`208.1`** | `0.0` | **`1,236.0 ms`** | **`50.6 W`** | **`101.4 J` (`26.9x` reduction vs `Full`)** |

---

# sakiyomi（日本語）

**凍結LLM向け 3階層KVキャッシュ・レジデンシ管理（`L0 VRAM / L1 DRAM / L2 NVMe`）・非同期KV先読み・ゼロコピー `mmap` 検索・Dinkelbach法 `Joules per Correct Answer` 最小化エンジン**

---

## 概要

従来のRAGや長期記憶システムは「入力テキスト文字数の削減」のみに注目しがちであり、クエリ依存の先頭圧縮によってマルチターンのKVプレフィックス一致を破壊して毎回GPU Prefill再計算（`T_new`）を発生させるか、逆に巨大文脈をキャッシュ常駐させてDecodeステップ毎のHBM/LPDDR5Xメモリ帯域税を肥大化させるというトレードオフを抱えていました。

**`sakiyomi`（先読み）** は、外部依存ゼロの Go 1.26 単一静的バイナリ（`CGO_ENABLED=0`、MITライセンス）として、**ゼロコピー高速検索・二時制長期記憶・キャッシュ親和型コンテキスト圧縮・3階層KVキャッシュ制御・推論消費ジュール**を一体最適化するエンジンです。

### 主要機能（`v0.3.0`）

1. **3階層KVキャッシュ管理と単調エポック隔離状態機械（`kvtier`）**:
   - `L0_VRAM`（GPU推論スロット）、`L1_DRAM`（ホストRAMブロック／スナップショット領域）、`L2_NVME`（重複 `fsync` 排除・ロック外一時書込済みの `CRC32` + `SHA-256` + モデル/テンプレート/量子化/スコープ `ExecutionSalt` 付き `.skkv` 永続ストア）を一元管理します。
   - アトミックな空きスロット確保（`ClaimIdleStagingSlot`）と単調増加 `epoch` リース（`ABSENT -> STAGING(epoch) -> READY(epoch)` または `QUARANTINED`）により、非同期復元時のTOCTOU競合と遅延コールバック汚染を遮断します。
   - 定常状態でも走査汚染に強い **`S3-FIFO`** と **後順走査による厳密な祖先閉包木構造ナップサック動的計画法（Tree-Knapsack DP）** を統合し、親子ノードの節約量二重計上や `L0` 常駐中の `L1` 重複コピー過大評価を排除します。
2. **世代管理ゼロコピー `mmap` 索引（`SKIDX002`）とAllen区間分割二時制記憶（`store`）**:
   - OSカーネルファイルロック（Windows `LockFileEx` / POSIX `flock`）と世代番号付き不変 `mmap` セグメントにより、並列更新中も安全に動作する **Binary Fuse 8** フィルタ＋**Elias-Fano** 圧縮ポスティング＋`L0/L1/L2` 所在ボーナス連動 **Block-Max WAND**（日英・コード識別子対応 `BM25F`、全件走査との top-k 乖離 `0`、`stdio-rpc` 内検索 P50 `0.51 ms`）を提供します。
   - 完全なAllen区間分割（左右残余区間の自動生成）による不変 `RevisionDigest` 二時制台帳、1ホップ連想グラフ展開、および推移的必須例外が権限外スコープに存在する場合のフェイルクローズ保留（`Closure(S) ⊆ S`）を保証します。
3. **Kahnトポロジカル2ゾーン編成・定型文減算マルチスロット配線・11段階予算 Dinkelbach 最適化（`planner`）**:
   - `/apply-template` と整数トークン配列 `/completion` による統一トークン空間上で、並列事前トークン化 `O(G)` `PreparedFormatCache`（メモリ内レジデンシ順序評価で追加 `/tokenize` RPC ゼロ）と構造化エンティティ名照合を用いて **Zone A（コアクラスタ先頭固定の不変正規化Prefix）** と **Zone B（揮発パッチ差分テール）** を高速編成します。
   - 共通システム定型文のみの一致による `Slot 0` へのトラフィック縮退を防ぐ **定型文減算型マルチスロットLCPルーティング** と、簡潔応答デコードエネルギー校正・ノイズ床刈り込み済み11段階予算（`0..8192, Full`）Dinkelbach法により **`Joules per Correct Answer`** を最小化します。
4. **検索並列の非同期KVプリフェッチとクエリ遮蔽防止付き差分無効化（`prefetch`, `delta`, `connector`）**:
   - CPU検索と並行する `SpeculateAsync` およびターン間 `n_predict=0` Zone-A事前チェックポイント化をエネルギー保存則ゲート（`p * E_saved > E_spec`）下で実行し、統合メモリ（UMA）デコード稼働中は帯域競合を自動抑止します。
   - 知識更新時は **Salsa型早期打ち切り** に加え、末尾 `[QUERY]` スパンの意味遮蔽（Semantic Shadowing）検知・下流推論距離 `250` トークン境界・Hybrid Recurrent SSM 接合禁止ゲートに基づき安全にブロック分岐を切り詰めます。

---

## 実機ベンチマーク結果サマリ（`v0.3.0` 公平比較プロトコル）

- **RTX 3090（24 GB PCIe 4.0、4スロット、全スロット予算間フラッシュ・ベースライン事前トークナイズ済）**:
  - `B=256`〜`Full` および `Dinkelbach auto` の全8領域で **`100.0%`（16/16）正答・旧値汚染 `0.0%`** を達成し、`B=256` にて **全パイプライン・全予算を通じた最小消費エネルギー `126.3 J/correct`**（Cold Full `1,075.4 J/correct` 比 **`8.52倍` 省エネ**）を記録したほか、`B=256`〜`B=8192` の全予算で非整列標準RAG・Prefix非考慮圧縮・Cold Fullのすべてを `Joules/Correct` で上回りました（`Dinkelbach auto` も **`100.0%` 正答・TTFT P50 `176.4 ms`・`182.6 J/correct`** を達成）。
  - 実GPU VRAM（`-ngl 99 --slot-save-path`）での両スロット消去後 `sakiyomi prefetch --snapshot` 物理復元にて、`3,609 tok`（`210.8 MiB`）を **`173.1 ms`** で復元（Cold Prefill `548.7 ms` 比 **`3.17倍高速化`**、復元後 `cache_n = 3,609 / 3,609`）。
  - Hybrid Recurrent SSM（`Gated-DeltaNet`）モデルに対するターン間 `ZoneA + "\n[QUERY]\n"` `n_predict=0` 先読みにて、**`97.0%〜99.4%` の実KV+SSM再利用**と **`2.22倍〜8.46倍` の前面TTFT高速化**（`3,757 tok` 時 `871.2 ms -> 103.0 ms`）を実証。
- **統合メモリ ARM64 ワークステーション（`Linux aarch64`、128 GB Unified LPDDR5X、MLA 262k文脈、`100 ms` 連続電力積分）**:
  - ネイティブ `linux/arm64` バイナリで内蔵9反証スイート全通過（`9/9`）、`Dinkelbach auto` にて **`100.0%`（8/8）正答・平均 `208.1 tok`・TTFT P50 `1,236.0 ms`・`101.4 J/correct`** を達成（`Full` `2,726.7 J/correct`・TTFT `42,803.6 ms` に対して **`26.9倍` のエネルギー効率改善・`34.6倍` のTTFT短縮**）。

---

## ビルドと基本的な使い方

```bash
CGO_ENABLED=0 go build -o sakiyomi ./cmd/sakiyomi

# 9系統の決定論的反証テストスイート実行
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
