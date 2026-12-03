# GLM-5.3 Flash `opt4` on one GX10

Measured November 30, 2026 on one ASUS Ascent GX10 (NVIDIA GB10, 128 GB unified memory) against the earlier published GR8 turn-tail recipe (`gr8-tail:2`, `CAP=262144`, `SESS=8`, 4G SSD) on the same host, target weights (`bit201`, revision `901ad08`), and benchmark suite (`gr8/bench/`).

## Headline comparison (`gr8-tail:2` → `opt4`)

| Metric | Published `gr8-tail:2` (`baseline-tail2`) | `opt4` default (`opt4-mtp3`, MTP=3, 8G SSD) | Delta | `opt4` low-RAM (`opt4-mtp1`, MTP=1, 4G SSD) |
|---|---:|---:|---:|---:|
| Single-stream decode (mean of 4 medians) | 39.72 tok/s | **44.62 tok/s** | **+12.3%** | **45.15 tok/s** (+13.7%) |
| Decode: Code / Math / Prose / Structured | 34.58 / 32.64 / 28.55 / 63.11 | **35.79 / 41.89 / 31.68 / 69.15** | — | **38.23 / 43.34 / 31.14 / 67.91** |
| Cold ~33K prefill (mean of 2 probes) | 942.4 tok/s (35.39 s) | **1,203.0 tok/s** (27.72 s) | **+27.7%** | **1,191.1 tok/s** (28.00 s) |
| Replay L1 (6 turns): med TTFT / wall / output | 2.23 s / 47.0 s / 22.8 tok/s | **1.70 s / 38.4 s / 27.2 tok/s** | **−23.8% TTFT / −18.3% wall** | — |
| Replay L2 (12 turns): med TTFT / wall / output | 2.86 s / 82.3 s / 22.6 tok/s | **2.59 s / 52.0 s / 28.5 tok/s** | **−9.5% TTFT / −36.8% wall** | — |
| Replay L4 (24 turns): wall / output | 111.0 s / 27.5 tok/s | **88.7 s / 28.2 tok/s** | **−20.1% wall** | — |
| Replay L8 (48 turns): cached / P90 TTFT / wall / output | 72.9% / 50.48 s / 290.1 s / 30.5 tok/s | **85.1% / 16.26 s / 188.8 s / 34.9 tok/s** | **−67.8% P90 / −34.9% wall** | — |
| Boot to ready | 49 s | **41 s** | **−16.3%** | 42 s |
| Host `MemAvailable` after run (swap used) | 6.30 GiB (0 B) | **6.76 GiB** (0 B) | +0.46 GiB | **11.54 GiB** (0 B) |

## Scripted six-turn code review (per-level breakdown)

| Simultaneous sessions | Turns | Median TTFT (`tail2` → `opt4`) | P90 TTFT (`tail2` → `opt4`) | Cached input (`tail2` → `opt4`) | Wall time (`tail2` → `opt4`) | Aggregate output (`tail2` → `opt4`) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 2.23 → **1.70 s** | 2.29 → **1.78 s** | 84.6% → 84.6% | 47.0 → **38.4 s** | 22.8 → **27.2 tok/s** |
| 2 | 12 | 2.86 → **2.59 s** | 4.72 → **3.76 s** | 84.9% → 84.9% | 82.3 → **52.0 s** | 22.6 → **28.5 tok/s** |
| 4 | 24 | 3.46 → 6.46 s | 7.51 → 9.20 s | 85.0% → 85.0% | 111.0 → **88.7 s** | 27.5 → **28.2 tok/s** |
| 8 | 48 | 6.02 → 6.37 s | 50.48 → **16.26 s** | 72.9% → **85.1%** | 290.1 → **188.8 s** | 30.5 → **34.9 tok/s** |

Raising the persistent SSD tier from 4G to 8G alongside shared-prefix waterfill scheduling (`GR8_S2_SHARED_WATERFILL=1`, margin `0.02`) and `MTP=3` removes the eight-session opening-turn cache eviction seen in the earlier 4G comparison: cached input rises from 72.9% to 85.1%, P90 TTFT drops 3.1× (50.48 s → 16.26 s), and total 48-turn wall time falls by 101.3 seconds (290.1 s → 188.8 s). At four sessions, `GR8_S2_DECODE_ROUNDS=4` + `GR8_S2_DECODE_PF=0` prioritizes active decode batches ahead of queued prefill, increasing single-turn TTFT while cutting total 24-turn wall time from 111.0 s to 88.7 s.

## Parity, vision, tool calling, and long context

- **4/4 exact greedy parity vs stock GR8 `v1.7.1`** (`parity-stock` vs `parity-opt4-v2off`, `DFLASH=0`, `MTP=1`, `GR8_GLM53F_PF_SPARSE_MLA_V2=0`, 256 tokens, `temperature=0`):
  - `p_code`: `ffd1d72d1b7b` = `ffd1d72d1b7b` (28.85 → 29.31 tok/s)
  - `p_math`: `96dce59378ef` = `96dce59378ef` (31.25 → 31.56 tok/s)
  - `p_prose`: `57a1a10b8f87` = `57a1a10b8f87` (29.48 → 30.09 tok/s)
  - `p_json`: `02ad5e15cca0` = `02ad5e15cca0` (30.06 → 30.50 tok/s)
- **Why parity mode disables `PF_SPARSE_MLA_V2`:** the default `opt4` profile enables the fused sparse-MLA v2 prefill kernel (`GR8_GLM53F_PF_SPARSE_MLA_V2=1`), which delivers the +27.7% 33K prefill gain (`942 → 1,203 tok/s`) with BF16/FP32 accumulation-order differences that change greedy token tie-breaks on long completions. Setting `GR8_GLM53F_PF_SPARSE_MLA_V2=0` (or launching `bash run.sh parity`) restores bit-exact SHA-256 parity with upstream GR8.
- **Vision & tool calling (`opt4-mtp1/verify-summary.txt`):**
  - 1-image red circle: PASS (`ttft=0.56 s`, `'Red circle'`)
  - 2-image multi-image: PASS (`ttft=0.67 s`, `'Image 1: Red circle / Image 2: Blue square'`)
  - 512×256 striped image: PASS (`'Green, blue, red'`)
  - Structured tool call: PASS (`finish=tool_calls`)
- **Long-context needle (`opt3-needle/verify-needle.json`, same `CAP=262144` engine stack before MTP=3/waterfill tuning):**
  - 138,815-token prompt: PASS (`TTFT=121.19 s`, `1,145.5 tok/s` prefill, `37.21 tok/s` decode, exact answer `'ATLAS-8319-COBALT'`).

## Raw receipts in this directory

- [`baseline-tail2/`](baseline-tail2/): published `gr8-tail:2` (`CAP=262144`, `SESS=8`, 4G SSD) decode, prefill, 90-turn replay, memory, and worker argv/env.
- [`opt4-mtp3/`](opt4-mtp3/): default `opt4` champion (`MTP=3`, INT4 DFlash2, 2-bit shortlist draft heads, shared waterfill, 8G SSD) decode, prefill, 90-turn replay, memory, and worker argv/env.
- [`opt4-mtp1/`](opt4-mtp1/): low-RAM `opt4` profile (`MTP=1`, 11.5 GiB free) decode, prefill, vision, and tool-calling verification.
- [`parity-stock/`](parity-stock/) & [`parity-opt4-v2off/`](parity-opt4-v2off/): 4/4 bit-exact SHA-256 greedy parity proof against upstream GR8 `v1.7.1`.
- [`opt3-needle/`](opt3-needle/): 138,815-token needle retrieval receipt.
