# GLM-5.3 Flash on a single Spark with HyperFlare (`TrellisMX 2.375bpw QEC` + `DFlash2`)

First **TP=1 single-GB10 port** of [`brandonmusic/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC`](https://huggingface.co/brandonmusic/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC) (`2.375 bpw` 4-rate `{k2, p25, k3, k4}` Dual-Trellis QEC, `0.045 nats KLD` vs BF16) + [`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`block_size=8`, `MTP=7`, MXFP8 linear projections + NVFP4 draft head) with **native Vision**, **lossless KV cache**, and **100% unmodified stock Dec 30 pure-Rust `flare` runtime**.

Measured December 30, 2026 on one ASUS Ascent GX10 (NVIDIA GB10 SM121, `119.63 GiB` unified memory) against our previous Nov 30 **GR8 `opt4`** (`2.01 bpw` EXLR8, INT4 KV, INT4 DFlash2) recipe on the exact same host and benchmark suite (`gr8/bench/`).

## Headline comparison (`GR8 opt4` vs `HyperFlare TrellisMX 2.375bpw QEC`)

| Metric | GR8 `opt4` (`2.01 bpw` EXLR8, INT4 KV) | **HyperFlare TrellisMX (`2.375 bpw` QEC, `mc=4, 110G` default)** | **HyperFlare profiles (`mc=8, 111G` / `mc=2, 113G`)** | Delta vs GR8 `opt4` |
|---|---:|---:|---:|---:|
| **Quantization / Quality** | 2.01 bpw EXLR8 + INT4 KV + INT4 DFlash2 | **2.375 bpw Dual-Trellis QEC (`0.045 nats KLD`) + lossless KV + MXFP8 DFlash2** | Same | **+0.365 bpw** & lossless KV |
| **Cold boot to ready** | 41 s | **27.4 s** | 27.6 s (`mc=8`) | **−33.2% (1.50× faster)** |
| **KV cache capacity** | 262,144 tok (INT4) | **253,952 tok** (lossless, 7 snapshots) | **965,120 tok** (`mc=2, 113G`, 27 snapshots) | Up to **3.68×** lossless KV |
| **Cold ~33K prefill (`prefill.py`)** | 1,203.0 tok/s (27.72 s) | **1,715.0 tok/s** (19.45 s) | **1,820.6 tok/s** (18.32 s, `mc=8`) | **+42.6% to +51.3%** |
| **Cold prefill sweep (4K → 128K)** | — | **1,688 → 1,752 → 1,782 → 1,814 → 1,811 tok/s** | — | Flat `~1.81K tok/s` to 128K |
| **138–144K NIAH (`ATLAS-8319-COBALT`)** | PASS: 1,145.5 tok/s PF / 121.2 s TTFT / 37.21 tok/s dec (138.8K) | **PASS: 1,802.6 tok/s PF / 79.6 s TTFT / 47.83 tok/s dec (143.6K)** | **335,950-tok NIAH PASS** (`1,656.8 tok/s` PF, `41.69 tok/s` dec, `mc=2`) | **+57.4% PF / −34.3% TTFT / +28.5% dec** |
| **Single-stream decode (`decode.py`)** | **44.62 tok/s** (`45.15` at `MTP=1`) | **40.23 tok/s** (`33.6 / 33.3 / 27.3 / 66.8`) | **41.19 tok/s** (`33.3 / 35.8 / 28.7 / 66.9`, `mc=8`) | −9.8% / −7.7% (+30.9–34.0% vs Mosaic) |
| **Replay L1 (6 turns): med TTFT / wall** | 1.70 s / 38.4 s (27.2 tok/s) | **1.27 s / 33.7 s** (21.4 tok/s, 722 out tok) | — | **−25.1% TTFT / −12.2% wall** |
| **Replay L2 (12 turns): med TTFT / agg** | 2.59 s / 28.5 tok/s (52.0 s) | **2.34 s / 27.6 tok/s** (75.5 s, 2,087 out tok) | — | **−9.5% TTFT** |
| **Replay L4 (24 turns): med TTFT / agg** | 6.46 s / 28.2 tok/s (88.7 s) | **3.74 s / 32.8 tok/s** (112.7 s, 3,695 out tok) | — | **−42.1% TTFT / +16.3% agg tok/s** |
| **Replay L8 (48 turns): cached / P90 / wall** | **85.1% / 16.26 s / 188.8 s (34.9 tok/s)** (8G SSD tier) | 40.3% / 49.8 s / 352.1 s (24.8 tok/s, 8,748 out tok) | — | GR8 `opt4` wins L8 (8G SSD tier + `SESS=8`) |
| **Concurrent decode (`×1 / ×2 / ×4 / ×8`)** | — | **27.3 / 39.5 / 57.9 / 59.4 tok/s** agg | — | Scales to **59.4 tok/s** agg |
| **Vision & tool calling** | 3/3 Vision + tools PASS | **3/3 Vision (`0.35–0.46 s` TTFT) + parallel tools PASS** | Same | Full native parity |
| **Host `MemAvailable` min / Swap** | 6.76 GiB / 0 B | **5.0 GiB min (`5,005 MiB`) / 0 B swap** (max `86°C`, `93.4 W`) | `4.1–4.2 GiB` (`mc=8, 111G`) | Zero-swap verified (497 samples) |

### Honest tradeoffs
- **Why single-stream short-context decode is 40.2–41.2 tok/s vs GR8 `opt4`'s 44.6 tok/s:** GB10 decode is pure LPDDR5X memory-bandwidth bound (`273 GB/s`). This checkpoint packs **+18.2% more bits per routed expert** (`2.375 bpw` Dual-Trellis QEC `0.045 nats KLD` vs `2.01 bpw` EXLR8) plus full MXFP8 DFlash2 (`2.18 GiB` vs ~0.55 GiB INT4 DFlash2) and lossless KV. That extra precision costs ~7.7–9.8% on short single-stream decode while delivering **+42.6% to +51.3% faster cold prefill**, **+57.4% faster prefill & +28.5% faster decode at 144K NIAH**, **1.5× faster cold boot**, and **up to 965K lossless KV**.
- **Why GR8 `opt4` still wins 8-session (`L8`) multi-turn replay:** GR8 `opt4` runs `SESS=8` with an 8 GiB persistent SSD prefix tier (`85.1%` cached across 48 turns). HyperFlare's default `mc=4, 110G` profile uses pure in-VRAM prefix caching (7 shared snapshot slots, zero SSD tier), so L1/L2/L4 achieve lower TTFT and L4 beats GR8 `opt4` on aggregate output (`32.8` vs `28.2 tok/s`), while L8 evicts snapshots at 8 concurrent sessions (`40.3%` cached). Use `--prefix-cache-disk` on `flare run` if you want SSD prefix retention for 8+ heavy concurrent sessions.
- **Why `mc=4, MEMORY_LIMIT=110G, --kv-cache-extend off` is the default profile:** On a `119.63 GiB` GB10 running background Docker containers (~4.3 GiB host baseline), `107.54 GiB` loaded weights/graphs + `2.26 GiB` KV (`253,952` tokens) + `1.5 GiB` `flare` host RSS keeps **`5.0 GiB` minimum `MemAvailable`** and **`0 B` swap** across the entire 17-minute stress suite (all 6 quality gates, 4K–128K prefill sweep, ×1–×8 concurrency sweep, and 90-turn L1/L2/L4/L8 replay). Pushing `MEMORY_LIMIT` to `113G` on a busy host leaves `<2.6 GiB` `MemAvailable` and risks unified-memory kernel lockups under heavy concurrent prefill; reserve `MAX_CONCURRENCY=2, MEMORY_LIMIT=113G` (`965,120` KV tokens) for single/dual-stream long-context sessions on an otherwise idle Spark.

## What makes TP=1 fit on a single 128 GB GB10

Upstream `brandonmusic/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC` ships **TP=4** per-expert P8 sidecars (`168` files = `42` routed MoE layers × `4` TP ranks). Previously, `hyperflare-recipes` only permitted `TP=4` and `TP=2` for GLM-5.3 TrellisMX and expanded CSF scales to ~`100 GiB`, which cannot fit in `119.63 GiB` unified memory.

Two minimal, purely export-time patches unlock lossless single-Spark TP=1 serving while keeping **`NVIDIA/hyperflare-inference` (`flare`) 100% stock upstream**:

1. **[`patches/01-flashinfer-glm53-tp1-trellismx.patch`](patches/01-flashinfer-glm53-tp1-trellismx.patch)** (SHA-256 `cc8164075c51abbd6fea059271480ef9a1b249d2090e5e06d3969ac5a5524dba`, against `local-inference-lab/flashinfer` @ `199b1f1b`, 4 files, `+318` lines):
   - Adds vectorized `encode_row_base_csf_plane` (`p8/rates.py`) and lossless 4-way `merge_tp4_quad_to_tp1(..., preserve_csf=True)` (`p8/tp2_merge.py`) merging all four TP4 rank sidecars (`w13` row-concatenated across `I_total`, `w2` column-concatenated across `I_total`) without re-quantizing or expanding CSF scale planes.
   - Defines `GLM53_PER_EXPERT_TP1_SERVING_OPTIONS` with **`csf_inline_scales=True`**, shrinking routed experts from ~`100 GiB` down to **`2,023.0 MiB/layer` (`82.97 GiB` across all 42 routed layers)**.
   - **Real Layer 3 GPU parity vs exact 4-rank TP4 AllReduce sum ([`tp1_p8_parity_layer003.json`](results/2026-12-30-gx10-hyperflare/tp1_p8_parity_layer003.json)):** `M=1..512` cosine similarity `0.999976–1.000057`, relative L2 `0.00232–0.00235`, max abs `0.00098–0.00171` — **6/6 PASS**.
2. **[`patches/02-recipes-glm53-tp1-trellismx.patch`](patches/02-recipes-glm53-tp1-trellismx.patch)** (SHA-256 `c9bbafb1ba5d612ad41ab0138563676ec46386aa0570bcadd7860dd9ea023455`, against `local-inference-lab/hyperflare-recipes` @ `d26b37a`, 3 files, `+186/-25` lines):
   - Enables `TP=1` in `trellismx.py` & `recipe.py`, evicts sidecar page cache via `POSIX_FADV_DONTNEED` during streaming load, and isolates each TP1 layer merge inside its own `CoreStorage.transient()` sub-pool (eliminating `+2.7 GiB/layer` MemPool fragmentation across heterogeneous per-expert rate layouts).
   - Enables tight-integrated unified-memory export in `bootstrap.py` (`_HEADROOM_BYTES = 1 GiB`, `tuning_growth_bytes_override(0)`, `worker_device_bytes_override(256 MiB)`), and places `vision_storage` (`1.61 GiB`) + `prefill_storage` (`2.62 GiB`) into `CoreStorage.scratch_pool()` unbacked during `capture_forwards` so the in-process forward compiler has headroom for full `NO_COMPILE=0` + PDL graph capture (`57` CUDA graphs, `3,030` functions, `0 B` swap).
   - Applies native `--online-mxfp8` to carrier dense + DFlash2 linear projections (keeping `embed_tokens`, `lm_head`, and `vision` in BF16) and `--draft-head-quantization nvfp4`.

## Pinned sources & checkpoints

| Component | Repository / Model | Pinned revision |
|---|---|---|
| Runtime (unmodified) | `NVIDIA/hyperflare-inference` (`flare` + `flare_heliopause`) | `3aaf16e66896e09b74ed522f22af05ad14c7ad52` |
| Kernel backend (+ patch 01) | `local-inference-lab/flashinfer` (`b12x`) | `199b1f1be5bb815f6601199186bf0a1329fa2a50` |
| Recipe exporter (+ patch 02) | `local-inference-lab/hyperflare-recipes` | `d26b37ab4b4f602905a3297703b22435f5eccb05` |
| Target checkpoint | `brandonmusic/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC` | `a3f64a5c24c76af785f260829051df1400c8d5b4` (`106 GiB`) |
| DFlash2 drafter | `incoai/GLM-5.3-Flash-DFlash2` (`CC BY-NC-ND 4.0`) | `6cc6c481eee930a5139619ed919f78726371adbc` (`2.18 GiB`) |

## Reproduce from scratch on a GB10

Requires a Linux `aarch64` NVIDIA GB10 (`128 GB` unified memory, CUDA 13+, Python 3.12, Rust toolchain for building `flare` + `flare_heliopause`) and ~`210 GiB` free disk during export (`106 GiB` source checkpoint + `99 GiB` exported native core; source shards can be deleted once exported). Always run CUDA workloads under `LimitMEMLOCK=infinity`.

```bash
# 1. Clone pinned repos and apply the two export-time patches
git clone https://github.com/NVIDIA/hyperflare-inference.git hyperflare && git -C hyperflare checkout 3aaf16e66896e09b74ed522f22af05ad14c7ad52
git clone https://github.com/local-inference-lab/flashinfer.git flashinfer && git -C flashinfer checkout 199b1f1be5bb815f6601199186bf0a1329fa2a50
git clone https://github.com/local-inference-lab/hyperflare-recipes.git recipes && git -C recipes checkout d26b37ab4b4f602905a3297703b22435f5eccb05

git -C flashinfer apply /path/to/hyperflare-trellismx/patches/01-flashinfer-glm53-tp1-trellismx.patch
git -C recipes    apply /path/to/hyperflare-trellismx/patches/02-recipes-glm53-tp1-trellismx.patch

# 2. Build stock pure-Rust `flare` CLI + `flare_heliopause` Python extension from `hyperflare/`
# 3. Download target checkpoint (a3f64a5c) + DFlash2 drafter (6cc6c481) into /home/sxuf/models/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC/
# 4. (Optional) Verify real Layer 3 TP4->TP1 GPU parity (~10 s)
systemd-run --user --wait --pipe --collect --property=LimitMEMLOCK=infinity \
  python scripts/test_glm53_tp1_p8_parity.py --layer 3

# 5. Prototype b12x SM121 autotune + shared-expert forward warmup (~20 min, cached to ~/.cache/b12x & ~/.cache/ignition)
systemd-run --user --wait --pipe --collect --property=LimitMEMLOCK=infinity \
  python scripts/warmup_glm53_b12x.py

# 6. Export full NO_COMPILE=0 + PDL TP=1 native core (~70 min, 0 B swap, outputs 99 GiB core under ~/.cache/flare/cores/)
systemd-run --user --wait --pipe --collect --property=LimitMEMLOCK=infinity \
  python scripts/export_glm53_v2.py

# 7. Serve via stock pure-Rust `flare run` (27.4 s cold boot, 253,952 lossless KV tokens, 5.0 GiB MemAvailable, 0 B swap)
systemd-run --user --unit=glm53-v2-flare --property=LimitMEMLOCK=infinity \
  bash scripts/serve_glm53_v2.sh
```

### Serving profiles (`scripts/serve_glm53_v2.sh`)

```bash
# Default (recommended): 27.4 s boot, mc=4, 253,952 lossless KV tokens, 5.0 GiB min MemAvailable, 0 B swap
bash scripts/serve_glm53_v2.sh

# Extended ~1M lossless KV profile (for single/dual-stream long context up to 965K tokens on an idle Spark):
MAX_CONCURRENCY=2 MEMORY_LIMIT=113G bash scripts/serve_glm53_v2.sh

# Higher single-stream decode / 33K prefill profile (mc=8, 246K KV, 41.2 tok/s decode, 1,821 tok/s 33K prefill):
MAX_CONCURRENCY=8 MEMORY_LIMIT=111G bash scripts/serve_glm53_v2.sh
```

## Raw receipts (`results/2026-12-30-gx10-hyperflare/`)

- [`tp1_p8_parity_layer003.json`](results/2026-12-30-gx10-hyperflare/tp1_p8_parity_layer003.json) — Real Layer 3 TP4→TP1 GPU parity (`M=1..512`, `cos >= 0.999976`, `2,023.0 MiB/layer`).
- [`gr8_decode_mc4_110g.jsonl`](results/2026-12-30-gx10-hyperflare/gr8_decode_mc4_110g.jsonl), [`gr8_prefill_mc4_110g.json`](results/2026-12-30-gx10-hyperflare/gr8_prefill_mc4_110g.json), [`gr8_replay_mc4_110g_all90.json`](results/2026-12-30-gx10-hyperflare/gr8_replay_mc4_110g_all90.json), [`gr8_replay_mc4_110g_summary.json`](results/2026-12-30-gx10-hyperflare/gr8_replay_mc4_110g_summary.json) — Default `mc=4, 110G` decode (`40.23 tok/s`), 33K prefill (`1,715.0 tok/s`), and complete 90-turn L1/L2/L4/L8 replay.
- [`quality_and_sweeps_mc4_110g.json`](results/2026-12-30-gx10-hyperflare/quality_and_sweeps_mc4_110g.json) & [`telemetry_mc4_110g_summary.json`](results/2026-12-30-gx10-hyperflare/telemetry_mc4_110g_summary.json) — 6/6 quality gates (exact math, parallel tools, 3× Vision, 143.6K NIAH at `1,802.6 tok/s` PF / `47.8 tok/s` dec), 4K–128K prefill sweep, ×1–×8 concurrency sweep (`59.4 tok/s` peak), and 497-sample telemetry (`5,005 MiB` min `MemAvailable`, `0 B` swap, `86°C` / `93.4 W` peak).
- [`gr8_decode_mc8_111g.jsonl`](results/2026-12-30-gx10-hyperflare/gr8_decode_mc8_111g.jsonl), [`gr8_prefill_mc8_111g.json`](results/2026-12-30-gx10-hyperflare/gr8_prefill_mc8_111g.json), [`models_mc8_111g.json`](results/2026-12-30-gx10-hyperflare/models_mc8_111g.json) — `mc=8, 111G` decode (`41.19 tok/s`) and 33K prefill (`1,820.6 tok/s`).
- [`quality_gates_mc2.json`](results/2026-12-30-gx10-hyperflare/quality_gates_mc2.json), [`gr8_decode_mc2.jsonl`](results/2026-12-30-gx10-hyperflare/gr8_decode_mc2.jsonl), [`gr8_prefill_mc2.json`](results/2026-12-30-gx10-hyperflare/gr8_prefill_mc2.json) — `mc=2, 113G` (`965,120` KV tokens) verification including **335,950-token NIAH PASS** (`1,656.8 tok/s` PF, `41.69 tok/s` dec).
