# GLM-5.3-Flash — Pure-Rust HyperFlare EXL3 `mul1` + NVFP4 Dense on One NVIDIA GB10

**`27.1s` cold startup**, **`1,517,056` KV tokens** (`10.7 GiB` KV pool, full **`1,048,576`** per-request context + `59` shared prefix snapshot slots), **`1,192.7 tok/s`** cold 58.8K prefill (**`379.8 ms`** Turn-2 cached TTFT at `99.96%` hit), **`79.89 wall` / `90.49 GPU agg tok/s`** across **8 concurrent agents**, **`46.66 tok/s`** verbatim code edits, **`31.97 / 32.33 tok/s`** single-stream 4-workload decode, **lossless BF16 vision** (`413.9 ms` TTFT), and **native tool calling** on one NVIDIA GB10 (DGX Spark / ASUS Ascent GX10, 128 GB unified RAM, **`0 B` swap**).

Uses the exact same open-source **`91.02 GiB`** EXL3 checkpoint as [`exl3-mixed-k2k3/`](../exl3-mixed-k2k3/README.md) ([`tekosML/GLM-5.3-Flash-EXL3-91GB`](https://huggingface.co/tekosML/GLM-5.3-Flash-EXL3-91GB), `mul1` codebook `0x83DCD12D`, K2/K3 routed experts + K6 dense/attention/shared + BF16 vision + K3 MTP L45), exported once into a persistent native HyperFlare `.core` and served by the pure-Rust `flare run` engine (zero Python / PyTorch runtime overhead at serving time).


![GLM-5.3-Flash HyperFlare EXL3 live capture](assets/glm53-hyperflare-exl3-live.png)

> Real-time 1080p 60fps capture ([`assets/glm53-hyperflare-exl3-live.mp4`](assets/glm53-hyperflare-exl3-live.mp4) · [`assets/glm53-hyperflare-exl3-live.json`](assets/glm53-hyperflare-exl3-live.json)): **`44.9 tok/s`** avg / **`49.9 tok/s`** peak (`590` tokens in `13.1 s`, `85%` MTP acceptance) streamed live from pure-Rust `flare run` on 1× GB10.

## Why pick this lane?

| Priority | Best Lane |
|---|---|
| **Fastest single-stream decode & verbatim code edits** | [`exl3-mixed-k2k3/`](../exl3-mixed-k2k3/README.md) (`48.5` greedy, `80–85` edit via `BC_SAM` + stride draft, `384K` FP16 KV) |
| **Massive context (`1.52M` KV pool / `1M` max), 8-agent concurrency (`80–90 agg tok/s`), `1,193 tok/s` cold prefill, `27s` pure-Rust boot & BF16 Vision on open EXL3 weights** | **`hyperflare-exl3/` (this lane)** |
| **Docker single-container `1,203 tok/s` prefill + 8G SSD cache** | [`gr8/`](../gr8/README.md) (`44.6` decode, `262K` INT4 KV) |

## Run it

On an idle GB10 with CUDA 13.x, `uv`, and Rust (`cargo`):

```bash
git clone https://github.com/sxuff/glm53-flash-single-spark.git
cd glm53-flash-single-spark/hyperflare-exl3
bash run.sh --check   # read-only preflight (patch SHA-256, SM121, RAM, disk, dry-run command)
bash run.sh           # builds patched stack, exports native core if missing, serves via `flare run` on :8000
```

Once the `.core` is exported into `~/.cache/flare/cores/`, subsequent boots take **`~27s`** directly via pure-Rust `flare run`:

```bash
HOST=0.0.0.0 PORT=8000 MTP_DRAFT_TOKENS=3 ./scripts/serve_flare.sh
```

To install as a swap-free user systemd service (`LimitMEMLOCK=infinity`, `MemoryHigh=112G`, `MemoryMax=116G`, `MemorySwapMax=0`):

```bash
mkdir -p ~/.config/systemd/user
cp systemd/glm53-hyperflare-spark.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now glm53-hyperflare-spark.service
curl -s http://127.0.0.1:8000/v1/models
```

> **Note:** Exporting the persistent `.core` requires **~95 GiB free disk** under `~/.cache/flare/cores` (in addition to the 91 GiB source checkpoint). First-time `--autotune-effort default` + Torch Inductor compilation takes ~40 min once and caches all kernels/forwards permanently under `~/.cache/flare/kernels/`.

## Pins

| Component | Exact Pin |
|---|---|
| Checkpoint | [`tekosML/GLM-5.3-Flash-EXL3-91GB`](https://huggingface.co/tekosML/GLM-5.3-Flash-EXL3-91GB) @ `fccd22498300804272b6eb7df8e3d4b0b4d4ee67` (`91.02 GiB`, 14 shards, `mul1` codebook, BF16 vision + K3 MTP L45) |
| HyperFlare runtime | `https://github.com/NVIDIA/hyperflare-inference` @ `c9c0c36410adef787062a47f178e0089035dab3e` |
| HyperFlare recipes | `https://github.com/local-inference-lab/hyperflare-recipes` @ `58c86ad8f931b2b603a00323cc8a009b7f67c981` |
| FlashInfer (`b12x` `mul1`) | `https://github.com/local-inference-lab/flashinfer` @ `03328b4a663864ef233962fa633f28043ef5acdd` |
| Recipes patch | [`patches/hyperflare_recipes_glm53_exl3.patch`](patches/hyperflare_recipes_glm53_exl3.patch) (`sha256: e4930aaae0da98ea4f18a6834edaf055cfbf68c70e88b7c2b3397e720dbdba34`, 7 files) |

## What `hyperflare_recipes_glm53_exl3.patch` does

1. **Native `b12x` EXL3 `mul1` (`0x83DCD12D`) routed MoE loader (`recipes/glm53/exl3.py`, `weights.py`, `recipe.py`):**
   - Directly repacks uniform-per-layer `K=2` and `K=3` routed experts (`288` experts, `top_k=8`, `swiglu_limit=10.0`) from `safetensors` CPU mmap into `b12x` W4A16 Trellis MoE storage (`530.6s -> 98.0s` load, single-layer GPU parity `cos=0.999998`, `rel_l2=0.00172–0.00175`).
   - Handles GLM-5.3's fused KDA `qkv_proj` + fused `conv1d.weight`, `F16 -> BF16` auto-cast, `indexer.index_kpool_compress_ape` `F32 -> BF16` cast for `b12x`, BF16 Vision (`_PlainDirectWeightLoader`), MTP L45 `eh_proj` + `mul1` experts, and canonical `zai-org/GLM-5.3-Flash` `chat_template.jinja` SHA-256 routing (`frontend.py`).
2. **Opt-in on-the-fly NVFP4 W4A16 packing for non-routed `K=6` projections (`HYPERFLARE_GLM53_EXL3_DENSE=nvfp4`):**
   - Default remains lossless `mxfp8` (zero behavioral change for upstream PR compatibility).
   - Setting `HYPERFLARE_GLM53_EXL3_DENSE=nvfp4` packs the large bandwidth-bound backbone linears (34 KDA `qkv_proj`/`o_proj`, 11 MLA `o_proj`, 3 dense MLPs, 42 shared experts) on the fly during export into uncalibrated NVFP4 W4A16 (`~0.9956` per-layer cosine, **1.6×–2.65× faster at `M=1..4`**) while keeping **lossless MXFP8** on `lm_head`, MLA `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, and MTP L45.
   - Cuts resident weights by **`3.17 GiB`** (`93.72 -> 90.55 GiB`) and decode step latency by **`-15.0 ms/step`** (`B=1 W=4: 90.6 -> 75.1 ms`, `B=1 W=1: 55.6 -> 44.1 ms`), unlocking full Vision + 8-agent concurrency + `1.52M` KV tokens in `flare run`.
3. **Upstream trellis MoE fix (`components/moe.py`):** Fixes `record_routed_expert_tensors()` accessing `impl.device` on `B12XFP4ExpertWeights` and gates `lut_e4m3` LUT metadata on `codebook == "lut_e4m3"`.
4. **Tests (`tests/recipes/test_glm53_exl3.py`):** **`52 passed, 20 skipped, 0 failed`** across `test_glm53_exl3.py`, `test_glm53_weights.py`, and `test_glm53_bootstrap.py` (including live CUDA verification of both `mxfp8` and `nvfp4` modes when `GLM53_EXL3_MODEL_DIR` is set).

## Measured Production Results (`flare run`, 1× GB10, `0 B` swap)

Full JSON receipt: [`results/hyperflare-exl3-nvfp4-spark.json`](results/hyperflare-exl3-nvfp4-spark.json).

### Startup & Memory Footprint (`flare run --offline --mtp-draft-tokens 3`)

- **Cold startup:** **`27.1s`** (`90.5 GiB` weights in `18.1s`, `2,217` kernels + `50` CUDA graphs uploaded in `0.8s`)
- **KV cache allocated automatically:** **`10.7 GiB` · `1,517,056` KV tokens** (`5,926` pages × `256` tokens, **`59` shared prefix snapshot slots**, up to `1,048,576` tokens per request)
- **Live host memory:** `7.5 GiB MemAvailable`, **`0 B` swap**

### Throughput & Quality

| Workload | Pure-Rust `flare run` (`NVFP4` dense, `MTP=3`) | Diagnostic `debug-serve` (`MXFP8` dense, `MTP=3`) | Notes |
|---|---:|---:|---|
| **Single-stream 4-prompt mean (greedy)** | **`31.97 tok/s`** (`code 35.11`, `math 32.72`, `struct 31.79`, `prose 28.25`) | `28.13 tok/s` | `B=1 W=1: 44.1 ms`, `B=1 W=4: 75.1 ms` |
| **Single-stream 4-prompt mean (sampled `T=0.7`)** | **`32.33 tok/s`** (`code 35.04`, `math 32.55`, `struct 31.75`, `prose 29.97`) | `27.11 tok/s` | `104–106 ms` cached TTFT |
| **Agentic verbatim file edit (greedy)** | **`46.66 tok/s`** (`46.68 GPU tok/s`) | `35.30 tok/s` | `3.66/4.0` tok/step at `B=1 W=4` (`78.3 ms`) |
| **Cold 14.5K prefill (`cached=0`)** | **`1,152.2 tok/s`** (`12.62 s` TTFT) | `1,168.0 tok/s` *(1.5K diag)* | Needle `FLARE-8K-77` **PASS** |
| **Cold 58.8K prefill (`cached=0`)** | **`1,192.7 tok/s`** (`49.27 s` TTFT) | *(exceeded diag KV)* | Needle `FLARE-32K-99` **PASS** |
| **58.8K Turn-2 cached TTFT** | **`379.8 ms`** (`58,765 / 58,788` = **`99.96%`** hit) | — | Exact passkey recall **PASS** |
| **4-agent concurrent (4×200t)** | **`57.28 wall` / `64.56 GPU agg tok/s`** (`16.11 tok/s`/stream) | `48.81 / 57.0` | Zero queuing |
| **8-agent concurrent (8×200t)** | **`79.89 wall` / `90.49 GPU agg tok/s`** (`10.71 tok/s`/stream) | *(didn't fit w/ Vision)* | Peak **`107.2 GPU tok/s`** (`B=4 W=4`), `0 B` swap |
| **BF16 Vision** | **`413.9 ms` TTFT** — **PASS** | `564 ms` — **PASS** | 2-color PNG (`Red` left / `Blue` right) |
| **Structured tool calling** | **PASS** | **PASS** | `get_weather({"city":"Paris","unit":"celsius"})` |
| **Executable Python & math** | **PASS** | **PASS** | `LRUCache` O(1) assertions + `(37*43)-(19*29)+112 = 1152` + Kahneman bat-and-ball |

### Why `--mtp-draft-tokens 3` is recommended at runtime

We exported with `--mtp-draft-tokens 5` (`W=1,2,4,6` graphs captured), and benchmarked both `MTP=5` and `MTP=3`. Even on verbatim code edits, `B=1 W=4` hit **`46.91 GPU tok/s`** (`3.69/4` accepted in `78.7 ms`), while `B=1 W=6` dropped to `37.91 GPU tok/s` (`4.00/6` in `105.5 ms`) because GLM-5.3's 1-layer MTP draft accuracy falls off past depth 3 while activating ~42 unique experts out of 288. Running `flare run --mtp-draft-tokens 3` keeps the engine strictly in the fast `W=1,2,4` sweet spot.
