# GLM-5.3 Flash on a single Spark

Four flagship single-GB10 (NVIDIA DGX Spark / ASUS Ascent GX10, 128 GB unified RAM) recipes — pick by priority:

| Flagship Lane | Decode (4-prompt mean) | Agentic / Multi-Turn / Concurrent | Cold 32–33K Prefill | KV Cache & Weights | Context (`0 B` swap) | Stack |
|---|---:|---:|---:|---|---:|---|
| **[HyperFlare TrellisMX 2.375bpw QEC + DFlash2](hyperflare-trellismx/README.md)** *(Dec 30 — new)* | `40.23` (`mc=4`) / `41.19` (`mc=8`) (**+26–29%** vs HyperFlare EXL3) | **`1.27 s`** L1 TTFT (`33.7 s` wall) · **`32.8 tok/s`** L4 · **`59.4 tok/s`** agg ×8 · **47.8 tok/s** @ 144K NIAH | **`1,715–1,821 tok/s`** (**flat `1,811`** to 128K; **`1,803`** @ 144K) | **Lossless KV** + **2.375 bpw Dual-Trellis QEC (`0.045 nats KLD`)** + MXFP8 dense/DFlash2 (`MTP=7`) + BF16 vision | **`254K` (`mc=4`) → `965K` (`mc=2`)** (`336K` NIAH PASS) | **100% stock pure-Rust `flare run`** (`27.4 s` boot) + 2 export-time TP4→TP1 patches |
| **[Native EXL3 Mixed-K2/K3](exl3-mixed-k2k3/README.md)** | **`48.49`** greedy / **`43.11`** sampled (`38.00 / 34.98` w/o stride) | **`80.3–85.4`** / **`81.4 tok/s`** (edit / vision+edit) | `870.8` (`898.3` @ 8K chunk) | **Lossless FP16 MLA KV** + 91.02 GiB `2/3/6-bit` EXL3 + lossless FP16 vision | **`384K`** | 100% open-source patched ExLlamaV3 `1.7.0` + [`serve_exl3.py`](exl3-mixed-k2k3/scripts/serve_exl3.py) |
| **[HyperFlare EXL3+NVFP4 (Pure Rust)](hyperflare-exl3/README.md)** | `31.97` greedy / `32.33` sampled (`46.66` edit) | **`79.9 wall / 90.5 GPU agg tok/s`** (8-agent) · **`379.8 ms`** 59K Turn-2 | `1,192.7 tok/s` (58.8K) | **`1.52M` KV pool (`59` prefix slots)** + `90.5 GiB` EXL3 `mul1` + NVFP4 dense + BF16 vision | **`1M` (`1.52M` pool)** | Pure-Rust `flare run` (`27.1s` boot) + patched `hyperflare-recipes` |
| **[GR8 `opt4`](#gr8-opt4-recipe)** | `44.62` (`45.15` @ `MTP=1`) | `1.70 s` L1 TTFT / **8-session L8 (`188.8 s`, `85.1%` cached)** | `1,203 tok/s` | INT4 KV + KindlingAI EXLR8 `bit201` + INT4 DFlash2 + vision | `262K` | Docker + patched GR8 `v1.7.1` + 8G SSD cache |

## HyperFlare TrellisMX `2.375bpw QEC` + `DFlash2` (`hyperflare-trellismx/`, Dec 30 Pure-Rust `flare`)

First **TP=1 single-GB10 port** of [`brandonmusic/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC`](https://huggingface.co/brandonmusic/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC) (`2.375 bpw` 4-rate `{k2, p25, k3, k4}` Dual-Trellis QEC, `0.045 nats KLD` vs BF16) + [`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (`block_size=8`, `MTP=7`, MXFP8 linear projections + NVFP4 draft head) with **native BF16 vision**, **lossless KV cache**, and **100% unmodified stock Dec 30 pure-Rust `flare`** ([`hyperflare-trellismx/README.md`](hyperflare-trellismx/README.md) · [`results/2026-12-30-gx10-hyperflare/`](hyperflare-trellismx/results/2026-12-30-gx10-hyperflare/)).

### Run it (HyperFlare TrellisMX)

```bash
git clone https://github.com/sxuff/glm53-flash-single-spark.git
cd glm53-flash-single-spark/hyperflare-trellismx
# After applying the two export-time patches + one-time warmup & export (see hyperflare-trellismx/README.md):
systemd-run --user --unit=glm53-v2-flare --property=LimitMEMLOCK=infinity \
  bash scripts/serve_glm53_v2.sh
```

### Highlights (`hyperflare-trellismx`)

- **Fastest cold prefill on a single Spark:** **`1,715.0 tok/s`** (`mc=4, 110G`) / **`1,820.6 tok/s`** (`mc=8, 111G`) on GR8 `opt4`'s exact 33K cold prefill probes (**+42.6% to +51.3%** vs GR8 `opt4`'s `1,203 tok/s`, **+44% to +53%** vs `hyperflare-exl3`), staying rock-flat at **`1,688 → 1,814 → 1,811 tok/s`** from 4K through 128K (`128K` in `72.1 s`).
- **Highest precision + native DFlash2 decode:** **`40.23 tok/s`** (`mc=4`) / **`41.19 tok/s`** (`mc=8`) on the 4-prompt GR8 decode suite (**+25.8% to +28.8%** over `hyperflare-exl3`'s `31.97 tok/s`), scaling to **`57.9 / 59.4 tok/s`** aggregate at `×4 / ×8` concurrency, with **3/3 native Vision VQA**, **parallel tool calling**, and **exact math (`49.6 tok/s`)** all passing.
- **Long-context NIAH & lossless KV:** Passes **`143,550`-token NIAH (`ATLAS-8319-COBALT`)** at **`1,802.6 tok/s` prefill (`79.6 s` TTFT)** and **`47.83 tok/s` decode** (**+57.4% prefill / +28.5% decode** vs GR8 `opt4`'s 139K NIAH) in the default `mc=4, 110G` profile (`253,952` KV tokens, `5.0 GiB` min `MemAvailable`, `0 B` swap); and passes **`335,950`-token NIAH** (`1,656.8 tok/s` PF, `41.69 tok/s` dec) in the `mc=2, 113G` extended-KV profile (**`965,120` lossless KV tokens**).
- **Lossless TP4→TP1 merge + inline CSF (`0` runtime forks):** Two small export-time patches ([`01-flashinfer-glm53-tp1-trellismx.patch`](hyperflare-trellismx/patches/01-flashinfer-glm53-tp1-trellismx.patch), [`02-recipes-glm53-tp1-trellismx.patch`](hyperflare-trellismx/patches/02-recipes-glm53-tp1-trellismx.patch)) merge the 4-rank TP4 sidecars losslessly (`cos >= 0.999976` vs exact TP4 AllReduce on real Layer 3) with `csf_inline_scales=True` (`2,023 MiB/layer` = `82.97 GiB` routed experts), export `57` PDL-compiled CUDA graphs (`NO_COMPILE=0`), and boot on stock `flare run` in **`27.4 s`** (**−33%** vs GR8 `opt4`'s `41 s`).

---

## Native EXL3 Mixed-K2/K3 (`exl3-mixed-k2k3/`, Patched ExLlamaV3 `1.7.0` GB10 v3.1)

**48.49 tok/s** greedy / **43.11 tok/s** official sampled (`T=1.0, p=0.95`) 4-workload decode (**38.00 / 34.98 tok/s** with `EXL3_STRIDE_DRAFT=0`), **80.27–85.38 tok/s** agentic code edits, **81.37 tok/s** Vision + Agentic Edit, **870.8–898.3 tok/s** cold 32K prefill, **lossless FP16 MLA KV cache**, **lossless FP16 vision**, **3-bit MTP**, and **384K context (`0 B` swap)** using [`tekosML/GLM-5.3-Flash-EXL3-91GB`](https://huggingface.co/tekosML/GLM-5.3-Flash-EXL3-91GB) (`38.69 dB` SQNR / `99.81%` cosine similarity) and bit-exact GB10 CUDA/C++/Python patches ([`exl3-mixed-k2k3/README.md`](exl3-mixed-k2k3/README.md) · [`INVARIANTS.md`](exl3-mixed-k2k3/INVARIANTS.md) · [`results/exl3-mixed-k2k3-spark.json`](exl3-mixed-k2k3/results/exl3-mixed-k2k3-spark.json)).

### Run it (Native EXL3 Mixed-K2/K3)

```bash
git clone https://github.com/sxuff/glm53-flash-single-spark.git
cd glm53-flash-single-spark/exl3-mixed-k2k3
bash run.sh
```

`bash run.sh --check` runs a read-only preflight (verifies patch SHA-256 `6ae1f0ab...`, SM121, RAM, and prints the exact command). `bash run.sh` builds patched ExLlamaV3 `1.7.0` (`1a57275` + [`exllamav3_gb10_glm53.patch`](exl3-mixed-k2k3/patches/exllamav3_gb10_glm53.patch)) for `sm_121`, downloads `tekosML/GLM-5.3-Flash-EXL3-91GB` if missing, and serves an OpenAI-compatible API on port 8000 (`MAX_NUM_TOKENS=393216`, `MAX_CHUNK_SIZE=6144`, `ADAPTIVE_HYBRID_TOKENS=15`, verbatim `<tool_call>` XML replay for 95–99% multi-turn prefix cache hits, `256 MiB` bounded image cache, live `/health` telemetry).

### Highlights (`exl3-mixed-k2k3` v3.1)

- **Decode (`k=3` 3-bit MTP + L2-resident `SparseHead(2048)` + unified adaptive `BC_SAM` up to 15 tokens):** **48.49 tok/s** greedy / **43.11 tok/s** official sampled (`T=1.0, p=0.95`) with `EXL3_STRIDE_DRAFT=1` (`code=33.61, math=38.29, prose=32.39, structured=89.67`), or **38.00 / 34.98 tok/s** with `EXL3_STRIDE_DRAFT=0` (pure MTP + `BC_SAM`). **96.6%** of GB10's physical DRAM bandwidth roofline (`76.26` vs `73.7 ms/step`).
- **Agentic & Multimodal Edits:** **80.27 tok/s** Turn 1 (cold, 408t), **85.38 tok/s** Turn 2 (`768/877` cached), and **81.37 tok/s** Vision + Agentic Edit (image attached, byte-identical output verified).
- **Cold Prefill (`cached=0`, `EXL3_HC_PREFILL_MR=1` + `EXL3_RECURRENT_DEVICE_POOL=1`):** **800.2 tok/s** (8K) / **870.8 tok/s** (32K) at `MAX_CHUNK_SIZE=6144` (384K production default, `~655 MiB` extra headroom), or **833.4 / 898.3 tok/s** at `MAX_CHUNK_SIZE=8192`. **5/5** needle recall (1K–32K) and `669.6 ms` 16K Turn-2 cached TTFT (`99.91%` hit).
- **384K Live Safety (`0 B` swap):** `98.73 GiB` CUDA alloc / `99.24 GiB` reserved, `~9.0 GiB` `MemAvailable`, `MemoryHigh=108G`, `MemoryMax=112G`, `MemorySwapMax=0`. Verified by `python3 exl3-mixed-k2k3/tests/verify_invariants.py --gpu` (all 24 invariants + CUDA kernels bit-exact).

---

## Pure-Rust HyperFlare EXL3 `mul1` + NVFP4 Dense (`hyperflare-exl3/`)

**`27.1s` cold startup**, **`1,517,056` KV tokens** (`10.7 GiB` KV pool, full **`1M` context** per request + `59` shared prefix snapshot slots), **`1,192.7 tok/s`** cold 58.8K prefill (**`379.8 ms`** Turn-2 cached TTFT at `99.96%` hit), **`79.89 wall` / `90.49 GPU agg tok/s`** across **8 concurrent agents** (peak `107.2 GPU tok/s`), **`46.66 tok/s`** verbatim code edits, **`31.97 / 32.33 tok/s`** single-stream decode, **lossless BF16 vision** (`413.9 ms` TTFT), and **tool calling** (`0 B` swap) — using the exact same open [`tekosML/GLM-5.3-Flash-EXL3-91GB`](https://huggingface.co/tekosML/GLM-5.3-Flash-EXL3-91GB) checkpoint ([`hyperflare-exl3/README.md`](hyperflare-exl3/README.md) · [`results/hyperflare-exl3-nvfp4-spark.json`](hyperflare-exl3/results/hyperflare-exl3-nvfp4-spark.json)).


![GLM-5.3-Flash HyperFlare EXL3 live capture](hyperflare-exl3/assets/glm53-hyperflare-exl3-live.png)

> Real-time 1080p 60fps capture ([`hyperflare-exl3/assets/glm53-hyperflare-exl3-live.mp4`](hyperflare-exl3/assets/glm53-hyperflare-exl3-live.mp4)): **`44.9 tok/s`** avg / **`49.9 tok/s`** peak (`590` tokens in `13.1 s`, `85%` MTP acceptance) streamed live from pure-Rust `flare run`.

### Run it (HyperFlare EXL3)

```bash
git clone https://github.com/sxuff/glm53-flash-single-spark.git
cd glm53-flash-single-spark/hyperflare-exl3
bash run.sh --check   # preflight check (patch SHA-256, SM121, RAM, disk)
bash run.sh           # builds patched stack, exports persistent core, serves via pure-Rust `flare run` on :8000
```

### Highlights (`hyperflare-exl3`)

- **Native `b12x` EXL3 `mul1` MoE + on-the-fly NVFP4 dense (`HYPERFLARE_GLM53_EXL3_DENSE=nvfp4`):** Routed K2/K3 experts load directly into `b12x` W4A16 Trellis MoE (`cos=0.999998`); large non-routed K6 linears pack on the fly into NVFP4 W4A16 (saving `3.17 GiB` RAM and `-15 ms/step`), while `lm_head`, MLA `q_a`/`q_b`/`kv_a`, and MTP L45 stay lossless MXFP8 (`52/52` unit + live CUDA tests passing).
- **Zero-Python serving & huge context:** Pure-Rust `flare run` drops PyTorch runtime overhead, booting `90.5 GiB` weights in **`27.1s`** and allocating **`1.52M` KV tokens** + `59` prefix snapshot slots with `7.5 GiB MemAvailable` and `0 B` swap.
- **Long-context prefill & multi-agent serving:** **`1,152.2 tok/s`** (14.5K) and **`1,192.7 tok/s`** (58.8K) true cold prefill (`cached=0`, 2/2 needle recall PASS), **`379.8 ms`** 58.8K Turn-2 cached TTFT (`99.96%` hit), **`57.28 wall / 64.56 GPU`** (4-agent), and **`79.89 wall / 90.49 GPU agg tok/s`** (8-agent).

---

## GR8 `opt4` recipe

**44.6 tok/s** single-stream decode (**45.2 tok/s** at `MTP=1`), **1,203 tok/s** cold 33K prefill, native **vision**, **tool calling**, and **262K context** for GLM-5.3 Flash on one NVIDIA GB10, served by GR8 (`opt4`) with KindlingAI's EXLR8 `bit201` checkpoint, INT4 KV cache, native INT4 DFlash2 drafting with 2-bit shortlist heads, and shared-prefix waterfill scheduling.

Measured on an ASUS Ascent GX10 (NVIDIA GB10, the same chip as DGX Spark, 128 GB unified memory). [Full GR8 `opt4` recipe](gr8/README.md) · [Nov 30 `opt4` receipts](gr8/results/2026-11-30-gx10-opt4/README.md) · [Earlier Nov 18 turn-tail comparison](gr8/results/2026-11-18-gx10/README.md)

## Run it

On an idle GB10 with Docker and the NVIDIA Container Toolkit:

```bash
git clone https://github.com/sxuff/glm53-flash-single-spark.git
cd glm53-flash-single-spark/gr8
bash run.sh
```

The launcher builds the patched `opt4` image if needed, converts the pinned DFlash2 drafter to native INT4 (`tp1-int4`) inside `glm53f-cache` on first launch, serves on port 8000 (`CAP=262144`, `SESS=8`, `MTP=3`, 8G SSD cache, vision enabled), and checks for a real chat answer. It needs 108 GiB of available host memory at startup and at least 87 GB of disk for the model and drafter. `bash run.sh --stop` shuts it down; `MTP=1 bash run.sh` leaves ~11.5 GiB free RAM (45.2 tok/s single-stream); `bash run.sh parity` serves the bit-exact greedy parity profile. [Requirements and individual steps](gr8/README.md#run-it)

## Measured (`gr8-tail:2` → `opt4`)

- **44.62 tok/s** decode mean of four prompt medians at `MTP=3` (**45.15 tok/s** at `MTP=1`), up from **39.72 tok/s** on the previous `gr8-tail:2` recipe (**+12.3% / +13.7%**).
- **1,203 tok/s** cold ~33K prefill (27.7 s), up from **942 tok/s** (35.4 s) (**+27.7%**).
- **1.70 s** median first-token wait in a single six-turn code-review session (down from **2.23 s**, **−23.8%**; wall time **47.0 s → 38.4 s**).
- **Eight concurrent sessions (48 turns):** raising the SSD cache tier to 8G with `MTP=3` and shared-prefix waterfill scheduling fixed the opening-turn cache cliff — cached input rose from **72.9% → 85.1%**, P90 TTFT dropped **50.48 s → 16.26 s (−67.8%)**, and wall time fell **290.1 s → 188.8 s (−34.9%)**.
- **Vision, tools & long context:** 1-image, 2-image, 512×256 striped image, and structured tool calls all pass; 138,815-token needle retrieval passes at 1,145.5 tok/s prefill (`CAP=262144`).
- **4/4 exact greedy parity** (SHA-256 match vs stock GR8 `v1.7.1`) verified in `parity` mode (`GR8_GLM53F_PF_SPARSE_MLA_V2=0`). Default `opt4` enables sparse-MLA v2 prefill for the +27.7% prefill speedup.

[What `opt4` changes](gr8/README.md#what-glm53f-opt4patch-changes) · [Reproduce the comparison](gr8/README.md#reproduce-the-comparison)

## Previous recipe: TensorFold Mosaic

0xSero's GLM-5.3 Flash M288 Mosaic 12L on TensorFold, the earlier headline of this repository: 30.73 tok/s, vision, 262,144-token context. Everything below is unchanged from that recipe.

### Run it

The command below launches the TensorFold Mosaic recipe from the repository root.

```bash
git clone https://github.com/sxuff/glm53-flash-single-spark && cd glm53-flash-single-spark && ./run.sh
```

Expected: **30.73 tok/s** decode, mean of four prompt medians, single stream — receipt: [`results/glm53-mosaic-decode-20261005.json`](results/glm53-mosaic-decode-20261005.json). That figure was measured at 2,560 cache slots; `run.sh` serves the 262,144-slot profile below.

`./run.sh --check` changes nothing and reports what it would do; `./run.sh --stop` stops the server. The script checks for a GB10 (SM121), 103.5 GiB of available memory (the loader's planned peak plus the 5 GiB reserve) and a free port 8002, which the server binds on 127.0.0.1 and cannot change. It then checks out TensorFold at the pinned commit and applies patches 01–04 and 07 after checking each one's SHA-256. It installs the hash-pinned `transformers==5.17.0` overlay the host used and downloads the checkpoint at the pinned revision, verifying every file by SHA-256. The large files' hashes come from the Hub's LFS metadata at that revision; the small ones were hashed from the Hub at that revision. Finally it starts the container in the background. `HF_TOKEN` is read from the environment only.

The runtime image is pulled from `ghcr.io/sxuff/glm53-tensorfold-runtime@sha256:b9b29ebb48b11026e4ee278d8ee4c2c20f168fdcc433359e883c7a8c2dfb5e18` (14.9 GB compressed, 33.6 GB unpacked). That manifest's config digest is the image ID under Recipe below. It is the exact image behind the receipts, published as-is and not rebuilt.

0xSero's GLM-5.3 Flash M288 Mosaic 12L (EXL3, 2.05 bpw with 12 layers of 3-bit experts) on one NVIDIA GB10, served by TensorFold 0.6.5 with exact MTP behind an OpenAI-compatible endpoint: 30.73 tok/s, 262,144-token context, vision, prompt state reused between turns.

![GLM-5.3 Flash M288 Mosaic 12L on one NVIDIA GB10: 30.73 tok/s with TensorFold](assets/glm53-mosaic-tensorfold-result-card.png)

### What it is

0xSero's [GLM-5.3-Flash EXL3 M288 Mosaic 12L](https://huggingface.co/0xSero/GLM-5.3-Flash-EXL3-Spark) takes the routed experts of 12 layers (3, 32, 33, 36 to 44) from the 3.05 bpw pack and keeps everything else, including the MTP layer, byte-identical to the 2.05 bpw base. 0xSero reports it better than the base on 32 of 32 test rows, +1.94 points of agreement with the full model and 5.9% lower perplexity. Those quality figures are 0xSero's and were not re-measured here. 0xSero's own runtime serves it at 9 to 10 tok/s without MTP.

### Measured

The TensorFold port refused any routed expert that was not 2-bit. [`03-mosaic-mixed-width-experts.patch`](patches/03-mosaic-mixed-width-experts.patch) admits 2-bit and 3-bit experts side by side; the grouped kernel already reads a width per expert. With it the mosaic runs with exact MTP:

- **30.73 tok/s** decode on four fixed prompts, 400 tokens, temperature 0, median of 3 runs per prompt. That is **2.64×** the [first deployment](exllamav3/results/glm53-phase0-2026-09-22.md)'s 11.63 tok/s and **0.94×** the 2.05 base run in the same session (32.56 tok/s).
- **Drafted output matched serial token for token on 4 of 4 prompts**, on both the mosaic and the base. Draft acceptance 0.763 against 0.775; serial decode 22.73 against 23.83 tok/s.
- **+10.1 GiB of weights** (89.4 against 79.3 GiB of tensors). Peak GPU memory reserved at 2,560 slots: 90.55 against 79.69 GiB.

| Prompt | Mosaic | 2.05 base |
|---|---:|---:|
| Code | 30.64 tok/s | 31.85 tok/s |
| Math | 31.82 tok/s | 31.68 tok/s |
| Prose | 26.77 tok/s | 31.15 tok/s |
| Structured | 33.67 tok/s | 35.57 tok/s |

Served with vision at 131,072 slots and a 7 GiB host reserve, it found a code planted in a 75,041-token prompt (one run, about 287 tok/s fill) and read a test image correctly; host memory never fell below 11.2 GiB. At 262,144 slots with a 5 GiB reserve it loads with 10.5 GiB free and served a 224-request agent session with 97.6% of prompt tokens resumed from stored state. **Prompts beyond 75K tokens have not been checked on the mosaic.**

Receipts: [decode and exactness](results/glm53-mosaic-decode-20261005.json) · [artifact census](results/glm53-mosaic-artifact-census-20261005.json) · [serving checks](results/glm53-mosaic-serving-checks-20261005.json)

### Experimental fresh-prefill improvement

An optional prompt-only 256-row treatment improved fresh 32K/~64K prefill by **15.93–16.37%** in a one-pass matched screen at 262,144 slots. All six decode changes stayed within 1%, and all 20 primary token streams matched. Rates include the first sample, not isolated GPU prefill. Two strict serving checks failed identically in both arms, so **full qualification remains indeterminate and the default recipe below is unchanged**.

![GLM Mosaic: fresh-prefill TTFT and throughput before and after prompt-only 256-row batching](assets/glm53-mosaic-prefill-prompt256-result-card.png)

[Experiment, integration and every decode cell](experiments/prompt256/README.md) · [measured receipt](results/glm53-mosaic-prefill-prompt256-20261012.json) · [optional patch](patches/05-experimental-prompt256.patch)

### Experimental: up to three MTP drafts a round

The server drafts one token a round. TensorFold's own GLM decoder drafts up to three, adapting the depth to how often drafts are accepted. A verify pass reads about 5.5 GB that every row shares and about 2.0 GB per extra row, so more drafts can pay off when they land.

On four greedy prompts at 262,144 slots, three drafts averaged **33.79 tok/s against 31.69** at one draft (**+6.6%**): structured output +18.6%, math +8.8%, code +2.4%, prose −5.9%. Output matched the one-draft arm on all five prompts run. This is one pass per arm, on prompts other than the ones behind the 30.73 tok/s above. **The thinking cap, long prompts and agent sessions have not been run with it, so the default recipe below is unchanged.**

[`06-experimental-mtp-depth.patch`](patches/06-experimental-mtp-depth.patch) adds `mtp_drafts` and `mtp_depth` to `serving/serving_defaults.json`. The default of one draft serves exactly as before. More drafts also need the unpublished loader to allocate 4-row decode buffers; the server refuses to start otherwise. Three drafts leave about 1.2 GiB less host memory free. CPU tests cover exactness against serial decoding, the thinking guard and the output cap. [Experiment notes, loader change and what is left to measure](experiments/mtp-depth/README.md) · [measured receipt](results/glm53-mosaic-mtp-depth-20261103.json)

### Recipe

- Checkpoint: `0xSero/GLM-5.3-Flash-EXL3-Spark`, revision `2642851741fc833764e77d03039117be559dc83e` (96.1 GB, 12 shards)
- TensorFold: `https://github.com/ashhart/TensorFold`, tag `v0.6.5`, commit `609ca419abecebdc5a059498a613680bd3aa847f`
- Container image: `sha256:1f626b72bd7b20a470dae03ae18039049d50a0d496de20bf818b3b612c8699ee`, built by [`exllamav3/scripts/build-exl152-image.sh`](exllamav3/scripts/build-exl152-image.sh)
- Environment: `EXL3_INT8_GEMV=2`

Four patches, applied in order from a clone of this repository:

```bash
git clone https://github.com/ashhart/TensorFold
cd TensorFold
git checkout 609ca419abecebdc5a059498a613680bd3aa847f
git apply ../patches/01-exl3-single-gpu-port.patch
git apply ../patches/02-serving.patch
git apply ../patches/03-mosaic-mixed-width-experts.patch
git apply ../patches/04-stream-keepalive-content-delta.patch
```

| Patch | SHA-256 | What it adds |
|---|---|---|
| [`01-exl3-single-gpu-port.patch`](patches/01-exl3-single-gpu-port.patch) | `eba18758e5152c378bc698f7fc0a52ff2c6154fc9e53b57df4c9096743f39ea4` | Loads the packed EXL3 checkpoint on one GPU |
| [`02-serving.patch`](patches/02-serving.patch) | `9137cfdda8d57fa7702179608404c732d3f318dc4266c4fe1ce01d01ab69040d` | The server, the thinking guard, prompt-state reuse, stream keep-alive, and their tests |
| [`03-mosaic-mixed-width-experts.patch`](patches/03-mosaic-mixed-width-experts.patch) | `6dc8437c9c9c81d13969587bd5a3cdd88a1e62d6b166bb95c283fa089bfe5d80` | Admits 2-bit and 3-bit routed experts in one checkpoint, and a CPU test for the gate |
| [`04-stream-keepalive-content-delta.patch`](patches/04-stream-keepalive-content-delta.patch) | `629afcadb9bb833975f5995f28e3cf15ac6856ce0bcd038336da7db87daf890b` | Chat keep-alives send `{"content": ""}` instead of `{}`, so clients that ignore empty deltas do not time out during a long fill |

`serving/server.py` runs inside the container. As published in patch 02 it imports a runner and a loader from the host it was written on, and `serving/supervisor.py` hands the GPU over from that host's other services. [`07-portable-launcher.patch`](patches/07-portable-launcher.patch) (SHA-256 `acb9011ec342d359a51d65741e6350d4c1face7986a69d7d5ae7ebf683dada42`) adds the runner functions the server calls and the mosaic loader, both copied unchanged from the host, and points `server.py` at them. With it, `server.py` matches the host copy that served the mosaic, including its 5 GiB reserve and 98.5 GiB peak estimate. The supervisor is not used; `run.sh` starts the container with the supervisor's own `docker run` flags.

### Serving profile

- 262,144 slots, vision on, 5 GiB host reserve. Prompts up to 257,920 tokens, replies up to 16,384.
- Defaults: temperature 0.3, top-p 0.95, min-p 0.05, reasoning effort high, and a new seed for every request that does not send one.
- Thinking is capped at 3,000 tokens. At the cap the server writes a short closing sentence and the close tag, and the answer is then sampled normally. A run of repeated filler ("Hmm, hmm.") ends thinking the same way.
- The next turn of a conversation resumes from the stored prompt state. `"prefix_cache": false` on a request fills the prompt again.
- A streamed request gets an empty chunk every 15 seconds while it waits or fills its prompt. With patch 04 a chat chunk carries an empty `content` delta. When the client disconnects, the fill stops.
- `GET /metrics` returns Prometheus counters and histograms. `GET /health` returns the running totals as JSON.
- Extra request fields: `thinking_budget`, `thinking_loop`, `prefix_cache`, `seed`, `response_format: {"type": "json_object"}`.

### Limits

- **Set the client's context window to the server's.** A client that assumes a larger window than the server's keeps adding turns until the reply budget left after the prompt is too small, and the answer is cut short.
- **A new prompt fills at about 290 tok/s.** A fresh 75K-token prompt waited 261 s; a 256K one would take about 15 minutes. Turns that resume stored state start in seconds.
- **One request at a time, one conversation stored.** A second conversation replaces the first one's prompt state, so parallel agents fill their whole prompt on every turn.
- **Exact recall is still a weak spot.** In a long agent session the mosaic stated two Kerr-metric formulas wrongly and re-ran the same failing check until the client's repeat guard stopped it. The thinking cap bounds deliberation; it does not make the answer right.
- **`max_tokens` below 1,053 is refused** while the thinking guard is on. Send `"thinking_loop": {"enabled": false}` with small caps.
- **A turn that switches thinking off** fills its whole prompt again.
- **Prompts beyond 75K tokens have not been checked on the mosaic.** The 75K retrieval and image checks ran once each, on a 131,072-slot copy.

### Checks

`serving/cpu_json.py`, `serving/cpu_prepare.py` and the landing suites under `tests/` run the request handling, prompt fill and state reuse on CPU with the checkpoint's tokenizer: 31, 12 and 146 tests pass on the patched tree. `tests/cpu/test_glm_mosaic_widths_cpu.py` (patch 03) checks the expert width gate; with the port's contracts, 38 tests pass on the fully patched tree. `serving/cache_equivalence.py` and `serving/depth_check.py` are the live checks.

## Earlier lanes

- 2.05 bpw base (`turboderp/GLM-5.3-Flash-exl3`, revision `51058cd551c7e570d87bd32a4adee720edce2349`): the previous recipe on the same patches, superseded by the mosaic. Its receipts stay in `results/`: [decode against ExLlamaV3](results/glm53-tabby-vs-tensorfold-fixed-work-20261001.json), [prompt sizes](results/glm53-tensorfold-depth-check-20261004.json), [prompt-state reuse](results/glm53-tensorfold-cache-equivalence-20261004.json) and [long replies](results/glm53-tensorfold-cache-equivalence-long-replies-20261004.json).
- [`exllamav3/`](exllamav3/README.md): TabbyAPI with exllamav3 1.5.2 on the 2.05 bpw checkpoint. It has a packaged launcher and fills prompts faster.
- [`gguf/`](gguf/README.md): llama.cpp with a DFlash2 drafter.
- `scripts/`, `systemd/`, `manifests/` and the three older files in `results/`: the first EXL3-K2 recipe.

## License

Repository scripts and documentation are MIT licensed. The patches change TensorFold source, which is Apache-2.0. Model weights retain their upstream terms. The archived DFlash2 drafter weights are CC BY-NC-ND 4.0 and require explicit acceptance before download. See [`NOTICE.md`](NOTICE.md).
