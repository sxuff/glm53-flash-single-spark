# GLM-5.3 Flash on a single Spark with GR8 (`opt4`)

Run GLM-5.3 Flash with native vision, tool calling, and 262K context on one NVIDIA GB10 using KindlingAI's EXLR8 `bit201` checkpoint, INT4 KV cache, native INT4 adaptive DFlash2 drafting, and the `opt4` GR8 engine patch (`e4950b4` / `v1.7.1` + PR #650 vision).

## 44.6 tok/s decode · 1,203 tok/s prefill · 1.70 s multi-turn TTFT

Measured November 30, 2026 on one ASUS Ascent GX10 (NVIDIA GB10, 128 GB unified memory) against the earlier published GR8 turn-tail recipe (`gr8-tail:2`) at `CAP=262144`, `SESS=8`:

| Metric | Previous (`gr8-tail:2`) | `opt4` (`MTP=3`, 8G SSD) | Gain |
|---|---:|---:|---:|
| Single-stream decode (mean of 4 medians) | 39.72 tok/s | **44.62 tok/s** (`45.15` at `MTP=1`) | **+12.3%** (`+13.7%`) |
| Cold ~33K prefill (mean of 2 probes) | 942.4 tok/s (35.4 s) | **1,203.0 tok/s** (27.7 s) | **+27.7%** |
| 1-session 6-turn replay (med TTFT / wall) | 2.23 s / 47.0 s | **1.70 s / 38.4 s** | **−23.8% TTFT / −18.3% wall** |
| 2-session 12-turn replay (wall) | 82.3 s | **52.0 s** | **−36.8% wall** |
| 4-session 24-turn replay (wall) | 111.0 s | **88.7 s** | **−20.1% wall** |
| 8-session 48-turn replay (cached / P90 TTFT / wall) | 72.9% / 50.5 s / 290.1 s | **85.1% / 16.3 s / 188.8 s** | **−67.8% P90 / −34.9% wall** |
| Vision & tool calling | Text only | **1-img / 2-img / 512×256 + tools PASS** | Native GLM-5.3 vision |
| Exact greedy parity vs stock GR8 `v1.7.1` | — | **4/4 bit-exact SHA-256** (`parity` mode) | Verified |

[Full `opt4` results and raw receipts](results/2026-11-30-gx10-opt4/README.md) · [Earlier Nov 18 turn-tail comparison](results/2026-11-18-gx10/README.md) · [Nov 24 memory & settings log](results/2026-11-24-gx10-skill/README.md)

## Run it

Use a Linux aarch64 GB10 with Docker, NVIDIA Container Toolkit, Docker Buildx, Git, Bash, Python 3.9+, and `ss` (iproute2). The launcher checks for 108 GiB of available host memory at startup. KindlingAI's model and drafter download needs at least 87 GB of disk, plus room for the 8G SSD prompt cache, container layers, and the compiler build cache. [Upstream hardware and storage requirements](https://github.com/kindlingai/glm-5.3-flash-exlr8-1x-spark/blob/30d5790d5720ef7a181217b93c6041c7814be90a/README.md#what-you-need)

On an idle Spark, clone the repository and launch the recipe:

```bash
git clone https://github.com/sxuff/glm53-flash-single-spark.git
cd glm53-flash-single-spark/gr8
bash run.sh
```

The launcher builds the patched image if needed, auto-converts the pinned DFlash2 drafter to native INT4 (`tp1-int4`) inside `glm53f-cache` on first launch, serves on port 8000 with the full `opt4` stack (`CAP=262144`, `SESS=8`, `MTP=3`, 8G SSD tier, vision on), and verifies both the running worker flags and a live chat response.

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3-flash","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":128}'
```

### Profiles and overrides

- `bash run.sh` (or `bash run.sh on`) — default `opt4` profile (`MTP=3`, INT4 DFlash2, turn-tail, shared waterfill, vision, 8G SSD; leaves ~6.8 GiB `MemAvailable` with 0 B swap).
- `MTP=1 bash run.sh` — higher memory headroom (~11.5 GiB `MemAvailable`) and slightly faster single-stream decode (**45.15 tok/s**).
- `bash run.sh parity` — exact greedy parity mode (`GR8_GLM53F_PF_SPARSE_MLA_V2=0`, `DFLASH=0`, `MTP=1`), matching upstream GR8 `v1.7.1` SHA-256 token-for-token on 4/4 parity prompts.
- `bash run.sh off` — same `opt4` build with `GLMTAIL=0` (used by `bench/compare.sh`).
- `bash run.sh --stop` — shuts down the running container.

### If the boot runs out of memory

The default `opt4` profile (`CAP=262144`, `SESS=8`, `MTP=3`) uses less memory than the earlier `CAP=327680` recipe (~6.8 GiB free after boot on a 128 GB GB10, 0 B swap). If a desktop or background process leaves less headroom, lower one knob:

```bash
MTP=1 bash run.sh        # ~4.7 GiB more free RAM; 45.15 tok/s single-stream decode
CAP=131072 bash run.sh   # smaller shared KV pool; one request up to 131,058 tokens
SESS=4 bash run.sh       # four session slots instead of eight (~1.2 GB less KDA state)
```

`serve.sh` passes `CAP`, `SESS`, and `MTP` to the container, sets `MAX_MODEL_LEN=$((CAP - 14))` whenever `CAP <= 262144`, and `smoke.py` verifies the values it was given. [Nov 24 memory measurements](results/2026-11-24-gx10-skill/README.md)

## Reproduce the comparison

With the GPU free, run the paired `off` / `on` comparison from this directory:

```bash
bash bench/compare.sh ./my-opt4-comparison
python3 bench/summarize.py ./my-opt4-comparison
```

Choose a new output directory for each comparison. The script downloads and verifies the small public input fixtures, shares the cached model weights, allocates fresh benchmark prompt and runtime volumes for each arm, runs **off, then on**, removes temporary volumes, and keeps the measurements. Set `IMAGE` to compare a specific local tag. [Benchmark inputs and individual commands](bench/README.md)

## What `glm53f-opt4.patch` changes

Applied cleanly onto upstream `kindlingai/gr8` commit `e4950b4` (`v1.7.1` + PR #650 GLM-5.3 vision, 23 files, `+370/-101` lines):

1. **Drafting & decode speed:** 2-bit shortlist draft heads (`GR8_DFL_HEAD2=1`, `GR8_DRAFT_HEAD2=1` in `head2.cuh`, `head_i4.cuh`, `dflash.cuh`, `rank.cuh`, `g6m4.cu`), native INT4 DFlash2 body (`tp1-int4`), router warp tuning (`GR8_GLM53F_ROUTER_NW=4`), decode mHC staging (`GR8_GLM53F_DEC_MHC_STAGE=0`), and a GB10 TP=1 calibrated `SpecLen` cost table (`options.rs`, `GR8_SPEC_K0=1`, `GR8_SPEC_DRAFT=3.6,5.5,3.5`).
2. **Prefill & TP=1 fast paths:** fused 64-head sparse MLA prefill (`flash_attn.cu`), TP=1 peer-copy/sync bypass (`flash_prefill.cuh`), and dead BF16 KDA copy removal (`flash.rs`, `kda.cuh`).
3. **Multi-turn & concurrent scheduling:** turn-tail checkpoints (`GLMTAIL=1`), shared-prefix waterfill scheduling (`GR8_S2_SHARED_WATERFILL=1`, margin `0.02`), decode-priority batching (`GR8_S2_DECODE_ROUNDS=4`, `GR8_S2_DECODE_PF=0`), `MTP=3`, and an 8G persistent SSD prompt tier (`kv-store.yaml`) that removes the 8-session opening-turn cache cliff.
4. **Native GLM-5.3 vision:** enables `GR8_GLM53F_VISION=1` and raises multi-image input caps (`image_input.h`, `g6front-rs`, `g6s2shim.py`, `wire.py`).

### Measured configuration

| Setting | Measured value |
|---|---|
| Hardware | One ASUS Ascent GX10, NVIDIA GB10, 128 GB unified memory |
| Target | GLM-5.3-Flash, KindlingAI EXLR8 `bit201` (`901ad08`) |
| Drafting | IncoAI DFlash2 (`bf582e4`), native INT4 (`tp1-int4`), 2-bit shortlist heads, adaptive, `MTP=3` |
| Engine capacity | `CAP=262144`, `MAX_MODEL_LEN=262130`, `SESS=8` |
| Prefill | One lane, 2,048 rows (`--pf-lanes 1 --prefill 2048`) |
| KV cache | INT4, spare RAM floor 2G, persistent SSD tier 8G |
| Vision | Native GLM-5.3 vision enabled (`GR8_GLM53F_VISION=1`) |

[Patches, upstream sources, image digests and credits](NOTICE.md)
