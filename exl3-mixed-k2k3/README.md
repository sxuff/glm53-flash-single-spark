# GLM-5.3-Flash — Native EXL3 Mixed-K2/K3 on One NVIDIA GB10 (ExLlamaV3 `1.7.0` GB10 v3.1)

**48.49 tok/s** greedy / **43.11 tok/s** official sampled (`T=1.0, p=0.95`) 4-workload decode (**38.00 / 34.98 tok/s** with `EXL3_STRIDE_DRAFT=0`), **80.27–85.38 tok/s** agentic code edits, **81.37 tok/s** Vision + Agentic Edit, **870.8–898.3 tok/s** cold 32K prefill, **lossless FP16 MLA KV cache**, **lossless FP16 vision**, **3-bit MTP**, and **384K context (`0 B` swap)** on one NVIDIA GB10 (DGX Spark / ASUS Ascent GX10, 128 GB unified LPDDR5X).

100% open-source weights ([`tekosML/GLM-5.3-Flash-EXL3-91GB`](https://huggingface.co/tekosML/GLM-5.3-Flash-EXL3-91GB)), 100% open-source bit-exact C++/CUDA/Python patch ([`patches/exllamav3_gb10_glm53.patch`](patches/exllamav3_gb10_glm53.patch)), hardened OpenAI-compatible HTTP/SSE server with verbatim tool-call prefix caching ([`scripts/serve_exl3.py`](scripts/serve_exl3.py)), and formal invariant & GPU kernel bit-exactness verification ([`INVARIANTS.md`](INVARIANTS.md), [`tests/verify_invariants.py`](tests/verify_invariants.py)).

## Run it

On an idle GB10 with CUDA 13.0 and PyTorch installed:

```bash
git clone https://github.com/sxuff/glm53-flash-single-spark.git
cd glm53-flash-single-spark/exl3-mixed-k2k3
bash run.sh --check   # dry-run preflight (verifies patch SHA-256, SM121, RAM)
bash run.sh           # builds patched ExLlamaV3 1.7.0, downloads 91 GiB weights if needed, serves 384K on :8000
```

Or if you already have a Python venv with CUDA 13.0 PyTorch + patched ExLlamaV3 built:

```bash
PYTHON_BIN=/path/to/.venv/bin/python \
GLM53_EXL3_MODEL_DIR="$HOME/models/GLM-5.3-Flash-EXL3-91GB" \
HOST=0.0.0.0 PORT=8000 MAX_NUM_TOKENS=393216 MAX_CHUNK_SIZE=6144 \
  ./scripts/run_exl3_spark.sh
```

To install as a swap-free user systemd service (`MemoryHigh=108G`, `MemoryMax=112G`, `MemorySwapMax=0`, Cortex-X925 P-cores `5-9`):

```bash
mkdir -p ~/.config/systemd/user
cp systemd/glm53-exl3-spark.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now glm53-exl3-spark.service
curl -s http://127.0.0.1:8000/health
```

## Pins

| Component | Exact Pin |
|---|---|
| Checkpoint | [`tekosML/GLM-5.3-Flash-EXL3-91GB`](https://huggingface.co/tekosML/GLM-5.3-Flash-EXL3-91GB) @ `fccd22498300804272b6eb7df8e3d4b0b4d4ee67` (`91.02 GiB`, 14 shards, `2.32 bpw`, `mul1` codebook, `38.69 dB` SQNR / `99.81%` cosine sim, lossless FP16 vision + 3-bit MTP) |
| ExLlamaV3 upstream | `https://github.com/turboderp-org/exllamav3` (`v1.7.0`) @ `1a572759cac402190a9a2b4e0d2cd0bed08c0896` |
| GB10 patch | [`patches/exllamav3_gb10_glm53.patch`](patches/exllamav3_gb10_glm53.patch) (`sha256: 6ae1f0ab67b690b198e4399bcfa2640a3206138a0b8d5ad74794c4f9a1e872d4`, 13 files, `+1186/-88`) |
| Tested stack | Python `3.12.3`, PyTorch `2.14.1+cu130`, CUDA `13.0`, `sm_121a` (`TORCH_CUDA_ARCH_LIST=12.1`), `aarch64` |

## What `exllamav3_gb10_glm53.patch` changes

All CUDA kernels are verified bit-exact (`0.000000` max diff) against reference kernels in [`tests/verify_invariants.py`](tests/verify_invariants.py):

1. **GDN (`gdn.cu`, `gdn.cuh`, `gated_delta_net.cpp`):** Fixes `scan_body_128` SMEM write race (`if (bt == 0)`), adds `v_split=1` forward (`1.880 -> 1.149 ms`, `1.64×`) and `batched_scan_replay` (`1.329 -> 0.756 ms`, `1.76×`), fuses `gdn_ba_gemv_3x` (`0.824 -> 0.487 ms`, `1.69×`), and fuses `gdn_lowrank_gemv_f_2x` + `rows > 8` tiling (`0.905 -> 0.766 ms`).
2. **HyperConnections (`hc_fuse.cuh`, `hc_mix.cu`, `hyperconnections.py`):** Multi-row `hc_apply_partials_mr_kernel` (`R >= 8`, `2.474 -> 2.206 ms`) plus 4-row FP32 prefill kernel `hc_prefill_partials` (`EXL3_HC_PREFILL_MR=1`, `4.477 -> 2.830 ms` at `4096`, `8.665 -> 5.636 ms` at `8192`).
3. **MLA CUDA Graph Support (`mla_attention.cpp`, `mla_attention.h`, `mla_attention_bc.h`, `bc_mla.py`):** Enables FP16 `idx_wq_b_w` under CUDA graphs with explicit `TORCH_CHECK` bounds.
4. **Unified-Memory Recurrent Checkpoint Pool (`cache/recurrent.py`):** `EXL3_RECURRENT_DEVICE_POOL=1` (auto-enabled on `is_integrated=1`) eliminates `5.96 s` synchronous pageable DtoH prefill stalls on GB10 unified RAM.
5. **Target-Exact Adaptive Speculative Decoding (`generator/generator.py`):**
   - 3-bit MTP (`k=3`) + L2-resident `SparseHead(2048)` (`16.8 MiB < 24 MiB` GB10 L2, `23.8 us` = `85.8×` faster than full 6-bit `lm_head`) + confidence-gated dynamic depth (`draft_confidence=0.40`).
   - Unified adaptive `BC_SAM` suffix drafting up to `15` tokens (`adaptive_hybrid_tokens=15`), zero-waste 1-token MTP probe continuation (keeps full `k=3` on probe miss), `O(1)` precomputed digit lookup, and multimodal vocab-range truncation (unlocking `81.4 tok/s` Vision + Edit safely).
   - Toggleable periodic constant-stride integer drafting (`EXL3_STRIDE_DRAFT=1` default; set `=0` for pure MTP + adaptive `BC_SAM`), always verified against the exact target distribution.

## Measured Benchmarks (1× NVIDIA GB10, `384K` Context Budget, `0 B` Swap)

Raw JSON receipts: [`results/exl3-mixed-k2k3-spark.json`](results/exl3-mixed-k2k3-spark.json) (schema v4).
Prompts for the 4-workload decode suite: [`../gr8/bench/decode-prompts.json`](../gr8/bench/decode-prompts.json) (`code`, `math`, `prose`, `structured`, 400 tokens each).
GB10 DRAM roofline efficiency: **`76.26 ms/step`** vs `73.7 ms` physical bandwidth roofline (**`96.6%` of hardware roofline**).

### Decode Throughput (`k=3, sdh=2048, hyb=4, adaptive=15, dyn=0.40, chunk=6144`)

Both `EXL3_STRIDE_DRAFT=1` (default) and `EXL3_STRIDE_DRAFT=0` (pure MTP + adaptive `BC_SAM`, zero stride template) are reported transparently:

| Workload | v2 Baseline (Greedy / Sampled) | **v3.1 `STRIDE=1` (Greedy / Sampled)** | **v3.1 `STRIDE=0` (Greedy / Sampled)** | Notes |
|---|---:|---:|---:|---|
| **4-Workload Mean** | `37.58 / 34.34 tok/s` | **`48.49 / 43.11 tok/s`** | **`38.00 / 34.98 tok/s`** | Official sampling: `T=1.0, top_p=0.95` |
| Structured Sequence | `48.24 / 44.75 tok/s` | **`89.67 / 82.39 tok/s`** | `48.11 / 46.44 tok/s` | Exact target-verified speculation |
| Math Derivation | `35.85 / 33.69 tok/s` | `38.29 / 30.91 tok/s` | `38.99 / 34.47 tok/s` | Exact math verified (`5319`) |
| Production Python Code | `34.43 / 32.74 tok/s` | `33.61 / 31.29 tok/s` | `34.21 / 30.23 tok/s` | Executable Python verified |
| Technical Prose | `31.78 / 26.17 tok/s` | **`32.39 / 27.87 tok/s`** | `30.71 / 28.80 tok/s` | `O(1)` cached digit reject + full `k=3` on probe miss |
| Agentic Code Edit — Turn 1 (cold, 408t) | `45.44*` | **`80.27 tok/s`** | — | Byte-identical edit verified (`hyb=32`) |
| Agentic Code Edit — Turn 2 (`768/877` cached) | — | **`85.38 tok/s`** | — | Byte-identical edit verified (`hyb=30`) |
| **Vision + Agentic Code Edit** (image attached, 408t) | `~29` (no adaptive) | **`81.37 tok/s`** | — | Lossless FP16 vision + vocab-safe `BC_SAM` (`hyb=31`) |

*\*v2 measured a different 384t `cache_mgr.py` fixture; v3.1 uses the paired 408t module-rename fixture in `scripts/benchmark_spark_ab.py`.*

### True Cold Prefill (`cached=0`, Unique Prefixes) & Memory Headroom

Measured with `EXL3_HC_PREFILL_MR=1` and `EXL3_RECURRENT_DEVICE_POOL=1` (`base_alloc = 92.302 GiB`):

| `max_chunk_size` | 8K Cold Prefill | 32K Cold Prefill | Peak Scratch over Base | Recommendation |
|---:|---:|---:|---:|---|
| `4096` | `787.7 tok/s` | `851.8 tok/s` | `1.866 GiB` | Maximum memory headroom |
| **`6144` (384K Default)** | **`800.2 tok/s`** | **`870.8 tok/s`** | **`2.530 GiB`** | **384K production (`97%` of `8192` speed, `~655 MiB` extra headroom)** |
| `8192` | **`833.4 tok/s`** | **`898.3 tok/s`** | `3.169 GiB` | Peak cold prefill throughput |

- **Needle Recall (1K → 32K, `cached=0`):** **5/5 PASS** (`1K / 4K / 8K / 16K / 32K`).
- **16K Turn-2 Cached (`99.91%` prefix hit):** **`669.6 ms` TTFT** (8K Turn-2 restore: `198.3 ms`).
- **Multi-Agent Concurrency (`draft_max_rows=16`):** **`40.18 agg tok/s`** (`bsz=2`), **`54.17 agg tok/s`** (`bsz=4`).
- **Live 384K Service Footprint (`MAX_NUM_TOKENS=393216`, `MAX_CHUNK_SIZE=6144`):** `load_s = 38.23 s`, `cuda_alloc = 98.732 GiB`, `cuda_reserved = 99.238 GiB`, `MemAvailable = 8.95–9.12 GiB`, **`MemorySwapCurrent = 0` (`0 B` host swap)**.

## Reproduce & Verify

```bash
# Formal CPU proofs (memory budget, speculative math, 567-split streaming parser fuzz, prefix-cache monotonicity, image cache bounds)
python3 tests/verify_invariants.py

# Live GPU CUDA kernel bit-exactness verification (stop live server first so GPU memory is free)
/path/to/.venv/bin/python tests/verify_invariants.py --gpu

# Paired decode / edit / cold-prefill A/B benchmark (stop live server first)
/path/to/.venv/bin/python scripts/benchmark_spark_ab.py \
  --model "$HOME/models/GLM-5.3-Flash-EXL3-91GB" \
  --prompts ../gr8/bench/decode-prompts.json \
  --suite all

# Checksums
sha256sum -c SHA256SUMS
```

See [`INVARIANTS.md`](INVARIANTS.md) for all 24 formal invariants (`I-1..I-7`, `C-1..C-8`, `S-1..S-9`), proofs, counterexamples, and proven GB10 dead ends.
