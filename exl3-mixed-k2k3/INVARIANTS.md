# Formal Invariants, Proofs, and Counterexamples — GLM-5.3-Flash Single-Spark Recipe

This document enumerates every critical implicit invariant across the 5 layers of the single-Spark (`GB10 sm_121a`, 128 GB unified LPDDR5X, `119.63 GiB` usable) GLM-5.3-Flash EXL3 Mixed-K2/K3 serving stack, along with formal proofs, concrete counterexamples discovered during optimization, and the verified fixes enforced by [`tests/verify_invariants.py`](tests/verify_invariants.py).

---

## 1. Hardware Roofline & Unified Memory Invariants

### I-1: Unified RAM & `Swap=0` Linear Budget Inequality
- The following planning model includes an allowance for the OS. Actual CUDA reservations, host available memory and swap require independent measurement on unified memory.
  $$M(\text{ctx}) = W_{\text{model}} + \text{ctx} \cdot b_{\text{KV}} + M_{\text{rec}} + M_{\text{img}} + M_{\text{scratch}} + M_{\text{OS}} \le 108\ \text{GiB} < 112\ \text{GiB} < 119.63\ \text{GiB}$$
- **Verified Parameters** (`tekosML/GLM-5.3-Flash-EXL3-91GB`):
  - $W_{\text{model}} = 91.02\ \text{GiB}$ (14 safetensors shards: 6-bit dense/attn/shared/head + 3-bit 10 key MoE + L45 MTP + 2-bit 32 MoE + BF16 embed + FP16 vision).
  - $b_{\text{KV}} \le 19.22\ \text{KiB/tok}$ (11 MLA layers FP16 latent+RoPE + lightning indexer plane + 1 MTP MLA layer; empirical 384K delta: $98.73 - 91.22 = 7.51\ \text{GiB}$).
  - $M_{\text{rec}} = 1.00\ \text{GiB}$ (`RECURRENT_CACHE_MB=1024`), $M_{\text{img}} \le 0.25\ \text{GiB}$ (`IMAGE_CACHE_MB=256`), $M_{\text{scratch}} \approx 4.00\ \text{GiB}$, $M_{\text{OS}} \approx 4.0\ \text{GiB}$.
- With 8192-token chunks the model allows 4 GiB for graphs, activations and allocator slack, up from 1.5 GiB for smaller chunks.
  - At 393,216 slots (384K), the estimate is **107.48 GiB**. The previous 104.98 GiB estimate used the smaller allowance.
  - The estimate first exceeds 108 GiB at 421,750 slots. This is a boundary of the model. The user cgroup does not account for every GPU allocation, so inspect host swap and the cgroup separately.

### I-2: GB10 DRAM Roofline & MoE Speculative Coupon-Collector Law
- **Measured GB10 Empirical Bandwidth**: `221.1 GB/s` 256 MiB copy BW (`236–240 GB/s` read-only peak on 6-bit EXL3 & Triton MLA).
- **Exact Active Bytes per Decode Step**:
  - Non-routed target (`6.406 GB`) + 6-bit `lm_head` (`0.476 GB`) = `6.882 GB`.
  - Routed MoE (`42` layers, `E=128`, `top_k=8`, 10× 3-bit + 32× 2-bit): `2.378 GB` at $R=1$ (`0.29725 GB` per unique active expert across all 42 layers).
  - At $R=1$ (`k=0`): `9.260 GB / 221.1 GB/s = 41.89 ms` (`23.88 tok/s` physical roofline; measured `48.02 ms` / `20.83 tok/s`).
- **Coupon-Collector Theorem for Speculative Depth $k$ ($R = k + 1$)**:
  - Under independent routing across $R$ verification positions, expected unique experts per layer is:
    $$\mathbb{E}[U(R)] = 128 \cdot \left(1 - \left(1 - \frac{8}{128}\right)^R\right)$$
  - Each extra draft token adds $\Delta U \approx 6.5$ unique experts/layer ($\approx +1.93\ \text{GB}$ DRAM read $\approx +8.7\ \text{ms}$ + MTP draft cost), while expected accepted tokens $\frac{1 - \alpha^{k+1}}{1 - \alpha}$ exhibits geometrically diminishing returns for $\alpha \in [0.70, 0.85]$.
  - The independent-routing estimate motivates the general k=3 baseline. It cannot establish a unique optimum because routing is correlated and continuation acceptance varies with the text. See S-8 for measured exceptions.

### I-3: Speculative Decoding Exact Equivalence vs. Finite-Precision Witness
- **Exact Arithmetic ($\mathbb{R}$)**: **PROVED** — Modified rejection sampling satisfies $P'(x) = \min(P(x), Q(x)) + (1 - \sum_y \min(P(y), Q(y)))\frac{\max(0, P(x)-Q(x))}{\sum_z \max(0, P(z)-Q(z))} \equiv P(x)$ identically for any draft distribution $Q$ (`verify_invariants.py` confirms $\max \|P' - P\|_1 = 1.36 \times 10^{-16}$). Thus `SparseHead` column truncation and `BC_SAM` hybrid drafting **cannot alter the exact target distribution**.
- **Finite-Precision IEEE-754 Counterexample Witness**: On GB10 `T=0` greedy decode, `k=3 sdh=0` and `sdh=16384` matched `k=0` bit-for-bit over 128 tokens, whereas `k=3 sdh=4096` diverged at token 117 (`' Each'` vs `' Lines'`) because `R=1` (`exl3_gemv_fp32`, FP32 accumulation) and `R=4` (`exl3_gemm`, FP16 tensor-core MMA) + recurrent `scan_replay` differ by $\sim 10^{-3}$, flipping a sub-`0.01` logit tie when a draft miss shifts the verify batch alignment. This is expected IEEE-754 non-associativity, not quality degradation.

---

## 2. CUDA Kernel & Graph Invariants (`patches/exllamav3_gb10_glm53.patch`)

### C-1: `gdn.cu` `scan_body_128` Shared-Memory Write-Race & Thread-Utilization Invariant
- **Implicit Invariant Violated in Upstream**:
  1. `scan_body_128` launches `threads(128, SUBK=4)`. All four `bt` slices (`0..3`) redundantly loaded `gl_q`, `gl_k`, computed L2 norm + `rsqrtf` + `__expf`, and performed a 4-way concurrent write race onto `sh_red`, `sh_k`, `sh_q`, `sh_g`.
  2. Both `cuda_recurrent_gated_delta_rule_gr` (`bsz=1`) and `batched_scan_replay` (34 KDA layers) hardcoded `v_split = 4` (`V_CHUNK_DIM = 32`), leaving **75% of CTA threads (`t >= 32`) idle**, issuing half-cache-line 64B FP16 state reads, and multiplying redundant `q/k/g` norm work by 4× (`8,704` CTAs on replay).
- **Fix & Formal Proof**:
  - Guard the `q/k/g` norm + SMEM store phases with `if (bt == 0)` while keeping both `__syncthreads()` barriers **outside** the branch (zero deadlock; unique single-thread ownership of every SMEM address).
  - Add `V_SPLIT = 2` alongside `1` and `4`, default to `v_split = 1` when `k_head_dim == 128 && num_v_heads >= 48` (forward) and when `n * num_v_heads >= 128` (replay).
- **Verified GB10 Impact & Bit-Exact Parity**:
  - Forward `seq4` (34 layers): **`1.880 ms → 1.149 ms`** (`1.64×` faster, `-0.731 ms/step`, `max_diff = 0.0`, `bit_exact = True`).
  - Forward `seq1` (34 layers): **`0.897 ms → 0.629 ms`** (`1.43×` faster, `-0.268 ms/step`, `bit_exact = True`).
  - `batched_scan_replay` (34 layers, `prefix=2`): **`1.329 ms → 0.756 ms`** (`1.76×` faster, `-0.574 ms/rejection`, `bit_exact = True`).

### C-2: `gdn_ba_gemv_3x_gr` Fusion & CUDA Graph `GP_*` Positional Arity Invariant
- **Implicit Invariant**: `ExLlamaV3`'s `Graph::launch` patches recorded `GP_*` kernel parameters strictly **1-to-1 by positional count** (`BC_GatedDeltaNetSplit::run_bszN`).
- **Optimization & Proof**:
  - Fused KDA's three sequential GEMVs off the same input `x` (`b_proj [64, 4096]`, `f_a_proj [128, 4096]`, `g_a_proj [128, 4096]`) into one unified `gdn_ba_gemv_3x_gr` launch of `320` blocks, eliminating `68` tail-wave drains per step.
  - Both the vectorized (`rows <= 16`) kernel and the general (`rows > 16`) fallback launch **exactly one kernel** recording **exactly one `GP_gdn_ba_x`** at param 0, matching the single `PPTR(GP_gdn_ba_x, ...)` in `gated_delta_net.cpp`.
- **Verified GB10 Impact & Bit-Exact Parity**:
  - `R = 4` (34 layers): **`0.824 ms → 0.487 ms`** (`1.69×` faster, `-0.336 ms/step`, `max_diff = 0.0`, `bit_exact = True` across `R = 1..17`).

### C-3: `gdn_lowrank_gemv_f_2x_gr` Alignment, Fusion & Arbitrary `rows > 8` Invariant
- **Counterexample Found**: Previously `gdn_lowrank_gemv_f_vec4_kernel` only supported `1 <= rows <= 8`, silently falling back to the slow scalar kernel whenever `bsz * (k+1) > 8` (e.g., `bsz=4, k=3 -> R=12` or `hybrid_draft_tokens >= 8`).
- **Proof of Alignment**: Under `x.is_contiguous() && w_t.is_contiguous() && k % 4 == 0`, 16B base alignment on `x` (4B floats) and 8B base alignment on `w_t` (2B halfs) guarantees every row pointer `x + r * k` is 16B-aligned (`4 * k % 16 == 0`) and every `w_t + row * k` is 8B-aligned (`2 * k % 8 == 0`).
- **Fix & Verified GB10 Impact**:
  - Tiled `rows > 8` in chunks of 8 (eliminating scalar fallback) and fused KDA `f_b_proj` + `g_b_proj` into one `gdn_lowrank_gemv_f_2x_gr` launch (0 graph params; static inputs).
  - `R = 4` (34 layers): **`0.905 ms → 0.766 ms`** (`-0.139 ms/step`, `bit_exact = True`); `R = 12`: **`1.666 ms → 1.393 ms`** (`-0.273 ms/step`, `bit_exact = True`).

### C-4: `hc_apply_partials_mr_kernel` L2-Residency vs. SM-Saturation Boundary
- **Counterexample / Empirical Discovery**: On GB10 (`48` SMs, `24 MiB` L2), `fn` is only `786 KiB`, so at `R <= 4` the single-row grid `(16, R)` already hits L2 on rows `1..R-1` while keeping all 48 SMs active (`64` CTAs); collapsing `R = 4` into `grid(16, 1)` left 67% of SMs idle (`23.5 us → 24.5 us`). At `R >= 8` (batch/hybrid decode), multi-row `ROWS = 4` launches `>= 32` CTAs while cutting `fn` L2/DRAM traffic 4× (**`27.5 us → 24.5 us`**, `-0.27 ms/step` over 90 sites, **`bit_exact = True`**, `max_diff = 0.0` across all 6 output tensors).
- **Invariant Gate**: Dispatch `hc_apply_partials_mr_kernel` strictly when `chunk_cols == 4 * NUM_THREADS_A` (`n_it == 1`, guaranteeing identical reduction order) AND `R >= 8`.

### C-5: `BC_MLAttention::set_indexer` Unquantized `idx_wq_b_w` Preconditions
- **Counterexample Found**: Unquantized FP16 `idx_wq_b_w` passed directly to `hgemm_gr` lacked explicit dtype/contiguity/shape/device checks.
- **Fix**: Added strict `TORCH_CHECK` asserting `kHalf`, `is_contiguous()`, `dim() == 2`, exact `(q_lora_rank, n_heads * head_dim)` shape, and matching device with `wk_w`.

### C-6: Unified-Memory `RecurrentCache` Device Pool (`exllamav3/cache/recurrent.py`)
- **Implicit Invariant Violated on Integrated Unified-Memory GPUs (GB10 `is_integrated=1`)**:
  - Upstream `HostPool.take()` allocates pageable CPU RAM (`torch.empty(shape, dtype)`) and `host_copy()` executes synchronous `dst.copy_(src)` to offload `71.3 MiB` of KDA recurrent state off discrete PCIe VRAM.
  - On GB10 unified LPDDR5X, CPU and GPU share one physical memory pool — copying to pageable CPU RAM saves **zero bytes** while incurring synchronous `~0.3–3 GB/s` DtoH bounce-buffer copies (`Memcpy DtoH (Device -> Pageable)` consumed `5.96s` / `75%` of CPU wait time in a 4K `torch.profiler` trace!).
- **Fix & Stream-Ordering Proof**:
  - Key `HostPool.free` by `(shape, dtype, device)` (preserving CPU buffers for `disk_cache.py` / multi-rank TP) and auto-enable on-device pooling (`dst.copy_(src, non_blocking=True)`) on single-GPU integrated devices (`props.is_integrated == 1`, override via `EXL3_RECURRENT_DEVICE_POOL`).
  - **Stream-Ordering Invariant**: On single-GPU unified memory, all producer scan kernels, `host_copy` (DtoD), `unstash` (DtoD), and buffer reuse execute on the same default CUDA stream in strict FIFO order — zero CPU race, bit-identical output tokens, identical unified RAM ceiling (`recurrent_cache_size`).
- **Verified GB10 Impact**:
  - True cold 8K prefill (`chunk=2048`): **`628.0 → 729.1 tok/s`** (`+16.1%`, `-1.81s` saved).
  - True cold 8K prefill with `max_chunk_size=4096` (halves MoE expert weight reloads across chunks): **`774.6 tok/s`** (`+23.3%` over baseline); true cold 32K prefill: **`807.8 tok/s`**.
  - Turn-2 cached restore TTFT (`8192/8202` cached): **`316.3 ms → 198.3 ms`** (`1.60×` faster); 16K Turn-2 cached (`99.91%` hit): **`669.6 ms`** TTFT, 100% token-for-token identical output.

### C-7: `SparseHead` L2-Residency & `_pick_path()` Warm-L2 Non-Determinism
- **Counterexamples Found**:
  1. `sparse_draft_head = 1024` (`8.4 MiB`) misses `7.45%` of real target tokens across 2K diverse code/math/prose/structured tokens, hurting MTP acceptance (`33.36 tok/s`).
  2. `sparse_draft_head = 4096` (`33.5 MiB` > `24 MiB` GB10 L2) caused upstream `SparseHead._pick_path()` (which times 10 back-to-back iterations without flushing L2) to non-deterministically flip between `fused=True` and `fused=False`.
  3. `sparse_draft_head = 16384` (`134 MiB`) bloats to `5.6×` GB10's L2 over long sessions (`1.21 ms/step` DRAM thrash).
- The 2048-column head fits within 24 MiB. Residency is workload dependent. The older aggregate records 87 misses in 5001 lookups, so zero misses on a short run are not a general invariant.

---

## 3. Serving Engine (`scripts/serve_exl3.py`) Invariants

### S-1: Multi-Turn Tool-Call Prefix-Cache Monotonicity (Counterexample Fixed)
- **Counterexample**: Re-serializing parsed `tool_calls` via `json.dumps` and `.strip()`-ing assistant visible text mutated whitespace/JSON formatting vs. raw model XML, **busting 100% of the KV + recurrent prefix cache after every tool call** in multi-step agent loops.
- **Fix**: Added bounded LRU `_TOOL_CALL_RAW_CACHE` (`4096` entries) mapping `call_id -> (name, canonical_args_json, raw_xml)` and removed `.strip()` mutation. On Turn `N+1`, echoing `tool_calls` with unmodified arguments replays **character-for-character and token-for-token identical XML**, preserving `95–99%` prefix cache hits.

### S-2: Official `chat_template.jinja` Parity (Embedded `<think>` & Tool-Response Ordering)
- **Counterexample**: Clients embedding `<think>...</think>` inside `assistant.content` without a separate `reasoning_content` key triggered double `<think></think><think>...</think>` tags.
- **Fix**: Aligned `format_glm53_chat()` to official `chat_template.jinja` — splits embedded `<think>...</think>` cleanly and aligns consecutive `role="tool"` `<tool_response>` order to unique preceding `tool_calls` IDs.

### S-3: Bounded Multimodal Image Embedding Cache (`--image-cache-mb`)
- **Counterexample**: Capping `_IMG_EMB_CACHE` only by item count (`128`) allowed up to `1–4 GiB` of unbudgeted GPU unified RAM from high-res images, threatening `MemoryHigh=108G` / `Swap=0`.
- **Fix**: Enforced exact tensor byte accounting (`--image-cache-mb`, default `256` MiB) with LRU eviction and live `/health` telemetry (`items`, `bytes`, `max_bytes`, `hits`, `misses`, `evictions`).

### S-4 & S-5: `ThinkSplitter` & `ToolStreamFilter` Chunk-Boundary Invariance & Non-Swallowing
- **Counterexamples**: (a) Prose like `<tool_call> is an XML tag </tool_call>` or undeclared tool names were silently swallowed; (b) an unclosed literal `<tool_call>` swallowed a subsequent real `<tool_call>`; (c) truncated EOF prose fabricated bogus tool calls.
- **Fix & Fuzz Proof**: Strict identifier + declared-tool validation, non-swallowing passthrough of invalid blocks, inner-`<tool_call>` prefix flushing, and strict EOF recovery guard. Verified across **567 arbitrary chunk partitions** (including worst-case 1-char splits) in `tests/verify_invariants.py`.

### S-6 & S-7: Speculative History Ceiling & Context/Body Overflow Guards
- **Counterexample**: Setting `hybrid_draft_tokens > max_history` crashes recurrent state rewind (`ValueError` in `Generator.__init__`); setting `draft_max_rows < hybrid_draft_tokens + 1` silently throttles single-sequence hybrid verification.
- **Fix**: Enforced `max_history = max(args.max_history, max(draft_tokens, hybrid_draft_tokens) + 2)`, `eff_draft_max_rows >= max(draft_tokens, hybrid_draft_tokens) + 1`, HTTP `413` guard for `Content-Length > 800 MiB`, and HTTP `400` / clamping guard for `prompt_tokens >= max_num_tokens`.

---

## 4. `vllm_exl3` Zero-Weight-Edit Alignment Invariant (`v0.3.2` Wheel)

### V-1: 128-Aligned NoPE Padding Invariant (`kv_a_proj_with_mqa`)
- **Constraint**: EXL3 trellis GEMM requires output dimension $N \equiv 0 \pmod{128}$. GLM-5.3-Flash MLA `kv_a_proj_with_mqa` has $N = 512 + 64 = 576 \not\equiv 0 \pmod{128}$.
- **Zero-Weight-Edit Proof**: Zero-padding 64 rows at load time (`576 -> 640`, `640 % 128 == 0`) leaves the latent `[:512]` and RoPE `[512:576]` slices mathematically identical without mutating or re-quantizing any safetensors shard.

---

## 5. Verification Command
```bash
# Always-runnable CPU formal invariant + fuzz verification suite:
python3 tests/verify_invariants.py

# Full GPU CUDA bit-exactness verification (stop live server first on single Spark):
/path/to/exl3/venv/bin/python tests/verify_invariants.py --gpu
```

## 6. Adaptive verification and cold prefill on GB10

### S-8. Adaptive proposal bounds and target equivalence

The opt-in generator argument `adaptive_hybrid_tokens` sets a ceiling of 5–15. The Spark launcher uses 15 with sequential MTP at k=3 and keeps the existing four-token hybrid fallback. One active text job with one sequence, finished prefill and a valid target carry can use this path. Multimodal jobs, batches and jobs without a carry retain the regular algorithm. Each proposal comes only from the current job.

| Evidence | Proposal limit | Required MTP agreement |
|---|---:|---|
| Ordinary suffix of 4–7 tokens | 4 | All drafted positions |
| 8–11 tokens | 7 | All drafted positions |
| 12–31 tokens | 11 | First position |
| 32 or more tokens | 15 | First position |
| Four repeats of an integer-valued token template | 15 | First position |

The pattern check looks back at most 64 token IDs. It tests periods 1–16 and requires each column to be constant or to follow an integer progression with three identical nonzero differences. At least one column must change. Only known vocabulary IDs can be proposed. Missing successors shorten or cancel a proposal. This rule uses neither a prompt category nor a fixed list of numbers. A pattern can end immediately after detection. Every predicted position still requires verification.

**Proof.** Given the history and a deterministic proposed next token d, draw X with the original target sampler. Emit X in all cases. Continue through the precomputed causal logits only if X equals d and no stopping or checkpoint condition intervenes. Conditional on reaching the next position, the verified history is exactly the history used for its logits. Induction gives the target law for each emitted position in exact arithmetic. This engine uses direct target sampling and equality checks. I-3's general rejection formula gives the same result for a point-mass proposal. The CPU suite also enumerates all 128 length-seven histories under a history-dependent binary target for three verification policies. Rational probabilities match exactly. The usual finite-precision qualification in I-3 applies to changed verification widths and chunk boundaries. A fixed seed does not guarantee identical text across schedules.

**State alignment.** A strong match still runs the first MTP forward to populate its current KV slot. A mismatch retains that ordinary one-token draft. On acceptance the existing MTP prefill overwrites the accepted successor slots from verified target states. The generator clears the confidence record for replaced proposals, so the calibrator never labels positions beyond the actual MTP predictions. The online sparse-head cost estimate counts actual MTP calls. The existing row limit applies before extension. The generator reserves page headroom for the widest possible draft, and the launcher sets history to at least that width plus two. At ceiling 15 this means 17 history positions and at most 16 verification rows.

**Counterexamples.** Comparing against the entire pinned buffer instead of its first active row silently disabled extensions because the allocation has four rows. A one-position probe then produced only 34.05 tok/s on structured output. An indiscriminate 15-token extension on matches of eight or more reached 33.75 tok/s on math, against 36.24 with an 11-token extension in the exploratory sweep. The result supports varying the horizon with evidence. The 0.40 confidence setting already applies to a running product of estimated conditional acceptance probabilities, so it is depth sensitive even without this extension.

### C-8. Four-row FP32 HC prefill

The Python mixer deliberately switches to FP32 fn above 32 rows in the unfused path. All 90 stored 24 × 16384 matrices on this pack survived an FP16 round trip, but a 4096-row cold mix improved only from 4.441 to 4.315 ms when changing storage precision. The deployed kernel keeps FP32 throughout the projection. No tensor conversion or re-quantization is needed.

With `EXL3_HC_PREFILL_MR=1`, the four-stream comb path uses the new kernel only for FP32 fn, half collapse, D=4096, one reduction chunk, no carry, R at least 1024 and divisible by four. Other shapes use the reference. Each CTA owns four complete rows. Each thread visits the same sequence of 64 float4 positions in each row, and shares each loaded weight vector among the four rows. The FP32 dot products, norm FMAs, warp shuffle tree and ordered two-warp sum follow the reference. Each partial has one writer. Finalize, Sinkhorn, apply and RMSNorm are unchanged.

`tests/verify_invariants.py --gpu` compares the raw bytes of partials, post, comb and collapsed outputs for R in {255, 1024, 1025, 4096, 7936, 8192} with arbitrary FP32 weights. A standalone 4092-row projection measured 1.929, 1.807, 1.612 and 1.509 ms for groups of one through four rows, with zero maximum difference. All new microbenchmarks time CUDA events after a separate read-only sum over 64 MiB. A backup extension on the benchmark import path initially masked dispatch. Those HC timings were discarded and the loaded extension path was verified before remeasurement.

### C-9. MoE tile geometry

A cold synthetic 4096 × 2048 × 4096, 128-expert, top-8 test compared narrow and wide tiles with identical seeded inputs. At R=4, K2 with 28 unique experts measured 0.76874 versus 0.76883 ms and K3 with 30 measured 1.23190 versus 1.21226 ms per layer. At R=1, K2 measured 0.24752 versus 0.26502 ms and K3 measured 0.37693 versus 0.36678 ms. All four output digests changed. Keep the existing dispatch. The K3 difference alone does not meet the exactness bar.

### Method and reproduction

Stop serving before running either GPU command. The direct generator harness keeps the vision tower resident and allocates 36,864 context slots for the benchmark. Each arm starts from the same saved sparse profile with persistence disabled. It runs the supplied preformatted prompts in order with a fixed budget of 400 tokens each and a separate 384-token Python module edit. The historical edit prompt was unavailable, so only same-fixture comparisons are valid for that case. Decode rate is output count divided by the generator's generation time. The inclusive wall time includes ingestion. Cold rate is exact prompt length divided by wall time from enqueue through the first token-bearing event, including first verification. Each cold prompt uses a distinct archive identifier before the first page boundary and must report zero cached tokens. Turn two appends to the exact token prefix and is reported separately.

```bash
taskset -c 5-9 python3 scripts/benchmark_spark_ab.py --model "$MODEL_DIR" --prompts "$PROMPTS" --suite decode
taskset -c 5-9 python3 scripts/benchmark_spark_ab.py --model "$MODEL_DIR" --suite cold --order candidate,chunk_only,control
python3 tests/test_recipe.py
python3 tests/verify_invariants.py --gpu
```

See [the measurements](results/exl3-mixed-k2k3-spark.json) for per-workload deltas, the cold comparison and the independent live 384K configuration checks.


### End-to-end evidence

The rebuilt HC mix including finalize measured 4.477 to 2.830 ms at R=4096 and 8.665 to 5.636 ms at R=8192. At fixed chunk size 8192, six cold 8K runs in switch order 0,1,1,0,0,1 gave medians of 805.21 off and 829.00 on (+2.95%). All six had the same token hash. Before the kernel change, the chunk sweep measured 757.05, 766.66 and 764.60 at chunk 4096, 778.63 at chunk 6144 and 817.67 and 812.03 at chunk 8192. The final sweep reached 824.38 at 8K and 878.83 at 32K with five exact passphrases and zero cached tokens. None of these cold runs reached 1000 tok/s.

In the paired decode schedule, adaptive verification alone reached 46.68 greedy and 43.47 sampled, against 36.54 and 32.15 with the control. These short prompts do not use the prefill kernel. The rebuilt repeat reached 49.93 greedy and 42.95 sampled. Variation between runs, including the length of the reasoning prefix, changes how much of a 400-token request follows a regular progression. Greedy code was flat and prose fell from 30.90 to 29.35. Neither prose run fired a hybrid round. The structured and 384-token edit outputs of the rebuilt run matched their controls exactly. Wider verification can change other outputs as described in I-3.

The full two-turn fixture runs with `--suite edit`. Both 408-token answers matched the control byte for byte. The second answer made exactly the additional function rename. Both arms restored 768 of 877 tokens. The second turn improved from 50.85 to 86.78 tok/s and 8.47 to 5.16 s wall time, with TTFT of 526 and 535 ms respectively. The 8K needle follow-up took 536 ms on its first run and 259–266 ms on three warmed follow-ups, slower than the historical 198 ms measurement. At 16K the follow-up reused 16384 of 16405 tokens in 249 ms. The edit gain is primarily in decoding.

For rollback to the prior scheduling and kernel choices set `MAX_CHUNK_SIZE=4096`, `EXL3_HC_PREFILL_MR=0` and `ADAPTIVE_HYBRID_TOKENS=0` in the serving environment.

### Live acceptance

The service allocated 393216 slots, used 98.732 GiB of CUDA memory at startup and reserved a peak of 101.62 GiB during HTTP validation. An 8228-token uncached live request recovered its tracking code. A streamed 407-token edit finished with the expected two renames, an exact source match after removing the Markdown fence and 32 hybrid rounds. The math result was 5319. The generated square function matched the expected syntax tree and passed three execution checks. The FP16 tower identified the red circle twice with one cache hit. The tool turn used the requested argument and returned the supplied count, restoring 512 of 586 tokens. Host page-ins and page-outs for swap and peak service swap all remained zero. These observations cover the 384K allocation and the tested workloads. No prompt filled all 384K slots.

### S-9: Zero-Waste MTP Probe, Single-Query `BC_SAM`, Multimodal Adaptive Safety & `chunk=6144` Headroom
- **Four Counterexamples Fixed in `exllamav3/generator/generator.py` & Launcher**:
  1. **Per-step Python overhead & duplicate `BC_SAM` lookup (eliminated `prose` regression)**: Precomputing `_digit_ids` (`frozenset`) once in `Generator.__init__` and handling `4..15` token suffix horizons in a single `BC_SAM` query eliminated duplicate lookups and pushed greedy `prose` from `29.35 -> 32.39 tok/s` (`+10.4%`) and sampled `prose` to `27.87–28.80 tok/s`.
  2. **1-token `probe` boundary waste**: Passing `probe_token` directly into `iterate_draftmodel_mtp_gen()` breaks at `idx == 0` **only on probe hit** (still 1 MTP call), and seamlessly continues `idx = 1..k-1` on probe miss so block boundaries never lose 2 MTP draft tokens.
  3. **Vision session adaptive lockout (`or job.embeddings`)**: Replaced blanket multimodal disable with strict vocabulary-range truncation (`0 <= tid < raw_vocab_size`) on proposed continuations, unlocking **`81.37 tok/s`** adaptive code-editing inside Vision conversations while guaranteeing zero out-of-vocab image placeholder proposals.
  4. **384K `MemAvailable` headroom (`max_chunk_size = 6144`)**: Measured cold 32K prefill & peak scratch across `4096` (`851.8 tok/s`, `1.87 GiB`), `6144` (`870.8 tok/s`, `2.53 GiB`), and `8192` (`898.3 tok/s`, `3.17 GiB`). Defaulting the 384K service to `6144` retains `97%` of `8192` cold prefill speed while preserving `~655 MiB` extra `MemAvailable` margin below `MemoryHigh=108G`. Constant-stride integer template drafting can also be toggled via `EXL3_STRIDE_DRAFT=0` (`38.00` greedy / `34.98` sampled mean with pure MTP + adaptive `BC_SAM`).
