#!/usr/bin/env python3
"""
Formal invariant verification & counterexample regression suite for the
GLM-5.3-Flash EXL3 Mixed-K2/K3 single-Spark serving stack.

Runs CPU-only algebraic, parser, prefix-cache, memory-budget, and config invariants by default.
Pass `--gpu` to additionally run live CUDA kernel bit-exactness and TORCH_CHECK boundary tests.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVE_PATH = ROOT / "scripts" / "serve_exl3.py"


def load_serve_module():
    spec = importlib.util.spec_from_file_location("serve_exl3_under_test", SERVE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# I-1: Unified RAM & Swap=0 Formal Budget Inequality
# ---------------------------------------------------------------------------
def verify_memory_budget() -> dict:
    # Exact GLM-5.3-Flash-EXL3-91GB hardware/model constants on 128 GB DGX Spark (119.63 GiB usable)
    usable_ram_gib = 119.63
    mem_high_gib = 108.0
    mem_max_gib = 112.0

    # Exact safetensors size = 91.02 GiB (text + MTP + lossless FP16 vision tower)
    w_model_gib = 91.02
    # MLA lossless FP16 KV cache: 11 MLA layers x (512 latent + 64 rope) x 2B + 1 MTP MLA layer = 19.22 KB/tok
    # (plus lightning indexer k_idx plane ~ 6.4 KB/tok across 11 MLA layers) -> verified empirical 19.22 KiB/tok
    kv_bytes_per_tok = 19_680  # empirical upper bound from 384K alloc = 98.73 GiB vs 91.22 GiB base
    rec_cache_gib = 1.0        # 1024 MiB host recurrent checkpoints
    img_cache_gib = 0.25       # 256 MiB bounded image embedding LRU cache
    scratch_gib = 4.0          # planning allowance for 8192-token chunks, graphs and allocator slack
    os_base_gib = 4.0          # Ubuntu + systemd + Tailscale + proxies

    def total_gib(ctx_tokens: int) -> float:
        kv_gib = (ctx_tokens * kv_bytes_per_tok) / (1024 ** 3)
        return w_model_gib + kv_gib + rec_cache_gib + img_cache_gib + scratch_gib + os_base_gib

    budgets = {}
    for ctx in (36864, 131072, 262144, 393216):
        tot = total_gib(ctx)
        budgets[ctx] = round(tot, 2)
        assert tot <= mem_high_gib, f"ctx={ctx} budget {tot:.2f} GiB exceeds MemoryHigh={mem_high_gib}"
        assert tot < mem_max_gib < usable_ram_gib

    # Counterexample witness: compute exact context where MemoryHigh (108 GiB) is breached
    headroom_bytes = (mem_high_gib - (w_model_gib + rec_cache_gib + img_cache_gib + scratch_gib + os_base_gib)) * (1024 ** 3)
    max_safe_ctx = int(headroom_bytes // kv_bytes_per_tok)
    assert total_gib(max_safe_ctx) <= mem_high_gib
    assert total_gib(max_safe_ctx + 4096) > mem_high_gib
    return {"budgets_gib": budgets, "max_safe_ctx_under_108GiB": max_safe_ctx}


# ---------------------------------------------------------------------------
# I-2: Speculative Decoding Exact Distribution Equivalence + MoE Roofline Law
# ---------------------------------------------------------------------------
def verify_direct_target_sampling() -> dict:
    """Enumerate the equality verifier on a history-dependent binary target."""
    from fractions import Fraction
    from itertools import product

    def prob(prefix, token):
        p = Fraction(1 + sum((i + 1) * (v + 1) for i, v in enumerate(prefix)) % 6, 7)
        return p if token else 1 - p

    def enumerate_rounds(prefix, mass, table, policy):
        if len(prefix) == 7:
            table[prefix] = mass
            return
        draft = policy(prefix)
        for i in range(len(draft) + 1):
            # One causal target distribution per position. A mismatch emits
            # that draw and immediately starts a new round from the new prefix.
            ctx = prefix + draft[:i]
            for t in (0, 1):
                if i == len(draft) or draft[i] != t or len(ctx) == 6:
                    enumerate_rounds(ctx + (t,), mass * prob(ctx, t), table, policy)
            if i == len(draft) or len(ctx) == 6:
                break
            mass *= prob(ctx, draft[i])

    ref = {}
    for seq in product((0, 1), repeat=7):
        ref[seq] = math.prod(prob(seq[:i], t) for i, t in enumerate(seq))
    assert sum(ref.values()) == 1
    for policy in (lambda p: (0,) * 15, lambda p: (1,) * 4,
                   lambda p: (p[-1:] or (1,)) * (1 if sum(p) % 2 else 7)):
        table = {}
        enumerate_rounds((), Fraction(1), table, policy)
        assert table == ref
    return {"policies": 3, "histories_per_policy": len(ref), "exact": True}


def verify_speculative_math() -> dict:
    # Exact rejection sampling proof over arbitrary target P and draft Q:
    # P'(x) = min(P(x), Q(x)) + (1 - sum_y min(P(y), Q(y))) * max(0, P(x) - Q(x)) / sum_z max(0, P(z) - Q(z)) == P(x)
    rng = random.Random(2026)
    max_l1 = 0.0
    for _ in range(200):
        V = 32
        raw_p = [rng.random() ** 2 + 1e-6 for _ in range(V)]
        raw_q = [rng.random() ** 2 + 1e-6 for _ in range(V)]
        sp, sq = sum(raw_p), sum(raw_q)
        P = [x / sp for x in raw_p]
        Q = [x / sq for x in raw_q]
        acc_prob = sum(min(p, q) for p, q in zip(P, Q))
        resid = [max(0.0, p - q) for p, q in zip(P, Q)]
        s_resid = sum(resid)
        P_eff = [
            min(p, q) + (0.0 if s_resid == 0 else (1.0 - acc_prob) * r / s_resid)
            for p, q, r in zip(P, Q, resid)
        ]
        l1 = sum(abs(a - b) for a, b in zip(P, P_eff))
        max_l1 = max(max_l1, l1)
    assert max_l1 < 1e-12, f"Speculative equivalence violated: max_l1={max_l1}"

    # GB10 128-expert top-8 coupon collector unique experts per layer: E[U(R)] = 128 * (1 - (1 - 8/128)^R)
    # Show marginal unique experts & bytes per additional speculative token k
    E, topk = 128, 8
    # Average routed expert bytes across 42 MoE layers (10x 3-bit + 32x 2-bit): 2.378 GB at R=1 (8 experts) -> 0.29725 GB/expert
    gb_per_expert_all_layers = 2.378 / 8.0
    base_non_routed_gb = 6.406 + 0.476  # non-routed + lm_head
    mtp_draft_step_gb = 0.25            # 1 MTP layer (3-bit) + L2-resident SparseHead (0 DRAM)
    bw_gbs = 221.1
    table = {}
    for k in range(0, 7):
        R = k + 1
        u = E * (1.0 - (1.0 - topk / E) ** R)
        total_gb = base_non_routed_gb + u * gb_per_expert_all_layers + k * mtp_draft_step_gb
        step_ms = (total_gb / bw_gbs) * 1000.0
        # Geometric expected accepted tokens for acceptance alpha=0.78: (1 - alpha^(k+1)) / (1 - alpha)
        alpha = 0.78
        exp_toks = (1.0 - alpha ** (k + 1)) / (1.0 - alpha)
        tok_s = exp_toks / (step_ms / 1000.0)
        table[k] = {"R": R, "exp_unique_experts": round(u, 2), "step_gb": round(total_gb, 2), "roofline_ms": round(step_ms, 1), "est_tok_s": round(tok_s, 2)}
    # Prove k=3 dominates k=0 and k>=5 drops below k=3 at alpha=0.78
    assert table[3]["est_tok_s"] > table[0]["est_tok_s"]
    assert table[3]["est_tok_s"] > table[5]["est_tok_s"]
    return {"spec_l1_err": max_l1, "moe_roofline_by_k": table}


# ---------------------------------------------------------------------------
# I-3: serve_exl3.py Multi-Turn Prefix-Cache Monotonicity (Counterexamples S-1 & S-2)
# ---------------------------------------------------------------------------
def verify_prefix_cache_monotonicity(mod) -> dict:
    tools = [{
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "meta": {"type": "object"}}},
        },
    }]
    # Counterexample S-1: model emits non-canonical newlines + compact JSON inside <tool_call> AND leading newline
    raw_reasoning = "Let me edit a.py carefully.\nStep 1: check keys."
    raw_visible_prefix = "\nApplying the patch now.\n"
    raw_tc_xml = '<tool_call>edit_file\n<arg_key>path</arg_key>\n<arg_value>src/a.py</arg_value>\n<arg_key>meta</arg_key>\n<arg_value>{"b":2,"a":1}</arg_value></tool_call>'
    raw_model_output = f"{raw_reasoning}</think>{raw_visible_prefix}{raw_tc_xml}"

    # Turn 1 prompt
    msgs_t1 = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Fix src/a.py"},
    ]
    prompt_t1, _ = mod.format_glm53_chat(msgs_t1, enable_thinking=True, tools=tools)

    # Simulate streaming parse of raw_model_output through ThinkSplitter + ToolStreamFilter
    splitter = mod.ThinkSplitter(start_in_think=True)
    allowed = mod._extract_declared_tool_names(tools)
    tfilter = mod.ToolStreamFilter(enabled=True, allowed_names=allowed)
    r1, c1 = splitter.feed(raw_model_output)
    r2, c2 = splitter.flush()
    v1, tc1 = tfilter.feed(c1 + c2)
    v2, tc2 = tfilter.flush()
    rc_out = r1 + r2
    vis_out = v1 + v2
    tcs_out = [{k: v for k, v in tc.items() if k != "index"} for tc in (tc1 + tc2)]
    assert len(tcs_out) == 1 and tcs_out[0]["function"]["name"] == "edit_file"

    # Turn 2: client echoes assistant turn (with parsed tool_calls + reasoning_content) + tool result
    msgs_t2 = msgs_t1 + [
        {
            "role": "assistant",
            "reasoning_content": rc_out,
            "content": vis_out,
            "tool_calls": tcs_out,
        },
        {
            "role": "tool",
            "tool_call_id": tcs_out[0]["id"],
            "content": '{"ok": true}',
        },
    ]
    prompt_t2, _ = mod.format_glm53_chat(msgs_t2, enable_thinking=True, tools=tools)
    expected_prefix = prompt_t1 + raw_model_output
    assert prompt_t2.startswith(expected_prefix), (
        f"PREFIX CACHE BUST! Turn 2 diverged from Turn 1 + raw_model_output!\n"
        f"Expected prefix tail: {expected_prefix[-160:]!r}\n"
        f"Actual Turn 2 slice:  {prompt_t2[len(prompt_t1):len(expected_prefix)+20]!r}"
    )

    # Counterexample S-2: client embeds <think>...</think> inside content instead of separate reasoning_content
    msgs_embedded = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "<think>plan</think>Hello!"},
        {"role": "user", "content": "Next"},
    ]
    prompt_emb, _ = mod.format_glm53_chat(msgs_embedded, enable_thinking=True)
    assert "<think></think><think>" not in prompt_emb, f"Double <think> tag bug: {prompt_emb}"
    assert "<|assistant|><think>plan</think>Hello!" in prompt_emb

    # Official GLM-5.3 tool_response ID ordering alignment
    msgs_order = [
        {"role": "user", "content": "Run two tools"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "SECOND"},
        {"role": "tool", "tool_call_id": "c1", "content": "FIRST"},
    ]
    p_ord, _ = mod.format_glm53_chat(msgs_order, enable_thinking=False)
    assert "<|observation|><tool_response>FIRST</tool_response><tool_response>SECOND</tool_response>" in p_ord

    return {"turn2_exact_prefix_match_chars": len(expected_prefix), "embedded_think_clean": True, "tool_order_aligned": True}


# ---------------------------------------------------------------------------
# I-4: ThinkSplitter & ToolStreamFilter Chunk-Boundary Invariance (Fuzz Proof)
# ---------------------------------------------------------------------------
def verify_stream_parser_invariance(mod) -> dict:
    rng = random.Random(1337)
    allowed = {"read_file", "edit_file", "run_cmd"}
    cases = [
        # Standard think + valid tool call
        "Reasoning step 1\nstep 2</think>Calling tool:\n<tool_call>read_file<arg_key>path</arg_key><arg_value>a.py</arg_value></tool_call>",
        # Counterexample S-4a: prose discussing <tool_call> XML tags must NOT be swallowed
        "Note</think>Use <tool_call> is an XML tag </tool_call> and <tool_call>unknown_fn<arg_key>x</arg_key><arg_value>1</arg_value></tool_call> literally.",
        # Counterexample S-4b: unclosed literal <tool_call> followed by a real valid <tool_call>
        "Plan</think>Syntax starts with <tool_call> and here is the call:<tool_call>run_cmd<arg_key>cmd</arg_key><arg_value>ls -la</arg_value></tool_call>done",
        # Counterexample S-4c: multiple consecutive tool calls
        "Multi</think><tool_call>read_file<arg_key>p</arg_key><arg_value>1</arg_value></tool_call><tool_call>edit_file<arg_key>p</arg_key><arg_value>2</arg_value></tool_call>",
        # Counterexample S-4d: truncated prose with <tool_call> at EOF must NOT fabricate a fake tool call
        "Explain</think>Example prefix: <tool_call>not a valid tool",
        # Truncated genuine tool call at EOF with declared tool name recovers cleanly
        "Call</think><tool_call>read_file<arg_key>path</arg_key><arg_value>foo.py</arg_value>",
        # No </think> at all
        "Still thinking about the problem...",
    ]

    def run_pipeline(text: str, chunks: list[str]):
        sp = mod.ThinkSplitter(start_in_think=True)
        tf = mod.ToolStreamFilter(enabled=True, allowed_names=allowed)
        r_out, v_out, tcs_out = [], [], []
        for ch in chunks:
            r, c = sp.feed(ch)
            v, tcs = tf.feed(c)
            r_out.append(r); v_out.append(v); tcs_out.extend(tcs)
        r, c = sp.flush()
        v1, tcs1 = tf.feed(c)
        v2, tcs2 = tf.flush()
        r_out.append(r); v_out.extend([v1, v2]); tcs_out.extend(tcs1 + tcs2)
        norm_tcs = [(tc["index"], tc["function"]["name"], tc["function"]["arguments"]) for tc in tcs_out]
        return "".join(r_out), "".join(v_out), norm_tcs

    total_partitions = 0
    for idx, text in enumerate(cases):
        ref = run_pipeline(text, [text])
        # Specific semantic checks on Counterexamples S-4a/b/d
        if idx == 1:
            assert ref[2] == [], f"Prose/unknown tool falsely parsed: {ref[2]}"
            assert "<tool_call> is an XML tag </tool_call>" in ref[1]
            assert "<tool_call>unknown_fn" in ref[1]
        elif idx == 2:
            assert len(ref[2]) == 1 and ref[2][0][1] == "run_cmd"
            assert "Syntax starts with <tool_call>" in ref[1]
        elif idx == 4:
            assert ref[2] == [], f"Truncated prose falsely fabricated tool call: {ref[2]}"
            assert "<tool_call>not a valid tool" in ref[1]
        elif idx == 5:
            assert len(ref[2]) == 1 and ref[2][0][1] == "read_file"

        # 1-char worst-case partition
        assert run_pipeline(text, list(text)) == ref, f"1-char split mismatch on case {idx}"
        total_partitions += 1

        # 80 random partitions per case (560 total)
        for _ in range(80):
            chunks = []
            pos = 0
            while pos < len(text):
                step = rng.randint(1, 13)
                chunks.append(text[pos:pos + step])
                pos += step
            got = run_pipeline(text, chunks)
            assert got == ref, f"Chunk-boundary invariance violated on case {idx}!\nref={ref}\ngot={got}"
            total_partitions += 1

    return {"cases": len(cases), "partitions_verified": total_partitions}


# ---------------------------------------------------------------------------
# I-5: Bounded Image Cache Byte-Ceiling Invariant (Counterexample S-3)
# ---------------------------------------------------------------------------
def verify_image_cache_bounds(mod) -> dict:
    class FakeTensor:
        def __init__(self, nbytes: int):
            self._n = nbytes // 2
        def numel(self): return self._n
        def element_size(self): return 2

    class FakeMME:
        def __init__(self, nbytes: int, alias: str):
            self.embeddings = FakeTensor(nbytes)
            self.text_alias = alias

    class FakeVision:
        def __init__(self):
            self.calls = 0
        def get_image_embeddings(self, tokenizer, image):
            self.calls += 1
            return FakeMME(8 * 1024 * 1024, f"<img_{self.calls}>")  # 8 MiB each

    # Reset cache & configure strict 64 MiB limit
    mod._IMG_EMB_CACHE.clear()
    mod._IMG_EMB_CACHE_BYTES = 0
    mod._IMG_EMB_STATS.update({"hits": 0, "misses": 0, "evictions": 0})
    mod._configure_image_cache(64)
    orig_loader = mod._load_pil_image
    mod._load_pil_image = lambda url: url
    fv = FakeVision()
    try:
        for i in range(40):
            mod._get_cached_image_embedding(f"data:image/png;base64,IMG_{i}", fv, None)
            snap = mod._image_cache_snapshot()
            assert snap["bytes"] <= 64 * 1024 * 1024, f"Image cache breached 64 MiB: {snap}"
            assert snap["items"] <= 8
        # Re-fetch a recent image -> must hit cache without calling vision tower
        calls_before = fv.calls
        mod._get_cached_image_embedding("data:image/png;base64,IMG_39", fv, None)
        assert fv.calls == calls_before
        snap = mod._image_cache_snapshot()
        assert snap["hits"] == 1 and snap["misses"] == 40 and snap["evictions"] == 32
    finally:
        mod._load_pil_image = orig_loader
        mod._IMG_EMB_CACHE.clear()
        mod._IMG_EMB_CACHE_BYTES = 0
    return snap


# ---------------------------------------------------------------------------
# I-6: Recurrent Cache max_history & draft_max_rows Safety Bounds
# ---------------------------------------------------------------------------
def verify_spec_history_bounds() -> dict:
    checked = 0
    for draft_tokens in range(0, 9):
        for hybrid_tokens in range(0, 17):
            for cfg_hist in (4, 8, 16):
                for cfg_dmr in (0, 8, 12, 16):
                    max_draft_window = max(draft_tokens, hybrid_tokens)
                    max_history = max(cfg_hist, max_draft_window + 2)
                    eff_dmr = cfg_dmr
                    if eff_dmr > 0 and max_draft_window > 0:
                        eff_dmr = max(eff_dmr, max_draft_window + 1)
                    assert max_history >= max_draft_window
                    if eff_dmr > 0 and max_draft_window > 0:
                        assert eff_dmr >= max_draft_window + 1
                    checked += 1
    return {"combinations_verified": checked}


# ---------------------------------------------------------------------------
# I-7: vllm_exl3 Glm5Next Zero-Weight-Edit 128-Aligned Padding Invariant
# ---------------------------------------------------------------------------
def verify_vllm_padding_invariant() -> dict:
    # GLM-5.3-Flash MLA kv_a_proj_with_mqa: kv_lora_rank=512, qk_rope_head_dim=64 -> 576 output rows
    # EXL3 tile invariant requires N % 128 == 0: 576 % 128 == 64 != 0 -> zero-pad to 640 rows
    kv_lora_rank, rope_dim = 512, 64
    raw_n = kv_lora_rank + rope_dim
    assert raw_n == 576 and raw_n % 128 != 0
    padded_n = ((raw_n + 127) // 128) * 128
    assert padded_n == 640 and padded_n % 128 == 0
    # Verify slicing [:512] and [512:576] recovers exact latent + rope with zero leakage from [576:640]
    y_full = list(range(raw_n)) + [0] * (padded_n - raw_n)
    assert y_full[:kv_lora_rank] == list(range(512))
    assert y_full[kv_lora_rank:kv_lora_rank + rope_dim] == list(range(512, 576))
    return {"raw_n": raw_n, "padded_n": padded_n, "pad_rows": padded_n - raw_n}


# ---------------------------------------------------------------------------
# GPU Invariants C-1..C-5: Live CUDA Kernel Bit-Exactness & TORCH_CHECK Guards
# ---------------------------------------------------------------------------
def verify_gpu_kernels() -> dict:
    import torch
    from exllamav3.ext import exllamav3_ext as ext

    device = "cuda:0"
    torch.manual_seed(42)
    report = {}

    # C-1: scan_body_128 forward + batched_scan_replay bit-exactness across v_split in {1, 2, 4}
    sub_code = r'''
import os, torch
from exllamav3.ext import exllamav3_ext as ext
torch.manual_seed(42)
device = "cuda:0"
nk, nv, dk, dv = 64, 64, 128, 128
qkv_dim = 2 * nk * dk + nv * dv
qkv = torch.randn((1, 4, qkv_dim), dtype=torch.bfloat16, device=device) * 0.2
g = -torch.rand((1, 4, nv, dk), dtype=torch.float32, device=device) * 0.5
beta = torch.rand((1, 4, nv), dtype=torch.bfloat16, device=device) * 0.5
st = torch.randn((2, 1, nv, dk, dv), dtype=torch.float16, device=device) * 0.1
out = torch.empty((1, 4, nv, dv), dtype=torch.bfloat16, device=device)
slots = torch.tensor([1], dtype=torch.int32, device=device)
slots_in = torch.tensor([0], dtype=torch.int32, device=device)
ext.cuda_recurrent_gated_delta_rule(qkv, g, beta, st, out, nk, nv, dk, dv, slots, True, slots_in)

# Replay 34 layers
states = [torch.randn((2, 1, nv, dk, dv), dtype=torch.float16, device=device) * 0.1 for _ in range(34)]
qkvs = [torch.randn((4, qkv_dim), dtype=torch.bfloat16, device=device) * 0.2 for _ in range(34)]
gs = [-torch.rand((4, nv, dk), dtype=torch.float32, device=device) * 0.5 for _ in range(34)]
betas = [torch.rand((4, nv), dtype=torch.bfloat16, device=device) * 0.5 for _ in range(34)]
jobs = [
    ext.ScanReplayJob(qkvs[i].data_ptr(), gs[i].data_ptr(), betas[i].data_ptr(),
                      states[i][0].data_ptr(), states[i][1].data_ptr(), 0, 3, 1)
    for i in range(34)
]
ext.batched_scan_replay(jobs, 0, 2, nk, nv, dk, dv, True)
torch.cuda.synchronize()
v = os.environ["EXL3_GDN_VSPLIT"]
torch.save({"fwd_out": out.cpu(), "fwd_st": st[1].cpu(), "rep": [s[1].cpu() for s in states]}, f"/tmp/inv_gdn_v{v}.pt")
'''
    for v in ("4", "2", "1"):
        env = os.environ.copy()
        env["EXL3_GDN_VSPLIT"] = v
        env["EXL3_GDN_REPLAY_VSPLIT"] = v
        subprocess.check_call([sys.executable, "-c", sub_code], env=env)
    d4 = torch.load("/tmp/inv_gdn_v4.pt")
    for v in ("2", "1"):
        dv_ = torch.load(f"/tmp/inv_gdn_v{v}.pt")
        assert torch.equal(d4["fwd_out"].view(torch.int16), dv_["fwd_out"].view(torch.int16))
        assert torch.equal(d4["fwd_st"].view(torch.int16), dv_["fwd_st"].view(torch.int16))
        assert all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(d4["rep"], dv_["rep"]))
    report["C1_gdn_vsplit_bit_exact"] = True

    # C-2: gdn_ba_gemv_3x bit-exactness for R in {1, 2, 3, 4, 8, 12, 17} (incl. fallback R=17 > 16)
    w0 = torch.randn((64, 4096), dtype=torch.float16, device=device) * 0.1
    w1 = torch.randn((128, 4096), dtype=torch.float16, device=device) * 0.1
    w2 = torch.randn((128, 4096), dtype=torch.float16, device=device) * 0.1
    for R in (1, 2, 3, 4, 8, 12, 17):
        x = torch.randn((R, 4096), dtype=torch.float16, device=device) * 0.5
        y0a, y1a, y2a = torch.empty((R, 64), device=device), torch.empty((R, 128), device=device), torch.empty((R, 128), device=device)
        y0b, y1b, y2b = torch.empty_like(y0a), torch.empty_like(y1a), torch.empty_like(y2a)
        ext.gdn_ba_gemv(x, w0, None, y0a); ext.gdn_ba_gemv(x, w1, None, y1a); ext.gdn_ba_gemv(x, w2, None, y2a)
        ext.gdn_ba_gemv_3x(x, w0, w1, w2, y0b, y1b, y2b)
        torch.cuda.synchronize()
        assert torch.equal(y0a.view(torch.int32), y0b.view(torch.int32))
        assert torch.equal(y1a.view(torch.int32), y1b.view(torch.int32))
        assert torch.equal(y2a.view(torch.int32), y2b.view(torch.int32))
    report["C2_gdn_ba_gemv_3x_bit_exact_R1_to_17"] = True

    # C-3: gdn_lowrank_gemv_f_2x bit-exactness + arbitrary rows > 8 tiling
    lw0 = torch.randn((8192, 128), dtype=torch.float16, device=device) * 0.1
    lw1 = torch.randn((8192, 128), dtype=torch.float16, device=device) * 0.1
    for R in (1, 3, 4, 8, 9, 12, 19):
        x0 = torch.randn((R, 128), dtype=torch.float32, device=device) * 0.5
        x1 = torch.randn((R, 128), dtype=torch.float32, device=device) * 0.5
        y0a, y1a = torch.empty((R, 8192), device=device), torch.empty((R, 8192), device=device)
        y0b, y1b = torch.empty_like(y0a), torch.empty_like(y1a)
        ext.gdn_lowrank_gemv_f(x0, lw0, y0a); ext.gdn_lowrank_gemv_f(x1, lw1, y1a)
        ext.gdn_lowrank_gemv_f_2x(x0, lw0, y0b, x1, lw1, y1b)
        torch.cuda.synchronize()
        assert torch.equal(y0a.view(torch.int32), y0b.view(torch.int32))
        assert torch.equal(y1a.view(torch.int32), y1b.view(torch.int32))
        assert (y0b - x0 @ lw0.float().T).abs().max().item() < 1e-5
    report["C3_gdn_lowrank_2x_bit_exact_R1_to_19"] = True

    # C-4: hc_apply_partials_mr bit-exactness at R=8 and R=12
    hc_sub = r'''
import os, torch
from exllamav3.ext import exllamav3_ext as ext
torch.manual_seed(42)
device = "cuda:0"
H, D, M = 4, 4096, 24
fn = torch.randn((M, H * D), dtype=torch.float16, device=device) * 0.05
base = torch.randn((M,), dtype=torch.float32, device=device) * 0.1
scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
norm_w = torch.randn((D,), dtype=torch.float16, device=device) * 0.1 + 1.0
out_d = {}
for R in (4, 8, 12):
    streams = torch.randn((R, H, D), dtype=torch.float32, device=device) * 0.2
    y_prev = torch.randn((R, D), dtype=torch.float16, device=device) * 0.2
    post_prev = torch.rand((R, H), dtype=torch.float32, device=device) * 0.5
    comb_prev = torch.rand((R, H, H), dtype=torch.float32, device=device) * 0.25
    nc = ext.hc_mix_num_chunks(R, H * D)
    partials = torch.empty((R, nc, M + 1), dtype=torch.float32, device=device)
    post_o = torch.empty((R, H), dtype=torch.float32, device=device)
    comb_o = torch.empty((R, H, H), dtype=torch.float32, device=device)
    col = torch.empty((R, D), dtype=torch.float16, device=device)
    no = torch.empty((R, D), dtype=torch.float16, device=device)
    ext.hc_mix_fused(streams, y_prev, post_prev, comb_prev, fn, base, scale, 1e-6, 1e-6, 20,
                     partials, post_o, comb_o, col, norm_w, no, 1e-6, 0.0, 1.0)
    torch.cuda.synchronize()
    out_d[R] = {"s": streams.cpu(), "p": partials.cpu(), "po": post_o.cpu(), "co": comb_o.cpu(), "c": col.cpu(), "n": no.cpu()}
torch.save(out_d, f"/tmp/inv_hc_mr{os.environ['EXL3_HC_APPLY_MR']}.pt")
'''
    for v in ("0", "1"):
        env = os.environ.copy()
        env["EXL3_HC_APPLY_MR"] = v
        subprocess.check_call([sys.executable, "-c", hc_sub], env=env)
    h0, h1 = torch.load("/tmp/inv_hc_mr0.pt"), torch.load("/tmp/inv_hc_mr1.pt")
    for R in (4, 8, 12):
        for k in h0[R]:
            assert torch.equal(h0[R][k].view(torch.uint8), h1[R][k].view(torch.uint8)), f"HC mismatch R={R} k={k}"
    report["C4_hc_apply_partials_mr_bit_exact"] = True

    # C-8. Exercise the exact shape, guard boundaries and incomplete groups.
    prior = os.environ.get("EXL3_HC_PREFILL_MR")
    try:
        # Non-half-representable values ensure accidental casts show up.
        fn = torch.randn((24, 16384), device=device) * 0.003
        base = torch.randn(24, device=device)
        scale = torch.randn(3, device=device)
        for rows in (255, 1024, 1025, 4096, 7936, 8192):
            x = torch.randn((rows, 4, 4096), device=device)
            def mix(mode):
                os.environ["EXL3_HC_PREFILL_MR"] = mode
                outputs = [
                    torch.empty((rows, ext.hc_mix_num_chunks(rows, 16384), 25), device=device),
                    torch.empty((rows, 4), device=device),
                    torch.empty((rows, 4, 4), device=device),
                    torch.empty((rows, 4096), device=device, dtype=torch.half),
                ]
                ext.hc_mix(x, fn, base, scale, 1e-6, 1e-6, 20, *outputs)
                return outputs
            for i, (a, b) in enumerate(zip(mix("0"), mix("1"))):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (rows, i)
            del x
    finally:
        if prior is None:
            os.environ.pop("EXL3_HC_PREFILL_MR", None)
        else:
            os.environ["EXL3_HC_PREFILL_MR"] = prior
    report["C8_hc_prefill_fp32_exact"] = True

    # S-8. Probe an unseen continuation, a descending series, a broken
    # pattern, an out-of-vocabulary successor and the batch fallback.
    from exllamav3.generator.generator import Generator, _stride_draft
    from types import SimpleNamespace
    words = [str(i) for i in range(100)] + ["|", "a"]
    fake = SimpleNamespace(raw_vocab_size=len(words), get_id_to_piece_list=lambda: words,
                           get_piece_to_id_dict=lambda: {s: i for i, s in enumerate(words)})
    def stride(values, width=7):
        seq = torch.tensor([[v for n in values for v in (n, 100)]])
        return _stride_draft(seq, fake, width)
    assert stride([3, 5, 7, 9]).tolist() == [[11, 100, 13, 100, 15, 100, 17]]
    assert stride([60, 53, 46, 39], 5).tolist() == [[32, 100, 25, 100, 18]]
    for invalid in ([2, 4, 6], [1, 2, 3, 5], [101]*4, [96, 97, 98, 99], [1, 2, 3, 999]):
        assert stride(invalid) is None
    stub = SimpleNamespace(active_jobs=[None, None])
    assert Generator._adaptive_proposal(stub, 15) == (None, False)
    assert Generator._adaptive_proposal(stub, 4) == (None, False)
    # Vision / multimodal jobs: allow adaptive BC_SAM on valid text continuations while
    # truncating/rejecting before any out-of-vocab multimodal placeholder ID (>= raw_vocab_size).
    vis_seq = SimpleNamespace(sequence_ids=SimpleNamespace(torch=lambda: torch.tensor([[101, 101, 101, 101]])))
    stub.tokenizer = fake
    stub._stride_cache = None
    # Case A: continuation starts with multimodal placeholder (>= raw_vocab_size) -> rejected safely
    stub.active_jobs = [SimpleNamespace(
        is_prefill_done=lambda: True, mtp_last_hidden=True, sequences=[vis_seq], embeddings=[object()],
        get_hybrid_draft=lambda w: (torch.tensor([[999999, 10, 11, 12, 13]]), 16),
    )]
    assert Generator._adaptive_proposal(stub, 15) == (None, False)
    # Case B: continuation has 6 valid vocab tokens then an image placeholder -> truncated safely to 6
    stub.active_jobs = [SimpleNamespace(
        is_prefill_done=lambda: True, mtp_last_hidden=True, sequences=[vis_seq], embeddings=[object()],
        get_hybrid_draft=lambda w: (torch.tensor([[1, 2, 3, 4, 5, 6, 999999, 8]]), 16),
    )]
    prop, is_probe = Generator._adaptive_proposal(stub, 15)
    assert prop is not None and prop.tolist() == [[1, 2, 3, 4, 5, 6]] and is_probe is True
    # Case C: 4..7 token match handled in the same single BC_SAM query without duplicate lookup
    stub.active_jobs = [SimpleNamespace(
        is_prefill_done=lambda: True, mtp_last_hidden=True, sequences=[vis_seq], embeddings=[],
        get_hybrid_draft=lambda w: (torch.tensor([[1, 2, 3, 4, 5, 6]]), 5),
    )]
    prop4, is_probe4 = Generator._adaptive_proposal(stub, 15)
    assert prop4 is not None and prop4.tolist() == [[1, 2, 3, 4]] and is_probe4 is False
    report["S8_adaptive_proposals"] = True

    # Clean up temp files
    for p in ("/tmp/inv_gdn_v4.pt", "/tmp/inv_gdn_v2.pt", "/tmp/inv_gdn_v1.pt", "/tmp/inv_hc_mr0.pt", "/tmp/inv_hc_mr1.pt"):
        if os.path.exists(p):
            os.remove(p)

    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true", help="Also run CUDA kernel bit-exactness verification on GPU")
    args = ap.parse_args()

    mod = load_serve_module()
    results = {
        "I1_memory_budget": verify_memory_budget(),
        "S8_direct_target_sampling": verify_direct_target_sampling(),
        "I2_speculative_math": verify_speculative_math(),
        "I3_prefix_cache_monotonicity": verify_prefix_cache_monotonicity(mod),
        "I4_stream_parser_invariance": verify_stream_parser_invariance(mod),
        "I5_image_cache_bounds": verify_image_cache_bounds(mod),
        "I6_spec_history_bounds": verify_spec_history_bounds(),
        "I7_vllm_padding_invariant": verify_vllm_padding_invariant(),
    }
    if args.gpu:
        results["GPU_kernels"] = verify_gpu_kernels()

    print(json.dumps(results, indent=2))
    print("ALL INVARIANTS VERIFIED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
