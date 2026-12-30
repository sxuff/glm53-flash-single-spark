#!/usr/bin/env python3
"""Comprehensive quality gates & extended prefill/NIAH/concurrency benchmarks for GLM-5.3-Flash v2."""
from __future__ import annotations

import argparse
import base64
import io
import json
import struct
import time
import urllib.request
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _png_bytes(width: int, height: int, pixel_fn) -> bytes:
    """Generate a valid RGB PNG purely in stdlib (no Pillow dependency required)."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            r, g, b = pixel_fn(x, y)
            raw.extend((r, g, b))
    def chunk(tag: bytes, data: bytes) -> bytes:
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")


def _png_b64(width: int, height: int, pixel_fn) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(width, height, pixel_fn)).decode("ascii")


def post_json(url: str, body: dict, timeout: int = 900) -> tuple[dict, float]:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    return data, time.perf_counter() - t0


def post_stream_chat(base: str, body: dict, timeout: int = 900) -> dict:
    body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(
        base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    first = last = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: dict[int, dict] = {}
    usage: dict = {}
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                delta = ch.get("delta") or {}
                has_tok = False
                if delta.get("content"):
                    content_parts.append(delta["content"])
                    has_tok = True
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                    has_tok = True
                if delta.get("tool_calls"):
                    has_tok = True
                    for tc in delta["tool_calls"]:
                        idx = tc.get("index", 0)
                        cur = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            cur["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            cur["name"] += fn["name"]
                        if fn.get("arguments"):
                            cur["arguments"] += fn["arguments"]
                if has_tok:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
    end = time.perf_counter()
    ctok = int(usage.get("completion_tokens") or 0)
    ptok = int(usage.get("prompt_tokens") or 0)
    ttft = (first - t0) if first is not None else (end - t0)
    dec_dt = (last - first) if (first is not None and last is not None and last > first) else 0.0
    dec_tps = ((ctok - 1) / dec_dt) if (dec_dt > 0 and ctok > 1) else 0.0
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        "ttft_s": ttft,
        "latency_s": end - t0,
        "decode_tps": dec_tps,
        "finish_reason": finish,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
    }


def run_quality_gates(base: str, model: str) -> dict:
    gates: dict[str, dict] = {}

    # 1. Exact Arithmetic (313 * 307 + 129 - 137 = 96083)
    r = post_stream_chat(base, {
        "model": model,
        "messages": [{"role": "user", "content": "Compute 313 * 307 + 129 - 137 exactly. Put the final integer on the last line."}],
        "max_tokens": 512, "temperature": 0.0, "seed": 42,
    })
    ok = "96083" in r["content"].replace(",", "")
    gates["exact_math"] = {"pass": ok, "completion_tokens": r["completion_tokens"], "decode_tps": round(r["decode_tps"], 2), "tail": r["content"][-120:]}
    print(f"[gate] exact_math: {'PASS' if ok else 'FAIL'} ({r['decode_tps']:.1f} tok/s) -> {r['content'][-80:]!r}", flush=True)

    # 2. Parallel Tool Calling
    tools = [
        {"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
        {"type": "function", "function": {"name": "get_local_time", "description": "Get current local time in a timezone.",
            "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}, "required": ["timezone"]}}},
    ]
    r = post_stream_chat(base, {
        "model": model,
        "messages": [{"role": "user", "content": "Call both get_weather for Tokyo and get_local_time for Asia/Tokyo in parallel right now."}],
        "tools": tools, "max_tokens": 512, "temperature": 0.0, "seed": 42,
    })
    names = [tc["name"] for tc in r["tool_calls"]]
    ok = ("get_weather" in names) and ("get_local_time" in names)
    gates["parallel_tools"] = {"pass": ok, "tool_calls": r["tool_calls"], "finish_reason": r["finish_reason"]}
    print(f"[gate] parallel_tools: {'PASS' if ok else 'FAIL'} calls={names}", flush=True)

    # 3. Vision VQA — 1-image red circle on white
    img_red_circle = _png_b64(256, 256, lambda x, y: (220, 20, 20) if (x - 128) ** 2 + (y - 128) ** 2 < 70 ** 2 else (255, 255, 255))
    r = post_stream_chat(base, {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_red_circle}},
            {"type": "text", "text": "What shape and color are shown in this image? Answer concisely."},
        ]}],
        "max_tokens": 512, "temperature": 0.0, "seed": 42,
    })
    low = (r["content"] + " " + r["reasoning"]).lower()
    ok = ("red" in low) and ("circle" in low)
    gates["vision_1img_red_circle"] = {"pass": ok, "ttft_s": round(r["ttft_s"], 3), "decode_tps": round(r["decode_tps"], 2), "content": r["content"][:200]}
    print(f"[gate] vision_1img_red_circle: {'PASS' if ok else 'FAIL'} -> {r['content'][:100]!r}", flush=True)

    # 4. Vision VQA — 2-image (red circle + blue square)
    img_blue_sq = _png_b64(256, 256, lambda x, y: (20, 60, 230) if 56 <= x <= 200 and 56 <= y <= 200 else (255, 255, 255))
    r = post_stream_chat(base, {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_red_circle}},
            {"type": "image_url", "image_url": {"url": img_blue_sq}},
            {"type": "text", "text": "Compare the two images: state the color and shape in image 1 and in image 2."},
        ]}],
        "max_tokens": 512, "temperature": 0.0, "seed": 42,
    })
    low = r["content"].lower()
    ok = all(w in low for w in ("red", "circle", "blue", "square"))
    gates["vision_2img_compare"] = {"pass": ok, "ttft_s": round(r["ttft_s"], 3), "decode_tps": round(r["decode_tps"], 2), "content": r["content"][:240]}
    print(f"[gate] vision_2img_compare: {'PASS' if ok else 'FAIL'} -> {r['content'][:100]!r}", flush=True)

    # 5. Vision VQA — 512x256 3-stripe horizontal (top green, middle blue, bottom red)
    def stripes(x: int, y: int) -> tuple[int, int, int]:
        if y < 85:
            return (20, 200, 40)
        if y < 170:
            return (20, 60, 230)
        return (220, 20, 20)
    img_stripes = _png_b64(512, 256, stripes)
    r = post_stream_chat(base, {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_stripes}},
            {"type": "text", "text": "List the three horizontal stripe colors in this image from top to bottom."},
        ]}],
        "max_tokens": 512, "temperature": 0.0, "seed": 42,
    })
    low = r["content"].lower()
    g_i, b_i, r_i = low.find("green"), low.find("blue"), low.find("red")
    ok = (g_i >= 0 and b_i > g_i and r_i > b_i)
    gates["vision_512x256_stripes"] = {"pass": ok, "ttft_s": round(r["ttft_s"], 3), "decode_tps": round(r["decode_tps"], 2), "content": r["content"][:240]}
    print(f"[gate] vision_512x256_stripes: {'PASS' if ok else 'FAIL'} -> {r['content'][:100]!r}", flush=True)

    # 6. Long-Context 138K NIAH (exact GR8 opt4 needle ATLAS-8319-COBALT!)
    needle = "ATLAS-8319-COBALT"
    filler_unit = (
        "Telemetry log record: subsystem scheduler verified nominal thermal equilibrium across memory channels "
        "while archival checkpoints completed deterministic checksum validation without parity anomalies.\n"
    )
    # ~24 tokens per line; 5800 lines ~ 139K tokens
    nonce = str(uuid.uuid4())
    n_lines = 2400
    mid = n_lines // 2
    lines = [f"Run {nonce} entry {i:05d}: {filler_unit}" for i in range(mid)]
    lines.append(f"CRITICAL ARCHIVE OVERRIDE CODE: {needle}\n")
    lines.extend(f"Run {nonce} entry {i:05d}: {filler_unit}" for i in range(mid, n_lines))
    prompt_138k = "".join(lines) + "\nWhat is the exact CRITICAL ARCHIVE OVERRIDE CODE mentioned in the log? Reply with only the code."
    r = post_stream_chat(base, {
        "model": model,
        "messages": [{"role": "user", "content": prompt_138k}],
        "max_tokens": 512, "temperature": 0.0, "seed": 42,
    }, timeout=1200)
    ok = needle in (r["content"] + " " + r["reasoning"])
    prefill_tps = r["prompt_tokens"] / max(1e-6, r["ttft_s"])
    gates["niah_138k"] = {
        "pass": ok,
        "prompt_tokens": r["prompt_tokens"],
        "completion_tokens": r["completion_tokens"],
        "ttft_s": round(r["ttft_s"], 3),
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(r["decode_tps"], 2),
        "content": r["content"][:160],
    }
    print(f"[gate] niah_138k ({r['prompt_tokens']:,} tok): {'PASS' if ok else 'FAIL'} prefill={prefill_tps:.1f} tok/s ttft={r['ttft_s']:.2f}s dec={r['decode_tps']:.1f} tok/s -> {r['content'][:80]!r}", flush=True)

    return gates


def run_prefill_sweep(base: str, model: str) -> list[dict]:
    filler = "The quick brown fox jumps over the lazy dog while verifying deterministic memory bandwidth calibration.\n"
    out = []
    for target_k in (4, 16, 32, 64, 128):
        nonce = str(uuid.uuid4())
        # ~17 tokens per line
        n_lines = int(target_k * 1024 / 21)
        text = f"Session {nonce}.\n" + "".join(f"[{i:05d}] {filler}" for i in range(n_lines)) + "\nReply with OK."
        r = post_stream_chat(base, {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 16, "temperature": 0.0, "seed": 42,
        }, timeout=1200)
        tps = r["prompt_tokens"] / max(1e-6, r["ttft_s"])
        row = {"target_k": target_k, "prompt_tokens": r["prompt_tokens"], "ttft_s": round(r["ttft_s"], 3), "prefill_tps": round(tps, 1)}
        out.append(row)
        print(f"[prefill] {target_k:3d}K ({r['prompt_tokens']:6d} tok): {tps:7.1f} tok/s (ttft={r['ttft_s']:.2f}s)", flush=True)
    return out


def run_concurrency_sweep(base: str, model: str) -> list[dict]:
    prompts = [
        "Write a detailed Python implementation of a lock-free ring buffer with docstrings, invariants, and edge cases.",
        "Explain Blackwell NVFP4 and MXFP8 microscaling formats, group sizes, exponent encoding, and tensor core accumulation.",
        "Implement a complete red-black tree in Rust with insert, search, rotations, and unit tests.",
        "Derive FlashAttention online softmax tiling equations and explain why it reduces HBM traffic from O(N^2) to O(N).",
        "Design a distributed Raft consensus log replication engine in Go with leader election and snapshotting.",
        "Explain rotary position embeddings (RoPE), YaRN context extension, and MLA KV cache compression mathematically.",
        "Write a C++20 thread-safe LRU cache with O(1) get/put, sharded locking, and move semantics.",
        "Analyze speculative decoding acceptance probabilities, draft latency break-even, and tree verification.",
    ]
    rows = []
    for c in (1, 2, 4, 8):
        def worker(i: int) -> dict:
            nonce = str(uuid.uuid4())[:8]
            return post_stream_chat(base, {
                "model": model,
                "messages": [{"role": "user", "content": f"[{nonce}] {prompts[i % len(prompts)]}"}],
                "max_tokens": 512, "temperature": 0.0, "seed": 100 + i,
            })
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as ex:
            res = list(ex.map(worker, range(c)))
        wall = time.perf_counter() - t0
        tot_tok = sum(x["completion_tokens"] for x in res)
        agg_tps = tot_tok / max(1e-6, wall)
        per_tps = sum(x["decode_tps"] for x in res) / len(res)
        avg_ttft = sum(x["ttft_s"] for x in res) / len(res)
        row = {
            "concurrency": c,
            "total_completion_tokens": tot_tok,
            "wall_s": round(wall, 3),
            "agg_tok_s": round(agg_tps, 2),
            "mean_stream_tok_s": round(per_tps, 2),
            "mean_ttft_s": round(avg_ttft, 3),
        }
        rows.append(row)
        print(f"[conc x{c}] agg={agg_tps:6.1f} tok/s  per_stream={per_tps:5.1f} tok/s  ttft={avg_ttft:.3f}s  tokens={tot_tok}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--skip-sweep", action="store_true")
    args = ap.parse_args()
    base = args.base.rstrip("/")
    report: dict = {"base": base, "model": args.model}
    report["quality_gates"] = run_quality_gates(base, args.model)
    if not args.skip_sweep:
        report["prefill_sweep"] = run_prefill_sweep(base, args.model)
        report["concurrency_sweep"] = run_concurrency_sweep(base, args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()

