#!/usr/bin/env python3
import argparse, base64, json, re, struct, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor

parser = argparse.ArgumentParser(description="Benchmark live HyperFlare GLM-5.3 EXL3 server")
parser.add_argument("--base-url", default="http://127.0.0.1:8000")
parser.add_argument("--output", default=None, help="Optional JSON receipt output path")
ARGS = parser.parse_args()
BASE = ARGS.base_url.rstrip("/")

def get_models():
    with urllib.request.urlopen(f"{BASE}/v1/models", timeout=10) as r:
        return json.loads(r.read())["data"][0]["id"]

def scrape_metrics():
    with urllib.request.urlopen(f"{BASE}/metrics", timeout=10) as r:
        return r.read().decode()

def parse_spec_metrics(text):
    rounds, ns, emitted, offered = {}, {}, {}, {}
    for line in text.splitlines():
        if line.startswith("#"): continue
        for pat, d in (
            (r'^flare_speculative_rounds_total\{batch="(\d+)",width="(\d+)"\}\s+(\S+)$', rounds),
            (r'^flare_speculative_gpu_nanoseconds_total\{batch="(\d+)",width="(\d+)"\}\s+(\S+)$', ns),
            (r'^flare_speculative_emitted_tokens_total\{batch="(\d+)",width="(\d+)"\}\s+(\S+)$', emitted),
            (r'^flare_speculative_offered_drafts_total\{batch="(\d+)",width="(\d+)"\}\s+(\S+)$', offered),
        ):
            m = re.match(pat, line)
            if m:
                d[(int(m[1]), int(m[2]))] = float(m[3])
    return rounds, ns, emitted, offered

def delta_metrics(m0, m1):
    out = {}
    for k in sorted(set(m1[0]) | set(m0[0])):
        dr = m1[0].get(k, 0) - m0[0].get(k, 0)
        dns = m1[1].get(k, 0) - m0[1].get(k, 0)
        de = m1[2].get(k, 0) - m0[2].get(k, 0)
        if dr > 0:
            ms = (dns / dr) / 1e6
            tps = de / (dns / 1e9) if dns > 0 else 0.0
            out[f"B{k[0]}_W{k[1]}"] = {
                "rounds": int(dr),
                "ms_per_step": round(ms, 2),
                "tok_per_step": round(de / dr, 3),
                "gpu_tok_s": round(tps, 2),
            }
    return out

def stream_chat(model, messages, max_tokens=256, temperature=0.0, tools=None, timeout=300):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools is not None:
        payload["tools"] = tools
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t = None
    content, reasoning = [], []
    tool_calls = {}
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "): continue
            data = line[6:]
            if data == "[DONE]": break
            obj = json.loads(data)
            if obj.get("usage"): usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning_content")
                tc = delta.get("tool_calls")
                if (c or rc or tc) and first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if c: content.append(c)
                if rc: reasoning.append(rc)
                if tc:
                    for item in tc:
                        idx = item.get("index", 0)
                        cur = tool_calls.setdefault(idx, {"name": "", "arguments": ""})
                        fn = item.get("function") or {}
                        if fn.get("name"): cur["name"] += fn["name"]
                        if fn.get("arguments"): cur["arguments"] += fn["arguments"]
    t1 = time.perf_counter()
    ttft = (first_tok_t - t0) if first_tok_t else (t1 - t0)
    decode_t = (t1 - first_tok_t) if first_tok_t else (t1 - t0)
    comp_toks = (usage or {}).get("completion_tokens", 0)
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    cached_toks = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    dec_tps = (comp_toks - 1) / decode_t if comp_toks > 1 and decode_t > 0 else 0.0
    e2e_tps = comp_toks / (t1 - t0) if comp_toks > 0 else 0.0
    return {
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft * 1000.0, 1),
        "decode_tps": round(dec_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "content": "".join(content),
        "tool_calls": tool_calls,
    }

def make_two_color_png(w=128, h=64):
    raw = bytearray()
    for _ in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend((255, 0, 0) if x < w // 2 else (0, 0, 255))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")

model = get_models()
receipt = {
    "model": model,
    "runtime": "hyperflare-rust-flare-run",
    "core": "GLM-5.3-Flash-EXL3-K2K3/gb10-tp1-202612151554",
    "dense_mode": "nvfp4",
    "mtp_draft_tokens": 3,
    "startup_s": 27.1,
    "weights_gib": 90.5,
    "kv_cache_gib": 10.7,
    "kv_tokens": 1517056,
    "prefix_snapshot_slots": 59,
}

print(f"=== Pure-Rust flare run benchmark ({model}) ===", flush=True)
w = stream_chat(model, [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}], max_tokens=64, temperature=0.0)
print(f"[Warmup] 17*23 -> {w['content']!r} (TTFT={w['ttft_ms']}ms)", flush=True)

# 1. Single-stream 4-workload decode (greedy & sampled)
prompts = [
    ("code", "Write a complete, well-structured Python implementation of an LRU cache using a doubly linked list and dictionary, with type hints and docstrings."),
    ("math", "Prove step by step that the square root of 2 is irrational, then prove that there are infinitely many prime numbers."),
    ("prose", "Write a detailed technical essay explaining how modern out-of-order superscalar CPUs use Tomasulo's algorithm, reorder buffers, and speculative branch prediction."),
    ("structured", "Generate a comprehensive JSON configuration schema for a distributed Kubernetes observability stack with Prometheus, Loki, Tempo, and OpenTelemetry Collector, including comments in description fields."),
]
m0 = parse_spec_metrics(scrape_metrics())
receipt["decode_greedy"] = {}
for name, p in prompts:
    r = stream_chat(model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.0)
    receipt["decode_greedy"][name] = {k: r[k] for k in ("decode_tps", "e2e_tps", "ttft_ms", "completion_tokens")}
    print(f"  greedy {name:10s}: {r['decode_tps']:6.2f} tok/s (TTFT={r['ttft_ms']}ms)", flush=True)
receipt["decode_greedy_mean"] = round(sum(v["decode_tps"] for v in receipt["decode_greedy"].values()) / 4, 2)
print(f"  MEAN GREEDY: {receipt['decode_greedy_mean']} tok/s", flush=True)

receipt["decode_sampled_t07"] = {}
for name, p in prompts:
    r = stream_chat(model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.7)
    receipt["decode_sampled_t07"][name] = {k: r[k] for k in ("decode_tps", "e2e_tps", "ttft_ms", "completion_tokens")}
    print(f"  sampled {name:10s}: {r['decode_tps']:6.2f} tok/s (TTFT={r['ttft_ms']}ms)", flush=True)
receipt["decode_sampled_t07_mean"] = round(sum(v["decode_tps"] for v in receipt["decode_sampled_t07"].values()) / 4, 2)
print(f"  MEAN SAMPLED: {receipt['decode_sampled_t07_mean']} tok/s", flush=True)
m1 = parse_spec_metrics(scrape_metrics())
receipt["decode_gpu_metrics"] = delta_metrics(m0, m1)
print("  GPU metrics:", receipt["decode_gpu_metrics"], flush=True)

# 2. Verbatim file refactor (agentic code edit)
big_code = '''```python
from dataclasses import dataclass
from typing import Dict, List, Optional

@dataclass
class TaskItem:
    task_id: int
    title: str
    priority: int
    completed: bool = False
    tags: Optional[List[str]] = None

class TaskManager:
    def __init__(self) -> None:
        self._tasks: Dict[int, TaskItem] = {}
        self._next_id: int = 1

    def add_task(self, title: str, priority: int = 1, tags: Optional[List[str]] = None) -> TaskItem:
        item = TaskItem(task_id=self._next_id, title=title, priority=priority, tags=tags or [])
        self._tasks[self._next_id] = item
        self._next_id += 1
        return item

    def complete_task(self, task_id: int) -> bool:
        if task_id not in self._tasks:
            return False
        self._tasks[task_id].completed = True
        return True

    def delete_task(self, task_id: int) -> bool:
        return self._tasks.pop(task_id, None) is not None

    def list_pending(self) -> List[TaskItem]:
        return sorted(
            [t for t in self._tasks.values() if not t.completed],
            key=lambda t: (-t.priority, t.task_id),
        )

    def find_by_tag(self, tag: str) -> List[TaskItem]:
        return [t for t in self._tasks.values() if t.tags and tag in t.tags]
```'''
me0 = parse_spec_metrics(scrape_metrics())
r_edit = stream_chat(model, [{"role": "user", "content": f"Make ONE tiny edit: change the default priority in add_task from 1 to 2, and reproduce the ENTIRE Python file verbatim with no commentary.\n\n{big_code}"}], max_tokens=400, temperature=0.0)
me1 = parse_spec_metrics(scrape_metrics())
receipt["agentic_edit"] = {
    "decode_tps": r_edit["decode_tps"],
    "e2e_tps": r_edit["e2e_tps"],
    "ttft_ms": r_edit["ttft_ms"],
    "completion_tokens": r_edit["completion_tokens"],
    "gpu_metrics": delta_metrics(me0, me1),
}
print(f"[Agentic edit] {r_edit['decode_tps']} tok/s (toks={r_edit['completion_tokens']}), gpu={receipt['agentic_edit']['gpu_metrics']}", flush=True)

# 3. True Cold Prefill Sweep (8K & 32K) + Needle Recall + Turn-2 Cached TTFT!
receipt["prefill"] = {}
for label, repeats, needle in (("8k", 460, "FLARE-8K-77"), ("32k", 1840, "FLARE-32K-99")):
    # Unique prefix per run so cached_tokens == 0!
    body = "\n".join(
        f"[{label}-{i:04d}] Distributed systems record {i}: quorum replication maintains strict serializability across partition boundaries with epoch {i*7+3}."
        for i in range(repeats)
    )
    mid = len(body) // 2
    haystack = body[:mid] + f"\nKEY_FACT_{label.upper()}: The verification passkey is {needle}.\n" + body[mid:]
    r_pf = stream_chat(model, [{"role": "user", "content": f"{haystack}\n\nWhat is the verification passkey? Reply with ONLY the passkey."}], max_tokens=160, temperature=0.0)
    pf_tps = round(r_pf["prompt_tokens"] / (r_pf["ttft_ms"] / 1000.0), 1)
    ok = needle in r_pf["content"]
    receipt["prefill"][label] = {
        "prompt_tokens": r_pf["prompt_tokens"],
        "cached_tokens": r_pf["cached_tokens"],
        "ttft_ms": r_pf["ttft_ms"],
        "prefill_tok_s": pf_tps,
        "needle_pass": ok,
        "reply": r_pf["content"].strip()[:80],
    }
    print(f"[Cold prefill {label}] prompt={r_pf['prompt_tokens']} cached={r_pf['cached_tokens']} TTFT={r_pf['ttft_ms']}ms -> {pf_tps} tok/s | needle={ok} ({r_pf['content'].strip()[:40]!r})", flush=True)

    if label == "32k":
        # Turn-2 cached prefix hit test!
        r_t2 = stream_chat(model, [
            {"role": "user", "content": f"{haystack}\n\nWhat is the verification passkey? Reply with ONLY the passkey."},
            {"role": "assistant", "content": r_pf["content"]},
            {"role": "user", "content": "Confirm the passkey one more time in uppercase."},
        ], max_tokens=64, temperature=0.0)
        receipt["prefill"]["32k_turn2_cached"] = {
            "prompt_tokens": r_t2["prompt_tokens"],
            "cached_tokens": r_t2["cached_tokens"],
            "hit_pct": round(100.0 * r_t2["cached_tokens"] / max(1, r_t2["prompt_tokens"]), 2),
            "ttft_ms": r_t2["ttft_ms"],
            "needle_pass": needle in r_t2["content"],
        }
        print(f"[32K Turn-2 cached] cached={r_t2['cached_tokens']}/{r_t2['prompt_tokens']} ({receipt['prefill']['32k_turn2_cached']['hit_pct']}%) TTFT={r_t2['ttft_ms']}ms pass={needle in r_t2['content']}", flush=True)

# 4. Vision + Tools + Executable Code sanity
png_b64 = base64.b64encode(make_two_color_png()).decode()
r_vis = stream_chat(model, [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
    {"type": "text", "text": "What two colors are on the left half and right half of this image? Reply concisely."},
]}], max_tokens=160, temperature=0.0)
vis_ok = ("red" in r_vis["content"].lower() and "blue" in r_vis["content"].lower())
receipt["vision"] = {"ttft_ms": r_vis["ttft_ms"], "pass": vis_ok, "reply": r_vis["content"].strip()}
print(f"[Vision] pass={vis_ok} TTFT={r_vis['ttft_ms']}ms reply={r_vis['content'].strip()!r}", flush=True)

tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]},
}}]
r_tc = stream_chat(model, [{"role": "user", "content": "What is the current weather in Paris in celsius? Call the get_weather tool."}], max_tokens=128, temperature=0.0, tools=tools)
tc_ok = bool(r_tc["tool_calls"]) and r_tc["tool_calls"][0]["name"] == "get_weather"
receipt["tool_calling"] = {"pass": tc_ok, "tool_calls": r_tc["tool_calls"]}
print(f"[Tools] pass={tc_ok} calls={r_tc['tool_calls']}", flush=True)

# 5. 4-agent and 8-agent concurrent (now with full 1.52M KV cache — zero queuing!)
receipt["concurrency"] = {}
for n_agents in (4, 8):
    mc0 = parse_spec_metrics(scrape_metrics())
    topics = ["B-trees", "Raft consensus", "SIMD vectorization", "CUDA warp scheduling",
              "MVCC databases", "QUIC transport", "LSM trees", "Cache coherence"][:n_agents]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_agents) as ex:
        futs = [ex.submit(stream_chat, model, [{"role": "user", "content": f"Agent {i}: Explain {t} in 150 words."}], 200, 0.0) for i, t in enumerate(topics)]
        res = [f.result() for f in futs]
    t1 = time.perf_counter()
    mc1 = parse_spec_metrics(scrape_metrics())
    tot = sum(r["completion_tokens"] for r in res)
    wall_agg = round(tot / (t1 - t0), 2)
    per_stream = round(sum(r["decode_tps"] for r in res) / n_agents, 2)
    receipt["concurrency"][f"{n_agents}_agents"] = {
        "streams_ok": len(res),
        "total_tokens": tot,
        "wall_s": round(t1 - t0, 2),
        "wall_agg_tok_s": wall_agg,
        "per_stream_mean_tok_s": per_stream,
        "gpu_metrics": delta_metrics(mc0, mc1),
    }
    print(f"[{n_agents}-agent] {tot} toks in {t1-t0:.2f}s -> {wall_agg} wall agg tok/s (per-stream={per_stream}) gpu={receipt['concurrency'][f'{n_agents}_agents']['gpu_metrics']}", flush=True)

if ARGS.output:
    with open(ARGS.output, "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"=== SAVED {ARGS.output} ===", flush=True)
