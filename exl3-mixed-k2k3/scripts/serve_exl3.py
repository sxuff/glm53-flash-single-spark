#!/usr/bin/env python3
"""Minimal OpenAI-compatible HTTP/SSE server for GLM-5.3-Flash EXL3 on NVIDIA DGX Spark (GB10).

Features:
- Zero web-framework dependencies (stdlib ThreadingHTTPServer + ExLlamaV3 >= 1.7.0).
- Native 3-bit MTP speculative decoding + warmed SparseHead (sparse_draft_head=2048)
  + batch-aware draft_max_rows + lossless FP16 MLA KV cache (~615 MiB at 32K).
- Native lossless FP16 Vision support (OpenAI image_url base64 data URIs or HTTP/local paths).
- Native GLM-5.3 OpenAI tool calling (tools / tool_calls / role=tool / multi-turn <tool_call> XML).
- Streaming & non-streaming <think>...</think> reasoning_content splitting + reasoning_effort.
- Dedicated GPU decode worker pinned to a Cortex-X925 P-core (default CPU 5), with HTTP/SSE
  threads on Cluster-0 P-cores (5-9 via taskset / systemd CPUAffinity).
- Baked-in GB10 Pareto defaults: EXL3_HC_FOLD=1, EXL3_INT8_GEMV=0, EXL3_MOE_SHARED_COOP=0,
  EXL3_MOE_FUSED_DET=1, recurrent_cache_size=1024 MiB, triple EOS [154820, 154827, 154829].
"""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
import hashlib
import io
import json
import os
import queue
import re
import signal
import sys
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Set GB10-optimal ExLlamaV3 env vars BEFORE importing exllamav3 / torch.
os.environ.setdefault("EXL3_HC_FOLD", "1")
os.environ.setdefault("EXL3_HC_PREFILL_MR", "1")
os.environ.setdefault("EXL3_INT8_GEMV", "0")
os.environ.setdefault("EXL3_MOE_SHARED_COOP", "0")
os.environ.setdefault("EXL3_MOE_FUSED_DET", "1")
os.environ.setdefault("EXL3_RECURRENT_DEVICE_POOL", "1")

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_ARG_PAIR_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)
_VALID_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:/-]*$")

# Bounded LRU cache for multimodal image embeddings (enforces both item count and exact byte ceiling).
_IMG_EMB_CACHE: OrderedDict[str, tuple[Any, int]] = OrderedDict()
_IMG_EMB_CACHE_MAX_ITEMS = 128
_IMG_EMB_CACHE_MAX_BYTES = 256 * 1024 * 1024
_IMG_EMB_CACHE_BYTES = 0
_IMG_EMB_STATS = {"hits": 0, "misses": 0, "evictions": 0}

# Bounded LRU cache mapping generated tool_call id -> (name, canonical_args_json, raw_xml).
# Replaying exact raw XML on Turn N+1 preserves token-for-token KV + recurrent prefix cache hits.
_TOOL_CALL_RAW_CACHE: OrderedDict[str, tuple[str, str, str]] = OrderedDict()
_TOOL_CALL_RAW_CACHE_MAX = 4096


def _estimate_mme_bytes(mme: Any) -> int:
    total = 0
    for attr in ("embeddings", "deepstack_embeddings", "pos_embeds", "tensor"):
        t = getattr(mme, attr, None)
        if t is None:
            continue
        if hasattr(t, "numel") and hasattr(t, "element_size"):
            total += int(t.numel()) * int(t.element_size())
        elif isinstance(t, (list, tuple)):
            for sub in t:
                if hasattr(sub, "numel") and hasattr(sub, "element_size"):
                    total += int(sub.numel()) * int(sub.element_size())
    return max(total, 4096)


def _configure_image_cache(max_mb: int) -> None:
    global _IMG_EMB_CACHE_MAX_BYTES
    _IMG_EMB_CACHE_MAX_BYTES = max(16, int(max_mb)) * 1024 * 1024


def _image_cache_snapshot() -> dict[str, int]:
    return {
        "items": len(_IMG_EMB_CACHE),
        "max_items": _IMG_EMB_CACHE_MAX_ITEMS,
        "bytes": _IMG_EMB_CACHE_BYTES,
        "max_bytes": _IMG_EMB_CACHE_MAX_BYTES,
        **_IMG_EMB_STATS,
    }


def _get_cached_image_embedding(url: str, vision_model: Any, tokenizer: Any) -> Any:
    global _IMG_EMB_CACHE_BYTES
    key = hashlib.sha256(url.encode("utf-8", errors="ignore")).hexdigest()
    cached = _IMG_EMB_CACHE.get(key)
    if cached is not None:
        _IMG_EMB_CACHE.move_to_end(key)
        _IMG_EMB_STATS["hits"] += 1
        return cached[0]
    _IMG_EMB_STATS["misses"] += 1
    img = _load_pil_image(url)
    mme = vision_model.get_image_embeddings(tokenizer=tokenizer, image=img)
    nbytes = _estimate_mme_bytes(mme)
    _IMG_EMB_CACHE[key] = (mme, nbytes)
    _IMG_EMB_CACHE_BYTES += nbytes
    while len(_IMG_EMB_CACHE) > _IMG_EMB_CACHE_MAX_ITEMS or (
        len(_IMG_EMB_CACHE) > 1 and _IMG_EMB_CACHE_BYTES > _IMG_EMB_CACHE_MAX_BYTES
    ):
        _, (_, ev_bytes) = _IMG_EMB_CACHE.popitem(last=False)
        _IMG_EMB_CACHE_BYTES = max(0, _IMG_EMB_CACHE_BYTES - ev_bytes)
        _IMG_EMB_STATS["evictions"] += 1
    return mme


def _remember_raw_tool_call(call_id: str, name: str, args_json: str, raw_xml: str) -> None:
    _TOOL_CALL_RAW_CACHE[call_id] = (name, args_json, raw_xml)
    _TOOL_CALL_RAW_CACHE.move_to_end(call_id)
    while len(_TOOL_CALL_RAW_CACHE) > _TOOL_CALL_RAW_CACHE_MAX:
        _TOOL_CALL_RAW_CACHE.popitem(last=False)


def default_model_dir() -> str:
    env = os.environ.get("GLM53_EXL3_MODEL_DIR") or os.environ.get("MODEL_ROOT")
    if env:
        return env
    return str(Path.home() / "models/GLM-5.3-Flash-EXL3-91GB")


def _load_pil_image(url: str):
    from PIL import Image
    if url.startswith("data:"):
        _, b64 = url.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    if url.startswith("http://") or url.startswith("https://"):
        with urllib.request.urlopen(url, timeout=15) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGB")
    return Image.open(url).convert("RGB")


def _tool_def_to_json(tool: dict[str, Any]) -> str:
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    cleaned = {k: v for k, v in fn.items() if k not in ("defer_loading", "strict")}
    return json.dumps(cleaned, ensure_ascii=False)


def _canonical_args_json(raw_args: Any) -> tuple[dict[str, Any], str]:
    if isinstance(raw_args, str):
        try:
            args_obj = json.loads(raw_args) if raw_args.strip() else {}
        except Exception:
            args_obj = {}
    elif isinstance(raw_args, dict):
        args_obj = raw_args
    else:
        args_obj = {}
    if not isinstance(args_obj, dict):
        args_obj = {}
    return args_obj, json.dumps(args_obj, ensure_ascii=False)


def _format_assistant_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    out: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or "")
        args_obj, canon_json = _canonical_args_json(fn.get("arguments", {}))
        tc_id = tc.get("id")
        if isinstance(tc_id, str) and tc_id in _TOOL_CALL_RAW_CACHE:
            cached_name, cached_json, raw_xml = _TOOL_CALL_RAW_CACHE[tc_id]
            if cached_name == name and cached_json == canon_json:
                _TOOL_CALL_RAW_CACHE.move_to_end(tc_id)
                out.append(raw_xml)
                continue
        kv_parts: list[str] = []
        for k, v in args_obj.items():
            v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            kv_parts.append(f"<arg_key>{k}</arg_key><arg_value>{v_str}</arg_value>")
        out.append(f"<tool_call>{name}{''.join(kv_parts)}</tool_call>")
    return "".join(out)


def _extract_declared_tool_names(tools: list[dict[str, Any]] | None) -> set[str] | None:
    if not tools:
        return None
    names: set[str] = set()
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if isinstance(name, str) and name.strip():
            names.add(name.strip())
    return names or None


def parse_glm53_tool_calls(
    text: str,
    allowed_names: set[str] | None = None,
    record_raw: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract validated GLM-5.3 XML <tool_call> blocks into OpenAI tool_calls without mutating surrounding whitespace."""
    if "<tool_call>" not in text:
        return text, []
    tool_calls: list[dict[str, Any]] = []
    out_chunks: list[str] = []
    last_end = 0
    for m in _TOOL_CALL_RE.finditer(text):
        raw_block = m.group(0)
        inner = m.group(1).strip()
        first_arg = inner.find("<arg_key>")
        if first_arg == -1:
            fn_name = inner.strip()
            args_dict: dict[str, Any] = {}
        else:
            fn_name = inner[:first_arg].strip()
            args_dict = {}
            for am in _ARG_PAIR_RE.finditer(inner[first_arg:]):
                key = am.group(1).strip()
                raw_val = am.group(2).strip()
                try:
                    parsed = json.loads(raw_val)
                except Exception:
                    parsed = raw_val
                args_dict[key] = parsed
        valid_name = bool(fn_name and _VALID_TOOL_NAME_RE.match(fn_name))
        if valid_name and allowed_names is not None and fn_name not in allowed_names:
            valid_name = False
        if valid_name:
            out_chunks.append(text[last_end:m.start()])
            last_end = m.end()
            call_id = f"call_{uuid.uuid4().hex[:16]}"
            args_json = json.dumps(args_dict, ensure_ascii=False)
            if record_raw:
                _remember_raw_tool_call(call_id, fn_name, args_json, raw_block)
            tool_calls.append({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": args_json,
                },
            })
        else:
            # Preserve invalid/prose <tool_call> blocks verbatim in visible output instead of silently dropping them.
            out_chunks.append(text[last_end:m.end()])
            last_end = m.end()
    out_chunks.append(text[last_end:])
    return "".join(out_chunks), tool_calls


def format_glm53_chat(
    messages: list[dict[str, Any]],
    enable_thinking: bool = True,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    vision_model: Any = None,
    tokenizer: Any = None,
) -> tuple[str, list[Any]]:
    parts: list[str] = ["[gMASK]<sop>"]
    mm_embeddings: list[Any] = []

    if reasoning_effort in ("low", "medium", "high", "max"):
        parts.append(f"<|system|>Reasoning Effort: {reasoning_effort.capitalize()}")

    if tools:
        tool_lines = "\n".join(_tool_def_to_json(t) for t in tools if isinstance(t, dict))
        parts.append(
            "<|system|>\n# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            f"<tools>\n{tool_lines}\n</tools>\n\n"
            "For each function call, output the function name and arguments within the following XML format:\n"
            "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
            "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>"
        )

    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        role = str(msg.get("role") or "user")

        # Coalesce consecutive tool responses into one <|observation|> turn per GLM-5.3 chat_template.jinja
        # and align order to preceding assistant tool_calls IDs when unique IDs match (prefix-cache safe).
        if role == "tool":
            block_msgs: list[dict[str, Any]] = []
            block_start = i
            while i < n and str(messages[i].get("role") or "") == "tool":
                block_msgs.append(messages[i])
                i += 1
            if (
                len(block_msgs) > 1
                and block_start > 0
                and str(messages[block_start - 1].get("role") or "") == "assistant"
                and isinstance(messages[block_start - 1].get("tool_calls"), list)
            ):
                prev_ids = [
                    str(tc.get("id") or "")
                    for tc in messages[block_start - 1]["tool_calls"]
                    if isinstance(tc, dict)
                ]
                res_ids = [str(bm.get("tool_call_id") or bm.get("id") or "") for bm in block_msgs]
                if (
                    all(prev_ids)
                    and all(res_ids)
                    and len(set(prev_ids)) == len(prev_ids)
                    and len(set(res_ids)) == len(res_ids)
                    and set(res_ids).issubset(set(prev_ids))
                ):
                    order_map = {cid: idx for idx, cid in enumerate(prev_ids)}
                    block_msgs = sorted(block_msgs, key=lambda bm: order_map[str(bm.get("tool_call_id") or bm.get("id"))])
            obs_chunks: list[str] = []
            for bm in block_msgs:
                tcontent = bm.get("content", "")
                if isinstance(tcontent, list):
                    t_parts: list[str] = []
                    for it in tcontent:
                        if isinstance(it, str):
                            t_parts.append(it)
                        elif isinstance(it, dict):
                            itype = it.get("type")
                            if itype == "text":
                                t_parts.append(str(it.get("text", "")))
                            elif itype == "image_url":
                                if vision_model is None:
                                    raise ValueError("Vision is disabled (--no-vision) but tool result includes image_url")
                                img_obj = it.get("image_url")
                                url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj or "")
                                mme = _get_cached_image_embedding(url, vision_model, tokenizer)
                                mm_embeddings.append(mme)
                                t_parts.append(f"<|begin_of_image|>{mme.text_alias}<|end_of_image|>")
                    tcontent = "".join(t_parts)
                obs_chunks.append(f"<tool_response>{tcontent}</tool_response>")
            parts.append(f"<|observation|>{''.join(obs_chunks)}")
            continue

        content = msg.get("content", "")
        text_chunks: list[str] = []
        if isinstance(content, list):
            for item in content:
                if isinstance(item, str):
                    text_chunks.append(item)
                elif isinstance(item, dict):
                    itype = item.get("type")
                    if itype == "text":
                        text_chunks.append(str(item.get("text", "")))
                    elif itype == "image_url":
                        if vision_model is None:
                            raise ValueError("Vision is disabled (--no-vision) but request includes image_url")
                        img_obj = item.get("image_url")
                        url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj or "")
                        mme = _get_cached_image_embedding(url, vision_model, tokenizer)
                        mm_embeddings.append(mme)
                        text_chunks.append(f"<|begin_of_image|>{mme.text_alias}<|end_of_image|>")
        elif content is not None:
            text_chunks.append(str(content))

        body_txt = "".join(text_chunks)
        if role == "assistant":
            rc = msg.get("reasoning_content")
            if rc is None:
                rc = msg.get("reasoning")
            if rc is None and "</think>" in body_txt:
                # Match official GLM-5.3 chat_template.jinja when clients embed <think>...</think> in content.
                think_prefix, rest = body_txt.split("</think>", 1)
                rc_str = think_prefix.split("<think>")[-1]
                body_txt = rest
            else:
                rc_str = str(rc) if rc else ""
            tcs = msg.get("tool_calls")
            asst_parts: list[str] = [f"<think>{rc_str}</think>"]
            if body_txt:
                asst_parts.append(body_txt)
            if isinstance(tcs, list) and tcs:
                asst_parts.append(_format_assistant_tool_calls(tcs))
            parts.append(f"<|assistant|>{''.join(asst_parts)}")
        elif role in ("system", "developer"):
            parts.append(f"<|system|>{body_txt}")
        elif role == "user":
            parts.append(f"<|user|>{body_txt}")
        else:
            parts.append(f"<|{role}|>\n{body_txt}")
        i += 1

    if enable_thinking:
        parts.append("<|assistant|><think>")
    else:
        parts.append("<|assistant|><think></think>")
    return "".join(parts), mm_embeddings


class ThinkSplitter:
    """Incrementally splits streamed assistant text into (reasoning_content, content)."""

    def __init__(self, start_in_think: bool = True) -> None:
        self.in_think = start_in_think
        self.buf = ""

    def feed(self, text: str) -> tuple[str, str]:
        if not text:
            return "", ""
        if not self.in_think:
            return "", text
        self.buf += text
        end_tag = "</think>"
        idx = self.buf.find(end_tag)
        if idx != -1:
            think_part = self.buf[:idx]
            rest = self.buf[idx + len(end_tag):]
            self.buf = ""
            self.in_think = False
            return think_part, rest
        keep = len(end_tag) - 1
        if len(self.buf) > keep:
            emit = self.buf[:-keep]
            self.buf = self.buf[-keep:]
            return emit, ""
        return "", ""

    def flush(self) -> tuple[str, str]:
        if not self.buf:
            return "", ""
        rem = self.buf
        self.buf = ""
        return (rem, "") if self.in_think else ("", rem)


class ToolStreamFilter:
    """Holds back <tool_call>...</tool_call> XML during SSE streaming and emits validated OpenAI tool_calls.

    Invariants:
    - Chunk-boundary invariance: for any text S and any partition S = c_1 + ... + c_m,
      feeding c_1..c_m then flush() yields the exact same (visible_text, tool_calls) as feeding S once.
    - Non-swallowing: invalid or non-matching <tool_call> blocks are emitted back as visible text,
      and an inner <tool_call> before </tool_call> flushes the unclosed outer prefix as visible text.
    """

    OPEN = "<tool_call>"
    CLOSE = "</tool_call>"

    def __init__(self, enabled: bool, allowed_names: set[str] | None = None) -> None:
        self.enabled = enabled
        self.allowed_names = allowed_names
        self.in_tc = False
        self.buf = ""
        self.next_index = 0

    def feed(self, text: str) -> tuple[str, list[dict[str, Any]]]:
        if not text:
            return "", []
        if not self.enabled:
            return text, []
        self.buf += text
        visible_out: list[str] = []
        calls_out: list[dict[str, Any]] = []
        while self.buf:
            if not self.in_tc:
                idx = self.buf.find(self.OPEN)
                if idx != -1:
                    if idx > 0:
                        visible_out.append(self.buf[:idx])
                    self.buf = self.buf[idx:]
                    self.in_tc = True
                    continue
                keep = min(len(self.buf), len(self.OPEN) - 1)
                safe = len(self.buf) - keep
                if safe > 0:
                    visible_out.append(self.buf[:safe])
                    self.buf = self.buf[safe:]
                break
            else:
                end_idx = self.buf.find(self.CLOSE)
                # Guard against an unclosed earlier <tool_call> swallowing a real later <tool_call>.
                nested_idx = self.buf.find(self.OPEN, len(self.OPEN))
                if nested_idx != -1 and (end_idx == -1 or nested_idx < end_idx):
                    visible_out.append(self.buf[:nested_idx])
                    self.buf = self.buf[nested_idx:]
                    continue
                if end_idx != -1:
                    block = self.buf[: end_idx + len(self.CLOSE)]
                    self.buf = self.buf[end_idx + len(self.CLOSE):]
                    self.in_tc = False
                    rem_vis, parsed = parse_glm53_tool_calls(block, allowed_names=self.allowed_names)
                    if rem_vis:
                        visible_out.append(rem_vis)
                    for tc in parsed:
                        tc["index"] = self.next_index
                        self.next_index += 1
                        calls_out.append(tc)
                    continue
                break
        return "".join(visible_out), calls_out

    def flush(self) -> tuple[str, list[dict[str, Any]]]:
        if not self.buf:
            return "", []
        rem = self.buf
        self.buf = ""
        if self.in_tc:
            self.in_tc = False
            # Only recover a truncated tool call at EOF if it passes strict tool name validation
            # and either has structured <arg_key> or matches a declared tool name cleanly.
            inner = rem[len(self.OPEN):].strip()
            if inner:
                first_arg = inner.find("<arg_key>")
                cand_name = inner[:first_arg].strip() if first_arg != -1 else inner
                can_recover = bool(_VALID_TOOL_NAME_RE.match(cand_name)) and (
                    (self.allowed_names is not None and cand_name in self.allowed_names)
                    or (self.allowed_names is None and first_arg != -1)
                )
                if can_recover:
                    rem_vis, parsed = parse_glm53_tool_calls(rem + self.CLOSE, allowed_names=self.allowed_names)
                    if parsed:
                        for tc in parsed:
                            tc["index"] = self.next_index
                            self.next_index += 1
                        return rem_vis, parsed
        return rem, []


def load_eos_ids(model_dir: str, tok: Any) -> list[int]:
    ids: set[int] = set()
    gcfg = Path(model_dir) / "generation_config.json"
    if gcfg.exists():
        raw = json.loads(gcfg.read_text(encoding="utf-8")).get("eos_token_id")
        if isinstance(raw, list):
            ids.update(int(x) for x in raw)
        elif isinstance(raw, int):
            ids.add(raw)
    if getattr(tok, "eos_token_id", None) is not None:
        ids.add(int(tok.eos_token_id))
    return sorted(ids)


class Exl3Engine:
    """Single-threaded pinned ExLlamaV3 Generator worker serving concurrent HTTP requests."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.model_id = args.served_model_name
        self.req_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self.cancel_queue: queue.Queue[Any] = queue.Queue()
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.load_error: Exception | None = None
        self.stats: dict[str, Any] = {}
        self.telemetry_lock = threading.Lock()
        self.telemetry: dict[str, int] = {
            "requests_completed": 0,
            "total_prompt_tokens": 0,
            "total_cached_tokens": 0,
            "total_completion_tokens": 0,
        }
        self.worker = threading.Thread(target=self._run_loop, name="exl3-decode", daemon=True)

    def start(self) -> None:
        self.worker.start()
        self.ready_event.wait()
        if self.load_error is not None:
            raise self.load_error

    def shutdown(self) -> None:
        self.stop_event.set()
        self.worker.join(timeout=5.0)

    def submit(self, req: dict[str, Any]) -> queue.Queue[dict[str, Any]]:
        out_q: queue.Queue[dict[str, Any]] = queue.Queue()
        req["out_q"] = out_q
        self.req_queue.put(req)
        return out_q

    def cancel(self, job_ref: list[Any]) -> None:
        self.cancel_queue.put(job_ref)

    def _run_loop(self) -> None:
        try:
            if self.args.decode_cpu >= 0 and hasattr(os, "sched_setaffinity"):
                try:
                    os.sched_setaffinity(0, {self.args.decode_cpu})
                except OSError as exc:
                    print(f"[warn] sched_setaffinity({self.args.decode_cpu}) failed: {exc}", file=sys.stderr, flush=True)

            import torch
            from exllamav3 import Cache, Config, Model, Tokenizer
            from exllamav3.generator import Generator, Job
            from exllamav3.generator.sampler import ComboSampler, ArgmaxSampler

            t0 = time.perf_counter()
            _configure_image_cache(self.args.image_cache_mb)
            config = Config.from_directory(self.args.model)
            model = Model.from_config(config, component="text")
            # Invariant S-6: recurrent cache max_history MUST be >= max(draft_tokens, hybrid_draft_tokens).
            max_draft_window = max(self.args.draft_tokens, self.args.hybrid_draft_tokens, self.args.adaptive_hybrid_tokens)
            max_history = max(self.args.max_history, max_draft_window + 2)
            # Ensure draft_max_rows never silently clips single-sequence hybrid verification.
            eff_draft_max_rows = self.args.draft_max_rows
            if eff_draft_max_rows > 0 and max_draft_window > 0:
                eff_draft_max_rows = max(eff_draft_max_rows, max_draft_window + 1)
            cache = Cache(
                model,
                max_num_tokens=self.args.max_num_tokens,
                max_batch_size=self.args.max_batch_size,
                max_history=max_history,
            )
            model.load(progressbar=False)
            tok = Tokenizer.from_config(config)
            eos_ids = load_eos_ids(self.args.model, tok)

            mtp = None
            mcache = None
            if self.args.draft_tokens > 0:
                mtp = Model.from_config(config, component="mtp")
                mcache = Cache(
                    mtp,
                    max_num_tokens=self.args.max_num_tokens,
                    max_batch_size=self.args.max_batch_size,
                    max_history=max_history,
                )
                mtp.load(progressbar=False)

            vision = None
            if not self.args.no_vision:
                vision = Model.from_config(config, component="vision")
                vision.load(progressbar=False)

            gen = Generator(
                model=model,
                cache=cache,
                tokenizer=tok,
                max_batch_size=self.args.max_batch_size,
                max_chunk_size=self.args.max_chunk_size,
                draft_model=mtp,
                draft_cache=mcache,
                num_draft_tokens=self.args.draft_tokens if mtp is not None else None,
                hybrid_draft_tokens=self.args.hybrid_draft_tokens if self.args.hybrid_draft_tokens > 0 else 0,
                adaptive_hybrid_tokens=self.args.adaptive_hybrid_tokens,
                dynamic_draft_tokens=self.args.dynamic_draft,
                draft_confidence=self.args.draft_confidence,
                draft_max_rows=eff_draft_max_rows if mtp is not None else 0,
                sparse_draft_head=self.args.sparse_draft_head if mtp is not None else 0,
                recurrent_cache_size=int(self.args.recurrent_cache_mb) * 1024 * 1024,
                record_draft_stats=False,
                show_embeddings=False,
            )

            # Warmup CUDA graphs
            warm_txt, _ = format_glm53_chat([{"role": "user", "content": "Say OK."}], enable_thinking=False)
            warm_ids = tok.encode(warm_txt, encode_special_tokens=True)
            warm_job = Job(input_ids=warm_ids, max_new_tokens=16, sampler=ArgmaxSampler(), stop_conditions=eos_ids)
            gen.enqueue(warm_job)
            while gen.num_remaining_jobs():
                gen.iterate()
            torch.cuda.synchronize()

            load_s = round(time.perf_counter() - t0, 2)
            alloc_gib = round(torch.cuda.memory_allocated() / (1024**3), 3)
            res_gib = round(torch.cuda.memory_reserved() / (1024**3), 3)
            self.stats = {
                "model_id": self.model_id,
                "load_s": load_s,
                "cuda_alloc_gib": alloc_gib,
                "cuda_reserved_gib": res_gib,
                "vision_enabled": vision is not None,
                "tool_calling_enabled": True,
                "eos_ids": eos_ids,
                "max_batch_size": self.args.max_batch_size,
                "max_num_tokens": self.args.max_num_tokens,
                "draft_tokens": self.args.draft_tokens,
                "hybrid_draft_tokens": self.args.hybrid_draft_tokens,
                "max_history": max_history,
                "adaptive_hybrid_tokens": self.args.adaptive_hybrid_tokens,
                "max_chunk_size": self.args.max_chunk_size,
                "dynamic_draft": self.args.dynamic_draft,
                "draft_confidence": self.args.draft_confidence,
                "draft_max_rows": eff_draft_max_rows,
                "sparse_draft_head": self.args.sparse_draft_head,
                "recurrent_cache_mb": self.args.recurrent_cache_mb,
                "image_cache_mb": self.args.image_cache_mb,
                "decode_cpu": self.args.decode_cpu,
                "env": {
                    "EXL3_HC_PREFILL_MR": os.environ.get("EXL3_HC_PREFILL_MR"),
                    "EXL3_HC_FOLD": os.environ.get("EXL3_HC_FOLD"),
                    "EXL3_INT8_GEMV": os.environ.get("EXL3_INT8_GEMV"),
                    "EXL3_MOE_SHARED_COOP": os.environ.get("EXL3_MOE_SHARED_COOP"),
                    "EXL3_MOE_FUSED_DET": os.environ.get("EXL3_MOE_FUSED_DET"),
                    "EXL3_RECURRENT_DEVICE_POOL": os.environ.get("EXL3_RECURRENT_DEVICE_POOL"),
                },
            }
            print(
                f"[ready] {self.model_id} loaded in {load_s}s | alloc={alloc_gib} GiB | "
                f"ctx={self.args.max_num_tokens} | vision={vision is not None} | tools=True | k={self.args.draft_tokens} | "
                f"hyb={self.args.hybrid_draft_tokens} | sh={self.args.sparse_draft_head} | decode_cpu={self.args.decode_cpu}",
                flush=True,
            )
            self.ready_event.set()
        except Exception as exc:
            self.load_error = exc
            self.ready_event.set()
            return

        active: dict[Any, dict[str, Any]] = {}
        try:
            while not self.stop_event.is_set():
                while True:
                    try:
                        jref = self.cancel_queue.get_nowait()
                    except queue.Empty:
                        break
                    job = jref[0] if jref else None
                    if job is not None and job in active:
                        try:
                            gen.cancel(job)
                        except Exception:
                            pass
                        active.pop(job, None)

                while True:
                    try:
                        req = (
                            self.req_queue.get(timeout=0.02)
                            if not active
                            else self.req_queue.get_nowait()
                        )
                    except queue.Empty:
                        break
                    try:
                        has_tools = bool(req.get("tools"))
                        prompt_text, mm_embs = format_glm53_chat(
                            req["messages"],
                            enable_thinking=req["enable_thinking"],
                            tools=req.get("tools"),
                            reasoning_effort=req.get("reasoning_effort"),
                            vision_model=vision,
                            tokenizer=tok,
                        )
                        input_ids = tok.encode(
                            prompt_text,
                            encode_special_tokens=True,
                            embeddings=mm_embs if mm_embs else None,
                        )
                        prompt_tokens = int(input_ids.shape[-1])
                        # Invariant S-7: prevent KV pool overflow and clamp max_new_tokens cleanly.
                        if prompt_tokens >= self.args.max_num_tokens:
                            raise ValueError(
                                f"prompt_tokens ({prompt_tokens}) exceeds max_num_tokens ({self.args.max_num_tokens})"
                            )
                        req_max_new = max(1, int(req.get("max_tokens", 1024)))
                        clamped_max_new = min(req_max_new, self.args.max_num_tokens - prompt_tokens)
                        allowed_tool_names = _extract_declared_tool_names(req.get("tools"))
                        temp = float(req.get("temperature", 1.0))
                        top_k = int(req.get("top_k", 0) or 0)
                        top_p = float(req.get("top_p", 0.95))
                        rep_p = float(req.get("repetition_penalty", 1.0) or 1.0)
                        pres_p = float(req.get("presence_penalty", 0.0) or 0.0)
                        freq_p = float(req.get("frequency_penalty", 0.0) or 0.0)
                        if temp <= 0.0 or top_k == 1:
                            sampler = ArgmaxSampler()
                        else:
                            sampler = ComboSampler(
                                temperature=temp,
                                top_p=top_p,
                                top_k=top_k,
                                rep_p=rep_p,
                                pres_p=pres_p,
                                freq_p=freq_p,
                            )

                        stop_conds: list[Any] = list(eos_ids)
                        extra_stop = req.get("stop")
                        if isinstance(extra_stop, str) and extra_stop:
                            stop_conds.append(extra_stop)
                        elif isinstance(extra_stop, list):
                            stop_conds.extend(s for s in extra_stop if isinstance(s, str) and s)

                        job = Job(
                            input_ids=input_ids,
                            max_new_tokens=clamped_max_new,
                            sampler=sampler,
                            stop_conditions=stop_conds,
                            embeddings=mm_embs,
                        )
                        req["job_ref"][0] = job
                        gen.enqueue(job)
                        active[job] = {
                            "out_q": req["out_q"],
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": 0,
                            "splitter": ThinkSplitter(start_in_think=req["enable_thinking"]),
                            "tool_filter": ToolStreamFilter(enabled=has_tools, allowed_names=allowed_tool_names),
                            "had_tool_calls": False,
                        }
                        req["out_q"].put({"type": "meta", "prompt_tokens": prompt_tokens})
                    except Exception as exc:
                        req["out_q"].put({"type": "error", "error": str(exc)})
                        req["out_q"].put({"type": "done", "finish_reason": "error"})

                if not active:
                    continue

                for r in gen.iterate():
                    job = r.get("job")
                    state = active.get(job)
                    if state is None:
                        continue
                    if r.get("stage") == "streaming":
                        tok_ids = r.get("token_ids")
                        if tok_ids is not None:
                            state["completion_tokens"] += int(tok_ids.numel())
                        text = r.get("text") or ""
                        if text:
                            r_txt, c_raw = state["splitter"].feed(text)
                            c_txt, tcs = state["tool_filter"].feed(c_raw)
                            if tcs:
                                state["had_tool_calls"] = True
                            if r_txt or c_txt or tcs:
                                state["out_q"].put({
                                    "type": "delta",
                                    "reasoning_content": r_txt,
                                    "content": c_txt,
                                    "tool_calls": tcs,
                                    "prompt_tokens": state["prompt_tokens"],
                                    "completion_tokens": state["completion_tokens"],
                                })
                        if r.get("eos"):
                            r_rem, c_raw_rem = state["splitter"].flush()
                            c1, tcs1 = state["tool_filter"].feed(c_raw_rem)
                            c2, tcs2 = state["tool_filter"].flush()
                            c_rem = c1 + c2
                            tcs_rem = tcs1 + tcs2
                            if tcs_rem:
                                state["had_tool_calls"] = True
                            if r_rem or c_rem or tcs_rem:
                                state["out_q"].put({
                                    "type": "delta",
                                    "reasoning_content": r_rem,
                                    "content": c_rem,
                                    "tool_calls": tcs_rem,
                                    "prompt_tokens": state["prompt_tokens"],
                                    "completion_tokens": state["completion_tokens"],
                                })
                            reason = r.get("eos_reason") or "stop"
                            if state["had_tool_calls"]:
                                finish = "tool_calls"
                            elif "max" in str(reason).lower():
                                finish = "length"
                            else:
                                finish = "stop"
                            cached_toks = min(
                                state["prompt_tokens"],
                                max(0, int(r.get("cached_tokens") or 0)),
                            )
                            with self.telemetry_lock:
                                self.telemetry["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
                                self.telemetry["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
                                self.telemetry["hybrid_rounds"] = gen.hybrid_rounds
                                self.telemetry["requests_completed"] += 1
                                self.telemetry["total_prompt_tokens"] += state["prompt_tokens"]
                                self.telemetry["total_cached_tokens"] += cached_toks
                                self.telemetry["total_completion_tokens"] += state["completion_tokens"]
                            state["out_q"].put({
                                "type": "done",
                                "finish_reason": finish,
                                "prompt_tokens": state["prompt_tokens"],
                                "cached_tokens": cached_toks,
                                "completion_tokens": state["completion_tokens"],
                            })
                            active.pop(job, None)
        finally:
            try:
                gen.close()
            except Exception:
                pass


def make_handler(engine: Exl3Engine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/healthz"):
                with engine.telemetry_lock:
                    tel = dict(engine.telemetry)
                hit_pct = round(
                    100.0 * tel["total_cached_tokens"] / tel["total_prompt_tokens"], 2
                ) if tel["total_prompt_tokens"] > 0 else 0.0
                self._send_json(200, {
                    "status": "ok",
                    **engine.stats,
                    "telemetry": {
                        **tel,
                        "prefix_cache_hit_pct": hit_pct,
                        "tool_call_raw_cache_entries": len(_TOOL_CALL_RAW_CACHE),
                        "image_cache": _image_cache_snapshot(),
                    },
                })
            elif path == "/v1/models":
                aliases = [a for a in ("glm-5.3-flash", "glm-5.3-flash-exl3", "glm53") if a != engine.model_id]
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": engine.model_id,
                        "aliases": aliases,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "local",
                        "max_model_len": engine.args.max_num_tokens,
                    }],
                })
            else:
                self._send_json(404, {"error": f"not found: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": f"not found: {path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > 800 * 1024 * 1024:
                    self._send_json(413, {"error": f"request body too large or invalid Content-Length: {length}"})
                    return
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid JSON body: {exc}"})
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": "messages must be a non-empty list"})
                return

            stream = bool(body.get("stream", False))
            max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 1024)
            chat_kw = body.get("chat_template_kwargs") or {}
            thinking_obj = body.get("thinking")
            raw_effort = chat_kw.get("reasoning_effort")
            if raw_effort is None:
                raw_effort = body.get("reasoning_effort")
            reasoning_effort = None
            enable_thinking = bool(chat_kw.get("enable_thinking", body.get("enable_thinking", True)))
            if isinstance(thinking_obj, dict) and str(thinking_obj.get("type", "")).lower() in ("disabled", "off", "none"):
                enable_thinking = False
            if isinstance(raw_effort, bool):
                enable_thinking = raw_effort
            elif isinstance(raw_effort, str) and raw_effort.strip():
                eff = raw_effort.strip().lower()
                if eff in ("off", "none", "disabled", "false"):
                    enable_thinking = False
                elif eff in ("xhigh", "max"):
                    reasoning_effort = "max"
                    enable_thinking = True
                elif eff in ("low", "medium", "high"):
                    reasoning_effort = eff
                    enable_thinking = True
            tools = body.get("tools")
            if body.get("tool_choice") == "none":
                tools = None
            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            job_ref: list[Any] = [None]
            raw_temp = body.get("temperature")
            temp_val = 1.0 if raw_temp is None else float(raw_temp)
            raw_top_p = body.get("top_p")
            top_p_val = 0.95 if raw_top_p is None else float(raw_top_p)
            out_q = engine.submit({
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temp_val,
                "top_p": top_p_val,
                "top_k": int(body.get("top_k", 0) or 0),
                "repetition_penalty": float(body.get("repetition_penalty", 1.0) or 1.0),
                "presence_penalty": float(body.get("presence_penalty", 0.0) or 0.0),
                "frequency_penalty": float(body.get("frequency_penalty", 0.0) or 0.0),
                "stop": body.get("stop"),
                "enable_thinking": enable_thinking,
                "tools": tools if isinstance(tools, list) and tools else None,
                "reasoning_effort": reasoning_effort,
                "job_ref": job_ref,
            })

            def _make_usage(prompt_t: int, comp_t: int, cached_t: int) -> dict[str, Any]:
                cached_t = min(prompt_t, max(0, int(cached_t)))
                return {
                    "prompt_tokens": prompt_t,
                    "completion_tokens": comp_t,
                    "total_tokens": prompt_t + comp_t,
                    "prompt_tokens_details": {"cached_tokens": cached_t},
                    "prompt_cache_hit_tokens": cached_t,
                    "prompt_cache_miss_tokens": max(0, prompt_t - cached_t),
                }

            if not stream:
                r_parts: list[str] = []
                c_parts: list[str] = []
                tc_list: list[dict[str, Any]] = []
                p_toks = 0
                c_toks = 0
                cached_toks = 0
                finish = "stop"
                while True:
                    ev = out_q.get()
                    etype = ev["type"]
                    if etype == "meta":
                        p_toks = ev["prompt_tokens"]
                    elif etype == "error":
                        self._send_json(500, {"error": ev["error"]})
                        return
                    elif etype == "delta":
                        if ev.get("reasoning_content"):
                            r_parts.append(ev["reasoning_content"])
                        if ev.get("content"):
                            c_parts.append(ev["content"])
                        if ev.get("tool_calls"):
                            for tc in ev["tool_calls"]:
                                tc_clean = {k: v for k, v in tc.items() if k != "index"}
                                tc_list.append(tc_clean)
                        c_toks = ev["completion_tokens"]
                    elif etype == "done":
                        finish = ev.get("finish_reason", "stop")
                        c_toks = ev.get("completion_tokens", c_toks)
                        cached_toks = int(ev.get("cached_tokens", 0) or 0)
                        break
                content_str = "".join(c_parts)
                msg_out: dict[str, Any] = {
                    "role": "assistant",
                    "content": content_str if content_str or not tc_list else None,
                }
                if r_parts:
                    msg_out["reasoning_content"] = "".join(r_parts)
                if tc_list:
                    msg_out["tool_calls"] = tc_list
                self._send_json(200, {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": engine.model_id,
                    "choices": [{"index": 0, "message": msg_out, "finish_reason": finish}],
                    "usage": _make_usage(p_toks, c_toks, cached_toks),
                })
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.close_connection = True

            def write_sse(payload: str) -> None:
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()

            try:
                p_toks = 0
                c_toks = 0
                sent_role = False
                while True:
                    try:
                        ev = out_q.get(timeout=15.0)
                    except queue.Empty:
                        # Keep SSE stream alive through Tailscale Funnel / Node fetch during long prefills.
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        continue
                    etype = ev["type"]
                    if etype == "meta":
                        p_toks = ev["prompt_tokens"]
                    elif etype == "error":
                        write_sse(json.dumps({"error": ev["error"]}))
                        write_sse("[DONE]")
                        return
                    elif etype == "delta":
                        delta: dict[str, Any] = {}
                        if not sent_role:
                            delta["role"] = "assistant"
                            sent_role = True
                        if ev.get("reasoning_content"):
                            delta["reasoning_content"] = ev["reasoning_content"]
                        if ev.get("content"):
                            delta["content"] = ev["content"]
                        if ev.get("tool_calls"):
                            delta["tool_calls"] = ev["tool_calls"]
                        c_toks = ev["completion_tokens"]
                        write_sse(json.dumps({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.model_id,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }))
                    elif etype == "done":
                        c_toks = ev.get("completion_tokens", c_toks)
                        cached_toks = int(ev.get("cached_tokens", 0) or 0)
                        write_sse(json.dumps({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": ev.get("finish_reason", "stop")}],
                            "usage": _make_usage(p_toks, c_toks, cached_toks),
                        }))
                        write_sse("[DONE]")
                        return
            except (BrokenPipeError, ConnectionResetError):
                engine.cancel(job_ref)

    return Handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="GLM-5.3-Flash EXL3 Spark OpenAI SSE + Vision + Tools server")
    ap.add_argument("--model", default=default_model_dir(), help="Local EXL3 model directory")
    ap.add_argument("--served-model-name", default="glm-5.3-flash-exl3")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-num-tokens", type=int, default=36864, help="FP16 MLA KV pool tokens (36864 ~= 485 MiB; 393216 ~= 7.5 GiB)")
    ap.add_argument("--max-batch-size", type=int, default=4)
    ap.add_argument("--max-chunk-size", type=int, default=8192, help="Maximum prefill chunk size")
    ap.add_argument("--max-history", type=int, default=16)
    ap.add_argument("--draft-tokens", type=int, default=3, help="MTP draft depth (0 disables MTP)")
    ap.add_argument("--hybrid-draft-tokens", type=int, default=4, help="Suffix-automaton (BC_SAM) hybrid draft horizon (0 disables)")
    ap.add_argument("--adaptive-hybrid-tokens", type=int, default=None, help="Single-job MTP extension ceiling (5..15, 0 disables)")
    ap.add_argument("--dynamic-draft", action=argparse.BooleanOptionalAction, default=True, help="Confidence-gated dynamic MTP truncation (default: enabled)")
    ap.add_argument("--draft-confidence", type=float, default=0.40)
    ap.add_argument("--draft-max-rows", type=int, default=16, help="Batch-aware MTP/hybrid row ceiling")
    ap.add_argument("--sparse-draft-head", type=int, default=2048, help="L2-resident dynamic sparse draft LM head columns (2048 = 16.8 MiB < 24 MiB GB10 L2)")
    ap.add_argument("--recurrent-cache-mb", type=int, default=1024, help="Unified-memory recurrent state checkpoint budget (MiB)")
    ap.add_argument("--image-cache-mb", type=int, default=256, help="Bounded multimodal image embedding LRU cache (MiB)")
    ap.add_argument("--decode-cpu", type=int, default=5, help="Cortex-X925 P-core for GPU decode thread (-1 disables)")
    ap.add_argument("--no-vision", action="store_true", help="Disable vision tower to reclaim ~1 GiB RAM")
    ap.add_argument("--check", action="store_true", help="Validate checkpoint config and exit without loading")
    args = ap.parse_args(argv)
    eligible = 1 <= args.draft_tokens <= 3 and args.hybrid_draft_tokens == 4
    if args.adaptive_hybrid_tokens is None:
        args.adaptive_hybrid_tokens = 15 if eligible else 0
    if args.adaptive_hybrid_tokens and (not eligible or not 5 <= args.adaptive_hybrid_tokens <= 15):
        ap.error("adaptive hybrid requires k=1..3, H=4 and a ceiling of 5..15")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_dir = Path(args.model)
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        print(f"error: missing {cfg_path}", file=sys.stderr)
        return 1
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    qc = cfg.get("quantization_config") or {}
    summary = {
        "model": str(model_dir),
        "quant_method": qc.get("quant_method"),
        "codebook": qc.get("codebook"),
        "bits": qc.get("bits"),
        "bpw": qc.get("bpw"),
        "layer_bits": len(qc.get("layer_bits") or {}),
        "max_num_tokens": args.max_num_tokens,
        "draft_tokens": args.draft_tokens,
        "hybrid_draft_tokens": args.hybrid_draft_tokens,
        "adaptive_hybrid_tokens": args.adaptive_hybrid_tokens,
        "max_chunk_size": args.max_chunk_size,
        "sparse_draft_head": args.sparse_draft_head,
        "vision": not args.no_vision,
        "tools": True,
        "recurrent_cache_mb": args.recurrent_cache_mb,
        "image_cache_mb": args.image_cache_mb,
        "decode_cpu": args.decode_cpu,
        "env": {
            "EXL3_HC_FOLD": os.environ.get("EXL3_HC_FOLD"),
            "EXL3_INT8_GEMV": os.environ.get("EXL3_INT8_GEMV"),
            "EXL3_MOE_SHARED_COOP": os.environ.get("EXL3_MOE_SHARED_COOP"),
            "EXL3_MOE_FUSED_DET": os.environ.get("EXL3_MOE_FUSED_DET"),
            "EXL3_HC_PREFILL_MR": os.environ.get("EXL3_HC_PREFILL_MR"),
        },
    }
    if args.check:
        print(json.dumps(summary, indent=2))
        return 0

    engine = Exl3Engine(args)
    engine.start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))

    def _sig(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    print(f"[listen] http://{args.host}:{args.port} (model={args.served_model_name})", flush=True)
    try:
        server.serve_forever()
    finally:
        engine.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
