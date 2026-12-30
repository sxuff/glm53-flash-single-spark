#!/usr/bin/env python3
"""Real-layer GB10 GPU parity & VRAM verification for lossless TP4 -> TP1 TrellisMX + inline CSF."""
from __future__ import annotations

import gc
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch

from b12x.moe._shared.p8.options import (
    GLM53_PER_EXPERT_SERVING_OPTIONS,
    GLM53_PER_EXPERT_TP1_SERVING_OPTIONS,
)
from b12x.moe._shared.p8.tp2_merge import merge_tp4_quad_to_tp1
from b12x.moe._shared.p8.p8_native_kernel import compile_p8_programs
from b12x.moe.fused_moe.trellismx_p8_runtime import P8NativeTPMoE, P8TensorSource


def run_p8(rt: P8NativeTPMoE, x: torch.Tensor, w: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    m = int(x.shape[0])
    programs = compile_p8_programs(rt.launch_spec(), m, x.device.index or 0)
    rt.install_compiled_programs(programs, m)
    specs = rt.scratch_specs(x.device, m)
    nbytes = max((int(s.nbytes) for s in specs), default=4096)
    scratch = torch.empty((nbytes,), dtype=torch.uint8, device=x.device)
    out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=x.device)
    y = rt(x, w, ids, out, scratch=scratch)
    torch.cuda.synchronize(x.device)
    return y.float().cpu()

MODEL_DIR = Path("/home/sxuf/models/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC")
LAYER = 3
NUM_EXPERTS = 288
HIDDEN = 4096
TOP_K = 8
SWIGLU_LIMIT = 10.0

_NP_DTYPES = {"I16": np.int16, "U16": np.uint16, "U8": np.uint8, "U32": np.uint32, "F16": np.float16}


def load_sidecar_cpu(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    raw = path.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    meta = dict(header.pop("__metadata__", {}))
    base = 8 + hdr_len
    tensors: dict[str, torch.Tensor] = {}
    for name, info in header.items():
        dt = _NP_DTYPES[info["dtype"]]
        s0, s1 = info["data_offsets"]
        arr = np.frombuffer(raw, dtype=np.dtype(dt).newbyteorder("<"), offset=base + s0, count=(s1 - s0) // np.dtype(dt).itemsize)
        arr = np.array(arr, copy=True).reshape(info["shape"])
        tensors[name] = torch.from_numpy(arr)
    return tensors, meta


def make_inputs(m: int, device: torch.device, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((m, HIDDEN), generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=torch.bfloat16)
    logits = torch.randn((m, NUM_EXPERTS), generator=g, dtype=torch.float32)
    vals, idx = torch.topk(logits, TOP_K, dim=-1)
    weights = torch.softmax(vals, dim=-1).to(device=device, dtype=torch.float32)
    topk_ids = idx.to(device=device, dtype=torch.int32)
    return x, topk_ids, weights


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    print(f"Device: {torch.cuda.get_device_name(device)} cap={torch.cuda.get_device_capability(device)}", flush=True)

    paths = [MODEL_DIR / f"sidecars/p8-layer-{LAYER:03d}-tp4-rank-{r}.safetensors" for r in range(4)]
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Sidecar not ready yet: {p}")

    tensors_list = []
    metas_list = []
    t0 = time.monotonic()
    for r, p in enumerate(paths):
        t_r, m_r = load_sidecar_cpu(p)
        tensors_list.append(t_r)
        metas_list.append(m_r)
        print(f"Loaded rank {r}: {p.name} ({p.stat().st_size / (1<<20):.1f} MiB, scale_storage={m_r.get('scale_storage')})", flush=True)
    print(f"CPU load 4 sidecars: {time.monotonic() - t0:.2f}s", flush=True)

    test_ms = [1, 4, 8, 16, 64, 512]
    inputs_cpu = {m: make_inputs(m, torch.device("cpu"), seed=1000 + m) for m in test_ms}

    # 1. Exact TP4 AllReduce reference (sum of 4 TP4 ranks)
    ref_outputs: dict[int, torch.Tensor] = {m: torch.zeros((m, HIDDEN), dtype=torch.float32) for m in test_ms}
    for r in range(4):
        gc.collect()
        torch.cuda.empty_cache()
        b0 = torch.cuda.memory_allocated(device)
        rt = P8NativeTPMoE(
            P8TensorSource(tensors_list[r], metas_list[r]),
            device=device,
            tp_rank=r,
            world_size=4,
            layer=LAYER,
            topk=TOP_K,
            hidden=HIDDEN,
            intermediate=512,
            swiglu_limit=SWIGLU_LIMIT,
            expected_design_sha256=metas_list[r].get("source_design_sha256"),
            expected_transform_sha256=None,
            options=GLM53_PER_EXPERT_SERVING_OPTIONS,
        )
        alloc_mb = (torch.cuda.memory_allocated(device) - b0) / (1 << 20)
        print(f"TP4 rank {r} P8 runtime GPU allocated: {alloc_mb:.1f} MiB", flush=True)
        for m in test_ms:
            x_c, ids_c, w_c = inputs_cpu[m]
            ref_outputs[m] += run_p8(rt, x_c.to(device), w_c.to(device), ids_c.to(device))
        torch.cuda.synchronize(device)
        del rt
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Lossless TP4 -> TP1 merge + inline CSF runtime
    t_merge = time.monotonic()
    merged_tensors, merged_meta = merge_tp4_quad_to_tp1(
        tensors_list, metas_list, layer=LAYER, preserve_csf=True, verify_input_sha256=True
    )
    merge_s = time.monotonic() - t_merge
    merged_bytes = sum(t.numel() * t.element_size() for t in merged_tensors.values())
    print(f"TP4->TP1 merge (preserve_csf=True): {merge_s:.2f}s, merged payload={merged_bytes / (1<<20):.1f} MiB", flush=True)
    del tensors_list, metas_list
    gc.collect()
    torch.cuda.empty_cache()

    b0 = torch.cuda.memory_allocated(device)
    rt_tp1 = P8NativeTPMoE(
        P8TensorSource(merged_tensors, merged_meta),
        device=device,
        tp_rank=0,
        world_size=1,
        layer=LAYER,
        topk=TOP_K,
        hidden=HIDDEN,
        intermediate=2048,
        swiglu_limit=SWIGLU_LIMIT,
        expected_design_sha256=merged_meta.get("source_design_sha256"),
        expected_transform_sha256=None,
        options=GLM53_PER_EXPERT_TP1_SERVING_OPTIONS,
    )
    torch.cuda.synchronize(device)
    tp1_alloc_bytes = torch.cuda.memory_allocated(device) - b0
    print(
        f"TP1 inline-CSF P8 runtime GPU allocated: {tp1_alloc_bytes / (1<<20):.1f} MiB "
        f"(projected 42 layers: {tp1_alloc_bytes * 42 / (1<<30):.2f} GiB)",
        flush=True,
    )

    # Check parity across all M (both direct RP2 inline-CSF and grouped M64/M32 inline-CSF!)
    all_ok = True
    results = {}
    for m in test_ms:
        x_c, ids_c, w_c = inputs_cpu[m]
        x_g, ids_g, w_g = x_c.to(device), ids_c.to(device), w_c.to(device)
        y_tp1 = run_p8(rt_tp1, x_g, w_g, ids_g)
        y_ref = ref_outputs[m]
        diff = (y_tp1 - y_ref).abs()
        max_abs = float(diff.max().item())
        rel_l2 = float(diff.norm().item() / max(1e-12, y_ref.norm().item()))
        cos = float(torch.nn.functional.cosine_similarity(y_tp1.reshape(1, -1), y_ref.reshape(1, -1)).item())
        ok = (cos >= 0.9999) and (rel_l2 < 0.02) and torch.isfinite(y_tp1).all().item()
        all_ok = all_ok and ok
        results[m] = {"cos": cos, "rel_l2": rel_l2, "max_abs": max_abs, "ok": ok}
        print(f"  M={m:3d}: cos={cos:.7f}  rel_l2={rel_l2:.6f}  max_abs={max_abs:.5f}  {'PASS' if ok else 'FAIL'}", flush=True)

    # 3. Also test full recipe attach_p8_runtime + PreparedRoutedExperts path!
    from hyperflare_recipes.recipes.glm53.trellismx import (
        TrellisMxRelease,
        TrellisMxSidecar,
        attach_p8_runtime,
        prepare_trellismx_experts,
        prepared_metadata,
    )
    del rt_tp1
    gc.collect()
    torch.cuda.empty_cache()

    b1 = torch.cuda.memory_allocated(device)
    payload_gpu = {k: v.to(device) for k, v in merged_tensors.items()}
    meta_prep = prepared_metadata(merged_meta, global_intermediate_size=2048, world_size=1)
    prepared = prepare_trellismx_experts(
        payload_gpu, meta_prep, num_experts=NUM_EXPERTS, hidden_size=HIDDEN,
        intermediate_size=2048, top_k=TOP_K, device=device,
    )
    assign_sha = merged_meta.get("rate_assignment_sha256") or merged_meta.get("source_design_sha256", "")
    dummy_entry = TrellisMxSidecar(
        layer=LAYER, rank=0, path=paths[0], bytes=paths[0].stat().st_size,
        sha256="", source_design_sha256=assign_sha,
    )
    dummy_release = TrellisMxRelease(
        root=MODEL_DIR, manifest_sha256="0" * 64, layers=(LAYER,), world_size=4,
        mtp_layer=None, carrier_repository="zai-org/GLM-5.3-Flash-BF16",
        carrier_revision="a6c167b62691b2bac901344b65cb651a70f53e43",
        files=(dummy_entry,), transform_sha256=assign_sha,
        per_expert=True, rate_set=("k2", "p25", "k3", "k4"), achieved_bits=2.375, carrier_at_root=True,
    )
    attached = attach_p8_runtime(
        prepared, dummy_release, dummy_entry, merged_meta, payload_gpu,
        layer=LAYER, rank=0, world_size=1, local_intermediate_size=2048, device=device,
    )
    del prepared, payload_gpu
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    attached_alloc = torch.cuda.memory_allocated(device) - b1
    print(
        f"Full recipe attach_p8_runtime GPU allocated: {attached_alloc / (1<<20):.1f} MiB "
        f"(projected 42 layers: {attached_alloc * 42 / (1<<30):.2f} GiB)",
        flush=True,
    )

    from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment
    att = trellismx_p8_attachment(attached)
    print(f"Attachment live={att.live} options={att.options.as_dict()}", flush=True)
    assert att.live and att.options.as_dict()["csf_inline_scales"] is True

    receipt = {
        "layer": LAYER,
        "merge_seconds": round(merge_s, 3),
        "merged_payload_mib": round(merged_bytes / (1 << 20), 2),
        "p8_runtime_alloc_mib": round(tp1_alloc_bytes / (1 << 20), 2),
        "attached_alloc_mib": round(attached_alloc / (1 << 20), 2),
        "projected_42_layers_gib": round(attached_alloc * 42 / (1 << 30), 2),
        "parity": results,
        "all_ok": all_ok,
    }
    out_path = Path("/home/sxuf/glm53-v2/receipts/tp1_p8_parity_layer003.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Saved receipt to {out_path}", flush=True)
    if not all_ok:
        raise SystemExit(1)
    print("ALL TP1 P8 GPU PARITY + MEMORY CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()

