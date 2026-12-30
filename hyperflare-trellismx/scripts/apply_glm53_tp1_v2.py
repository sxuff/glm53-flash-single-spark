#!/usr/bin/env python3
"""Apply clean, surgical TP1 single-Spark TrellisMX + inline CSF patches to Dec 30 flashinfer & hyperflare-recipes."""
from __future__ import annotations

from pathlib import Path

B12X = Path("/home/sxuf/glm53-v2/flashinfer/flashinfer/experimental/b12x")
RECIPES = Path("/home/sxuf/glm53-v2/recipes/hyperflare_recipes")


def patch_once(path: Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    cnt = text.count(old)
    if cnt != 1:
        raise AssertionError(f"{path} [{label}]: expected 1 match, got {cnt}\n--- OLD ---\n{old}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"  OK {path.name}: {label}")


# =====================================================================
# 1. b12x/moe/_shared/p8/rates.py — add encode_row_base_csf_plane
# =====================================================================
ENCODE_CSF_CODE = '''
def encode_row_base_csf_plane(
    plane: torch.Tensor,
    *,
    preset_row_base: torch.Tensor | None = None,
    chunk_rows: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a uint8 UE8M0 plane into lossless row-base + 1-bit delta + uint32 exceptions.

    Implements the exact inverse of :func:`decode_row_base_csf_plane`
    (``ue8m0-row-base-offset1-u32-exceptions.v1``).
    """
    if plane.dtype != torch.uint8 or plane.ndim < 2:
        raise ValueError(f"row-base CSF encode expects >=2D uint8 tensor; got {plane.dtype} {tuple(plane.shape)}")
    cols = int(plane.shape[-1])
    rows = math.prod(int(d) for d in plane.shape[:-1])
    packed_cols = (cols + 7) // 8
    flat = plane.detach().cpu().contiguous().reshape(rows, cols)
    preset = None
    if preset_row_base is not None:
        preset = preset_row_base.detach().cpu().contiguous().reshape(rows).to(torch.int16).clamp(0, 254)

    row_base_out = torch.empty((rows,), dtype=torch.uint8)
    bitplane_out = torch.empty((rows, packed_cols), dtype=torch.uint8)
    exc_chunks: list[torch.Tensor] = []
    idx_chunks: list[torch.Tensor] = []
    shifts = torch.arange(8, dtype=torch.uint8)
    pad_cols = packed_cols * 8 - cols
    step = max(1, int(chunk_rows))

    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        u = flat[r0:r1].to(torch.int16)
        rc = r1 - r0
        if preset is not None:
            best_b = preset[r0:r1]
        else:
            q25 = u.kthvalue(max(1, cols // 4), dim=1).values
            med = u.kthvalue(max(1, (cols + 1) // 2), dim=1).values
            q75 = u.kthvalue(max(1, (3 * cols) // 4), dim=1).values
            lo = u.amin(dim=1)
            cands = torch.stack(
                (med, med - 1, q25, q25 - 1, q75 - 1, lo), dim=0
            ).clamp(0, 254)
            best_cov = torch.full((rc,), -1, dtype=torch.int32)
            best_b = torch.zeros((rc,), dtype=torch.int16)
            for ci in range(cands.shape[0]):
                b = cands[ci]
                d = u - b.unsqueeze(1)
                cov = ((d == 0) | (d == 1)).sum(dim=1, dtype=torch.int32)
                better = cov > best_cov
                best_cov = torch.where(better, cov, best_cov)
                best_b = torch.where(better, b, best_b)

        diff = u - best_b.unsqueeze(1)
        bits = (diff == 1).to(torch.uint8)
        if pad_cols:
            bits = torch.nn.functional.pad(bits, (0, pad_cols))
        bp = (bits.reshape(rc, packed_cols, 8) << shifts).sum(dim=-1, dtype=torch.uint8)
        row_base_out[r0:r1] = best_b.to(torch.uint8)
        bitplane_out[r0:r1] = bp

        is_exc = (diff != 0) & (diff != 1)
        local_idx = torch.nonzero(is_exc.reshape(-1), as_tuple=False).squeeze(1)
        if local_idx.numel():
            exc_chunks.append(flat[r0:r1].reshape(-1)[local_idx].contiguous())
            idx_chunks.append((local_idx + r0 * cols).to(torch.uint32).contiguous())

    if exc_chunks:
        exceptions = torch.cat(exc_chunks, dim=0).contiguous()
        exc_index = torch.cat(idx_chunks, dim=0).contiguous()
    else:
        exceptions = torch.empty((0,), dtype=torch.uint8)
        exc_index = torch.empty((0,), dtype=torch.uint32)
    return row_base_out, bitplane_out, exceptions, exc_index


def decode_row_base_csf_plane('''

patch_once(
    B12X / "moe/_shared/p8/rates.py",
    "def decode_row_base_csf_plane(",
    ENCODE_CSF_CODE.lstrip("\n"),
    "add encode_row_base_csf_plane",
)

# =====================================================================
# 2. b12x/moe/_shared/p8/tp2_merge.py — add merge_tp4_quad_to_tp1
# =====================================================================
patch_once(
    B12X / "moe/_shared/p8/tp2_merge.py",
    "    decode_row_base_csf_plane,\n",
    "    decode_row_base_csf_plane,\n    encode_row_base_csf_plane,\n",
    "import encode_row_base_csf_plane",
)
patch_once(
    B12X / "moe/_shared/p8/tp2_merge.py",
    '__all__ = [\n    "merge_tp4_pair_to_tp2",\n',
    '__all__ = [\n    "merge_tp4_pair_to_tp2",\n    "merge_tp4_quad_to_tp1",\n',
    "export merge_tp4_quad_to_tp1",
)

MERGE_TP1_CODE = '''

def merge_tp4_quad_to_tp1(
    tensors_list: tuple[Mapping[str, torch.Tensor], ...] | list[Mapping[str, torch.Tensor]],
    metas_list: tuple[Mapping[str, str], ...] | list[Mapping[str, str]],
    *,
    layer: int,
    preserve_csf: bool = True,
    verify_input_sha256: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Merge all four contiguous TP4 sidecars ``(0, 1, 2, 3)`` into one lossless TP1 payload.

    All replicated tensors and rate-assignment tables are verified byte-identical across all
    four source ranks before concatenating intermediate scales, trellis streams, and UE8M0
    weight scales along the intermediate axis. When ``preserve_csf=True``, the merged UE8M0
    planes are re-encoded bit-exactly into ``ue8m0-row-base-offset1-u32-exceptions.v1`` so
    ``csf_inline_scales=True`` runs with zero scale-expansion overhead on single-GPU SM121.
    """
    layer = int(layer)
    if len(tensors_list) != 4 or len(metas_list) != 4:
        raise ValueError(f"TP4->TP1 merge requires exactly 4 sidecars; got {len(tensors_list)}")

    for expected_rank, meta in enumerate(metas_list):
        tp_text = meta.get("tp_size", meta.get("world_size"))
        if tp_text != "4":
            raise RuntimeError(
                f"TP4->TP1 merge requires TP4 source metadata for rank {expected_rank}; got {tp_text!r}"
            )
        if meta.get("layer") != str(layer):
            raise RuntimeError(
                f"TP4->TP1 merge layer mismatch for rank {expected_rank}: "
                f"expected {layer}, got {meta.get('layer')!r}"
            )
        if meta.get("rank") != str(expected_rank):
            raise RuntimeError(
                f"TP4->TP1 merge rank mismatch: expected {expected_rank}, got {meta.get('rank')!r}"
            )

    meta0 = metas_list[0]
    t0 = tensors_list[0]
    for key in _SHARED_METADATA_KEYS:
        if any(key in m for m in metas_list):
            v0 = meta0.get(key)
            for r in range(1, 4):
                if metas_list[r].get(key) != v0:
                    raise RuntimeError(
                        f"TP4->TP1 merge metadata mismatch on {key!r} (rank 0 vs {r}): "
                        f"{v0!r} != {metas_list[r].get(key)!r}"
                    )

    schema = meta0.get("schema", "")
    per_expert = schema in PER_EXPERT_SCHEMAS
    if not per_expert:
        raise RuntimeError(f"TP4->TP1 merge currently supports per-expert schemas; got {schema!r}")

    for name in _REPLICATED_TENSORS:
        present = [name in t for t in tensors_list]
        if any(present) and not all(present):
            raise RuntimeError(f"TP4->TP1 quad disagrees on presence of {name!r}")
        if not present[0]:
            continue
        ref = t0[name].detach().cpu().contiguous()
        if verify_input_sha256:
            exp0 = meta0.get(f"sha256_{name}")
            if exp0 is not None and tensor_sha256(ref) != exp0:
                raise RuntimeError(f"TP4 source hash mismatch for {name!r} on rank 0")
        for r in range(1, 4):
            tr = tensors_list[r][name].detach().cpu().contiguous()
            if tr.dtype != ref.dtype or tr.shape != ref.shape or not torch.equal(ref, tr):
                raise RuntimeError(f"replicated tensor {name!r} differs across TP4 rank {r}")

    gate_up_suh = t0["gate_up_suh_fp16"].detach().cpu().contiguous()
    down_svh = t0["down_svh_fp16"].detach().cpu().contiguous()
    hidden = int(gate_up_suh.shape[0])
    if tuple(down_svh.shape) != (hidden,):
        raise RuntimeError(f"down_svh_fp16 shape {tuple(down_svh.shape)} disagrees with hidden={hidden}")

    inters = []
    for r in range(4):
        ir = tensors_list[r]["intermediate_scales_fp16"].detach().cpu().contiguous()
        if ir.dtype != torch.float16 or ir.ndim != 2 or ir.shape[1] % 3 != 0:
            raise RuntimeError(f"invalid intermediate_scales_fp16 on rank {r}: {ir.dtype} {tuple(ir.shape)}")
        if r > 0 and ir.shape != inters[0].shape:
            raise RuntimeError(f"intermediate_scales_fp16 shape mismatch on rank {r}")
        if verify_input_sha256:
            exp = metas_list[r].get("sha256_intermediate_scales_fp16")
            if exp is not None and tensor_sha256(ir) != exp:
                raise RuntimeError(f"TP4 source hash mismatch for intermediate_scales_fp16 on rank {r}")
        inters.append(ir)

    experts = int(inters[0].shape[0])
    local_tp4 = int(inters[0].shape[1]) // 3
    if local_tp4 % 32 != 0:
        raise RuntimeError(f"TP4 local intermediate {local_tp4} must be divisible by 32")
    local_tp1 = 4 * local_tp4

    merged_intermediate = (
        torch.cat([ir.reshape(experts, 3, local_tp4) for ir in inters], dim=2)
        .reshape(experts, 3 * local_tp1)
        .contiguous()
    )
    del inters

    w13_parts = []
    w2_parts = []
    w13_preset_bases = []
    has_w13_csf_base = all("w13_scale_csf_base" in t for t in tensors_list)
    for r in range(4):
        w13_sr, w2_sr = _expand_rank_scales(
            tensors_list[r],
            metas_list[r],
            experts=experts,
            hidden=hidden,
            local=local_tp4,
            verify_sha256=verify_input_sha256,
        )
        w13_parts.append(w13_sr.reshape(experts, 2, local_tp4, hidden // 32))
        w2_parts.append(w2_sr)
        if has_w13_csf_base:
            w13_preset_bases.append(
                tensors_list[r]["w13_scale_csf_base"].detach().cpu().contiguous().reshape(experts, 2, local_tp4)
            )
    merged_w13_scale = torch.cat(w13_parts, dim=2).reshape(experts, 2 * local_tp1, hidden // 32).contiguous()
    merged_w2_scale = torch.cat(w2_parts, dim=2).contiguous()
    del w13_parts, w2_parts

    w13_scale_sha = tensor_sha256(merged_w13_scale)
    w2_scale_sha = tensor_sha256(merged_w2_scale)

    merged_tensors: dict[str, torch.Tensor] = {
        "gate_up_suh_fp16": gate_up_suh,
        "intermediate_scales_fp16": merged_intermediate,
        "down_svh_fp16": down_svh,
    }
    if preserve_csf:
        w13_rb_preset = (
            torch.cat(w13_preset_bases, dim=2).reshape(-1).contiguous()
            if w13_preset_bases
            else None
        )
        del w13_preset_bases
        rb13, bp13, ex13, idx13 = encode_row_base_csf_plane(merged_w13_scale, preset_row_base=w13_rb_preset)
        del w13_rb_preset, merged_w13_scale
        rb2, bp2, ex2, idx2 = encode_row_base_csf_plane(merged_w2_scale)
        del merged_w2_scale
        merged_tensors.update(
            {
                "w13_scale_csf_base": rb13,
                "w13_scale_csf_bitplane": bp13,
                "w13_scale_csf_exceptions": ex13,
                "w13_scale_csf_exc_index": idx13,
                "w2_scale_csf_base": rb2,
                "w2_scale_csf_bitplane": bp2,
                "w2_scale_csf_exceptions": ex2,
                "w2_scale_csf_exc_index": idx2,
            }
        )
    else:
        merged_tensors["w13_scale_ue8m0"] = merged_w13_scale
        merged_tensors["w2_scale_ue8m0"] = merged_w2_scale

    if "coupled_sign_draw_u8" in t0:
        merged_tensors["coupled_sign_draw_u8"] = t0["coupled_sign_draw_u8"].detach().cpu().contiguous()

    hidden_tiles = hidden // 16
    local_tiles_tp4 = local_tp4 // 16
    expert_rate_u8 = t0["expert_rate_u8"].detach().cpu().contiguous()
    expert_slot_u16 = t0["expert_slot_u16"].detach().cpu().contiguous()
    merged_tensors["expert_rate_u8"] = expert_rate_u8
    merged_tensors["expert_slot_u16"] = expert_slot_u16
    rate_set = normalize_rate_set(meta0.get("rate_set", ""))
    for rate in rate_set:
        count = int((expert_rate_u8 == RATE_CODE[rate]).sum().item())
        w13_key = f"w13_trellis_{rate}"
        w2_key = f"w2_trellis_{rate}"
        if count == 0:
            if any(w13_key in t or w2_key in t for t in tensors_list):
                raise RuntimeError(f"empty rate bank {rate!r} carries trellis tensors")
            continue
        words = 2 * RATE_TILE_U32[rate]
        expected_w13 = (2, count, hidden_tiles, local_tiles_tp4, words)
        expected_w2 = (count, local_tiles_tp4, hidden_tiles, words)
        w13_list = []
        w2_list = []
        for r in range(4):
            w13_r = tensors_list[r][w13_key].detach().cpu().contiguous()
            w2_r = tensors_list[r][w2_key].detach().cpu().contiguous()
            if w13_r.dtype != torch.int16 or tuple(w13_r.shape) != expected_w13:
                raise RuntimeError(f"unexpected {w13_key}[{r}]: {w13_r.dtype} {tuple(w13_r.shape)}")
            if w2_r.dtype != torch.int16 or tuple(w2_r.shape) != expected_w2:
                raise RuntimeError(f"unexpected {w2_key}[{r}]: {w2_r.dtype} {tuple(w2_r.shape)}")
            if verify_input_sha256:
                for key, tensor in ((w13_key, w13_r), (w2_key, w2_r)):
                    exp_h = metas_list[r].get(f"sha256_{key}")
                    if exp_h is not None and tensor_sha256(tensor) != exp_h:
                        raise RuntimeError(f"TP4 source hash mismatch for {key!r} on rank {r}")
            w13_list.append(w13_r)
            w2_list.append(w2_r)
        merged_tensors[w13_key] = torch.cat(w13_list, dim=3).contiguous()
        merged_tensors[w2_key] = torch.cat(w2_list, dim=1).contiguous()
        del w13_list, w2_list

    merged_meta: dict[str, str] = {}
    for key, value in meta0.items():
        if key.startswith("sha256_") or key in ("csf_encoding",):
            continue
        merged_meta[key] = str(value)

    merged_meta["tp_size"] = "1"
    merged_meta["world_size"] = "1"
    merged_meta["rank"] = "0"
    merged_meta["local_intermediate_size"] = str(local_tp1)
    if "local_atom_begin" in merged_meta:
        merged_meta["local_atom_begin"] = "0"
    if preserve_csf:
        merged_meta["scale_storage"] = "csf"
        merged_meta["csf_encoding"] = "ue8m0-row-base-offset1-u32-exceptions.v1"
        merged_meta["sha256_w13_scale_ue8m0"] = w13_scale_sha
        merged_meta["sha256_w2_scale_ue8m0"] = w2_scale_sha
    else:
        merged_meta["scale_storage"] = "ue8m0"
    if "weight_payload_bits" in meta0:
        merged_meta["weight_payload_bits"] = str(int(meta0["weight_payload_bits"]) * 4)

    for name, tensor in merged_tensors.items():
        merged_meta[f"sha256_{name}"] = tensor_sha256(tensor)

    return merged_tensors, merged_meta
'''

tp2_path = B12X / "moe/_shared/p8/tp2_merge.py"
tp2_path.write_text(tp2_path.read_text(encoding="utf-8") + MERGE_TP1_CODE, encoding="utf-8")
print(f"  OK {tp2_path.name}: appended merge_tp4_quad_to_tp1")

# =====================================================================
# 3. b12x/moe/_shared/p8/options.py + trellismx_p8_runtime.py
# =====================================================================
patch_once(
    B12X / "moe/_shared/p8/options.py",
    '    "GLM53_PER_EXPERT_SERVING_OPTIONS",\n]',
    '    "GLM53_PER_EXPERT_SERVING_OPTIONS",\n    "GLM53_PER_EXPERT_TP1_SERVING_OPTIONS",\n]',
    "export GLM53_PER_EXPERT_TP1_SERVING_OPTIONS",
)
patch_once(
    B12X / "moe/_shared/p8/options.py",
    """GLM53_PER_EXPERT_SERVING_OPTIONS = replace(
    GLM53_SERVING_OPTIONS,
    compact_scale_storage=True,
    compact_input_storage=True,
)""",
    """GLM53_PER_EXPERT_SERVING_OPTIONS = replace(
    GLM53_SERVING_OPTIONS,
    compact_scale_storage=True,
    compact_input_storage=True,
)

#: Single-GPU TP1 serving configuration for four-rate per-expert TrellisMX releases:
#: keeps CSF scales inline in GPU memory (~14 GiB less VRAM than expanded UE8M0 planes).
GLM53_PER_EXPERT_TP1_SERVING_OPTIONS = replace(
    GLM53_PER_EXPERT_SERVING_OPTIONS,
    csf_inline_scales=True,
)""",
    "define GLM53_PER_EXPERT_TP1_SERVING_OPTIONS",
)
patch_once(
    B12X / "moe/fused_moe/trellismx_p8_runtime.py",
    "    GLM53_PER_EXPERT_SERVING_OPTIONS,\n",
    "    GLM53_PER_EXPERT_SERVING_OPTIONS,\n    GLM53_PER_EXPERT_TP1_SERVING_OPTIONS,\n",
    "import GLM53_PER_EXPERT_TP1_SERVING_OPTIONS",
)
patch_once(
    B12X / "moe/fused_moe/trellismx_p8_runtime.py",
    "    merge_tp4_pair_to_tp2,\n",
    "    merge_tp4_pair_to_tp2,\n    merge_tp4_quad_to_tp1,\n",
    "import merge_tp4_quad_to_tp1",
)
patch_once(
    B12X / "moe/fused_moe/trellismx_p8_runtime.py",
    '    "GLM53_PER_EXPERT_SERVING_OPTIONS",\n',
    '    "GLM53_PER_EXPERT_SERVING_OPTIONS",\n    "GLM53_PER_EXPERT_TP1_SERVING_OPTIONS",\n',
    "re-export GLM53_PER_EXPERT_TP1_SERVING_OPTIONS",
)
patch_once(
    B12X / "moe/fused_moe/trellismx_p8_runtime.py",
    '    "merge_tp4_pair_to_tp2",\n',
    '    "merge_tp4_pair_to_tp2",\n    "merge_tp4_quad_to_tp1",\n',
    "re-export merge_tp4_quad_to_tp1",
)

# =====================================================================
# 4. recipes/glm53/trellismx.py — enable TP1 4-way merge + csf_inline
# =====================================================================
patch_once(
    RECIPES / "recipes/glm53/trellismx.py",
    """        if self.per_expert and self.world_size == 4:
            return (2, 4)""",
    """        if self.per_expert and self.world_size == 4:
            return (1, 2, 4)""",
    "runtime_world_sizes include TP1",
)
patch_once(
    RECIPES / "recipes/glm53/trellismx.py",
    """            extra = fh.read(1) if bytes_read == entry.bytes else b""
    except OSError as error:""",
    """            extra = fh.read(1) if bytes_read == entry.bytes else b""
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
    except OSError as error:""",
    "evict read sidecars from unified-memory page cache via POSIX_FADV_DONTNEED",
)
patch_once(
    RECIPES / "recipes/glm53/trellismx.py",
    """    return merge_tp4_pair_to_tp2(tensors_a, meta_a, tensors_b, meta_b, layer=layer, tp2_rank=tp2_rank)


def load_trellis_experts(""",
    """    return merge_tp4_pair_to_tp2(tensors_a, meta_a, tensors_b, meta_b, layer=layer, tp2_rank=tp2_rank)


def _merge_tp4_quad(
    tensors_list: list[dict[str, "torch.Tensor"]],
    metas_list: list[dict[str, str]],
    *,
    layer: int,
    preserve_csf: bool = True,
) -> tuple[dict[str, "torch.Tensor"], dict[str, str]]:
    \"\"\"Merge all four TP4 sidecars (0, 1, 2, 3) into one lossless TP1 rank payload.\"\"\"
    from b12x.moe._shared.p8.tp2_merge import merge_tp4_quad_to_tp1

    return merge_tp4_quad_to_tp1(
        tensors_list, metas_list, layer=layer, preserve_csf=preserve_csf
    )


def load_trellis_experts(""",
    "add _merge_tp4_quad helper",
)
patch_once(
    RECIPES / "recipes/glm53/trellismx.py",
    """    if release.per_expert and release.world_size == 4 and world_size == 2:
        entry_a, meta_a, arrays_a = _verified_sidecar(release, layer, 2 * rank)
        _, meta_b, arrays_b = _verified_sidecar(release, layer, 2 * rank + 1)
        tensors_a = {name: torch.from_numpy(array) for name, array in arrays_a.items()}
        tensors_b = {name: torch.from_numpy(array) for name, array in arrays_b.items()}
        del arrays_a, arrays_b
        merged_tensors, metadata = _merge_tp4_pair(
            tensors_a, meta_a, tensors_b, meta_b, layer=layer, tp2_rank=rank
        )
        del tensors_a, tensors_b
        entry = entry_a
        payload = {name: tensor.to(device) for name, tensor in merged_tensors.items()}
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        del merged_tensors""",
    """    if release.per_expert and release.world_size == 4 and world_size == 1:
        tensors_list = []
        metas_list = []
        entry = None
        for src_rank in range(4):
            e_r, m_r, a_r = _verified_sidecar(release, layer, src_rank)
            if src_rank == 0:
                entry = e_r
            tensors_list.append({name: torch.from_numpy(arr) for name, arr in a_r.items()})
            metas_list.append(m_r)
            del a_r
        use_csf = bool(_p8_serving_options(per_expert=True, world_size=1).csf_inline_scales)
        merged_tensors, metadata = _merge_tp4_quad(
            tensors_list, metas_list, layer=layer, preserve_csf=use_csf
        )
        del tensors_list, metas_list
        payload = {name: tensor.to(device) for name, tensor in merged_tensors.items()}
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        del merged_tensors
    elif release.per_expert and release.world_size == 4 and world_size == 2:
        entry_a, meta_a, arrays_a = _verified_sidecar(release, layer, 2 * rank)
        _, meta_b, arrays_b = _verified_sidecar(release, layer, 2 * rank + 1)
        tensors_a = {name: torch.from_numpy(array) for name, array in arrays_a.items()}
        tensors_b = {name: torch.from_numpy(array) for name, array in arrays_b.items()}
        del arrays_a, arrays_b
        merged_tensors, metadata = _merge_tp4_pair(
            tensors_a, meta_a, tensors_b, meta_b, layer=layer, tp2_rank=rank
        )
        del tensors_a, tensors_b
        entry = entry_a
        payload = {name: tensor.to(device) for name, tensor in merged_tensors.items()}
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        del merged_tensors""",
    "load_trellis_experts TP1 quad merge",
)
patch_once(
    RECIPES / "recipes/glm53/trellismx.py",
    """    if torch.device(device).type == "cuda":
        attached = attach_p8_runtime(prepared, release, entry, metadata, payload, layer=layer, rank=rank,
                                     world_size=world_size, local_intermediate_size=local, device=device)
        del prepared, payload
        return attached""",
    """    if torch.device(device).type == "cuda":
        attached = attach_p8_runtime(prepared, release, entry, metadata, payload, layer=layer, rank=rank,
                                     world_size=world_size, local_intermediate_size=local, device=device)
        del prepared, payload
        if world_size == 1:
            torch.cuda.empty_cache()
        return attached""",
    "release transient layer CUDA cache at TP1",
)
patch_once(
    RECIPES / "recipes/glm53/trellismx.py",
    """def _p8_serving_options(*, per_expert: bool):
    from b12x.moe.fused_moe import trellismx_p8_runtime as p8_rt

    if per_expert:
        return p8_rt.GLM53_PER_EXPERT_SERVING_OPTIONS
    return p8_rt.GLM53_SERVING_OPTIONS


def p8_settings(*, per_expert: bool = False) -> dict[str, dict]:
    \"\"\"The P8 settings preparation records for uniform K4 or four-rate per-expert serving.\"\"\"
    from b12x.moe.fused_moe.trellismx_p8_runtime import in_tree_p8_backend

    backend = in_tree_p8_backend()
    opts = _p8_serving_options(per_expert=per_expert)
    return {"backend": {"package": backend.package, "identity": backend.identity, "upstream": backend.upstream},
            "options": asdict(opts)}


def p8_runtime(release: TrellisMxRelease, entry: TrellisMxSidecar, metadata: dict[str, str],
               payload: dict[str, "torch.Tensor"], *, layer: int, rank: int, world_size: int,
               local_intermediate_size: int, device):
    \"\"\"b12x's in-tree P8 runtime for one layer and rank (uniform K4 or 4-rate per-expert CSF).\"\"\"
    import torch
    from b12x.moe._shared.p8.p8_coupled_scales import SCALE_NAMES
    from b12x.moe.fused_moe.trellismx_p8_runtime import P8NativeTPMoE, P8TensorSource

    cpu_names = (*SCALE_NAMES, "coupled_sign_draw_u8", "expert_rate_u8", "expert_slot_u16")
    tensors = {**payload, **{name: payload[name].cpu() for name in cpu_names if name in payload}}
    is_per_expert = release.per_expert
    opts = _p8_serving_options(per_expert=is_per_expert)
    return P8NativeTPMoE(
        P8TensorSource(tensors, metadata), device=torch.device(device), tp_rank=rank, world_size=world_size,
        layer=layer, topk=TOP_K, hidden=HIDDEN_SIZE, intermediate=local_intermediate_size,
        swiglu_limit=SWIGLU_LIMIT, expected_design_sha256=entry.source_design_sha256,
        expected_transform_sha256=None if is_per_expert else release.transform_sha256,
        options=opts)


def attach_p8(prepared, runtime):
    \"\"\"``prepared`` attached to ``runtime`` under b12x's in-tree backend declaration.\"\"\"
    from b12x.moe.fused_moe.trellismx_p8 import attach_trellismx_p8_runtime
    from b12x.moe.fused_moe.trellismx_p8_runtime import in_tree_p8_backend

    expected = _p8_serving_options(per_expert=bool(getattr(runtime, "per_expert_rates", False)))""",
    """def _p8_serving_options(*, per_expert: bool, world_size: int = 4):
    from b12x.moe.fused_moe import trellismx_p8_runtime as p8_rt

    if per_expert:
        if world_size == 1 and os.environ.get("HYPERFLARE_GLM53_CSF_INLINE", "1") != "0":
            return p8_rt.GLM53_PER_EXPERT_TP1_SERVING_OPTIONS
        return p8_rt.GLM53_PER_EXPERT_SERVING_OPTIONS
    return p8_rt.GLM53_SERVING_OPTIONS


def p8_settings(*, per_expert: bool = False, world_size: int = 4) -> dict[str, dict]:
    \"\"\"The P8 settings preparation records for uniform K4 or four-rate per-expert serving.\"\"\"
    from b12x.moe.fused_moe.trellismx_p8_runtime import in_tree_p8_backend

    backend = in_tree_p8_backend()
    opts = _p8_serving_options(per_expert=per_expert, world_size=world_size)
    return {"backend": {"package": backend.package, "identity": backend.identity, "upstream": backend.upstream},
            "options": asdict(opts)}


def p8_runtime(release: TrellisMxRelease, entry: TrellisMxSidecar, metadata: dict[str, str],
               payload: dict[str, "torch.Tensor"], *, layer: int, rank: int, world_size: int,
               local_intermediate_size: int, device):
    \"\"\"b12x's in-tree P8 runtime for one layer and rank (uniform K4 or 4-rate per-expert CSF).\"\"\"
    import torch
    from b12x.moe._shared.p8.p8_coupled_scales import SCALE_NAMES
    from b12x.moe.fused_moe.trellismx_p8_runtime import P8NativeTPMoE, P8TensorSource

    cpu_names = (
        *SCALE_NAMES,
        "coupled_sign_draw_u8",
        "expert_rate_u8",
        "expert_slot_u16",
        "w13_scale_csf_base",
        "w13_scale_csf_bitplane",
        "w13_scale_csf_exceptions",
        "w13_scale_csf_exc_index",
        "w2_scale_csf_base",
        "w2_scale_csf_bitplane",
        "w2_scale_csf_exceptions",
        "w2_scale_csf_exc_index",
    )
    tensors = {**payload, **{name: payload[name].cpu() for name in cpu_names if name in payload}}
    is_per_expert = release.per_expert
    opts = _p8_serving_options(per_expert=is_per_expert, world_size=world_size)
    return P8NativeTPMoE(
        P8TensorSource(tensors, metadata), device=torch.device(device), tp_rank=rank, world_size=world_size,
        layer=layer, topk=TOP_K, hidden=HIDDEN_SIZE, intermediate=local_intermediate_size,
        swiglu_limit=SWIGLU_LIMIT, expected_design_sha256=entry.source_design_sha256,
        expected_transform_sha256=None if is_per_expert else release.transform_sha256,
        options=opts)


def attach_p8(prepared, runtime):
    \"\"\"``prepared`` attached to ``runtime`` under b12x's in-tree backend declaration.\"\"\"
    from b12x.moe.fused_moe.trellismx_p8 import attach_trellismx_p8_runtime
    from b12x.moe.fused_moe.trellismx_p8_runtime import in_tree_p8_backend

    expected = _p8_serving_options(
        per_expert=bool(getattr(runtime, "per_expert_rates", False)),
        world_size=int(getattr(runtime, "world_size", 4)),
    )""",
    "wire world_size and csf_inline_scales through p8_settings/p8_runtime/attach_p8",
)

# =====================================================================
# 5. recipes/glm53/bootstrap.py — pass shard.world_size to p8_settings
# =====================================================================
patch_once(
    RECIPES / "recipes/glm53/bootstrap.py",
    "        p8_config = p8_settings(per_expert=release.per_expert)",
    "        p8_config = p8_settings(per_expert=release.per_expert, world_size=shard.world_size)",
    "pass world_size to p8_settings",
)

# =====================================================================
# 6. recipes/glm53/recipe.py — enable TP1 in _TRELLISMX_PER_EXPERT_CHECKPOINT & memory budget
# =====================================================================
patch_once(
    RECIPES / "recipes/glm53/recipe.py",
    """    ranks={2: _RANKS[2], 4: _RANKS[4]},
    plain_ranks={2: _PLAIN_RANKS[2], 4: _PLAIN_RANKS[4]},""",
    """    ranks={1: _RANKS[1], 2: _RANKS[2], 4: _RANKS[4]},
    plain_ranks={1: _PLAIN_RANKS[1], 2: _PLAIN_RANKS[2], 4: _PLAIN_RANKS[4]},""",
    "add TP1 to _TRELLISMX_PER_EXPERT_CHECKPOINT",
)
patch_once(
    RECIPES / "recipes/glm53/recipe.py",
    """        if (
            self.draft_quantization.draft_head_quantization == "nvfp4"
            and self.speculation is not None
            and self.speculation.draft_tokens > 0
            and context.checkpoint is not None
            and context.checkpoint.expansion_bytes == 0
            and context.world_size is not None
        ):
            weights_bytes += _nvfp4_draft_head_bytes(context.world_size)
        return weights_bytes""",
    """        if (
            context.checkpoint is not None
            and getattr(context.checkpoint, "overlay", None) is TRELLISMX_PER_EXPERT_OVERLAY
        ):
            if context.world_size == 1:
                # TP1 runs csf_inline_scales=True so CSF scale planes stay compressed (~16.6 GiB saved).
                weights_bytes = max(0, weights_bytes - context.checkpoint.expansion_bytes)
            if self.online_mxfp8.enabled:
                # Online MXFP8 halves the 14.375 GiB BF16 attention/KDA/shared/dense projections (~7 GiB saved).
                per_rank_saved = 7_400_000_000 // max(1, context.world_size or 1)
                weights_bytes = max(0, weights_bytes - per_rank_saved)
        if (
            self.draft_quantization.draft_head_quantization == "nvfp4"
            and self.speculation is not None
            and self.speculation.draft_tokens > 0
            and context.checkpoint is not None
            and (
                context.checkpoint.expansion_bytes == 0
                or (context.world_size == 1 and getattr(context.checkpoint, "overlay", None) is TRELLISMX_PER_EXPERT_OVERLAY)
            )
            and context.world_size is not None
        ):
            weights_bytes += _nvfp4_draft_head_bytes(context.world_size)
        return weights_bytes""",
    "adjust_weights_bytes for TP1 csf_inline_scales and online_mxfp8",
)

print("ALL GLM53 TP1 + INLINE-CSF PATCHES APPLIED CLEANLY!")

