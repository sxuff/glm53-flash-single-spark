#!/usr/bin/env python3
"""Offline prototype-layer b12x + ConcurrentSharedExpert autotune cache warmer for GLM-5.3-Flash TP=1 TrellisMX.

Deduplicates identical-topology layers in GlmWeightLoader (only 3 prototype layers loaded:
L0 dense KDA, L3 MoE MLA, L4 MoE KDA — ~12 GiB VRAM total instead of ~99 GiB!), leaving
~105 GiB unified RAM free while b12x autotunes every kernel shape (P8 inline-CSF per-expert
MoE direct + grouped, KDA, MLA, DSA indexer, online-MXFP8 projections, DFlash2 MXFP8 + NVFP4
draft head, vision, and #612 ConcurrentSharedExpert overlap schedules) with
autotune_effort="default" and persists winners into ~/.cache/flare/kernels/b12x/preparation.
"""
from __future__ import annotations

import os
from pathlib import Path

from hyperflare_recipes.recipes.glm53 import bootstrap as glm53_bootstrap
from hyperflare_recipes.recipes.glm53 import recipe as glm53_recipe
from hyperflare_recipes.recipes.glm53 import trellismx as glm53_tmx
from hyperflare_recipes.recipes.glm53.weights import GlmWeightLoader


class _WarmupComplete(BaseException):
    pass


def _install_patches(model_dir: Path) -> None:
    import json

    layer_types = json.loads((model_dir / "config.json").read_text())["text_config"]["layer_types"]
    if os.environ.get("GLM53_WARMUP_PARTIAL", "0") == "1":
        import hashlib

        glm53_recipe.trellismx_files_present = lambda *a, **kw: True

        def _partial_v2_overlay(root: Path, manifest: dict, manifest_bytes: bytes):
            assign_sha = manifest["assignment_sha256"]
            scale_storage = manifest["scale_storage"]
            proto_layers = (3, 4)
            files = []
            for layer in proto_layers:
                for rank in range(glm53_tmx.WORLD_SIZE):
                    spath = root / glm53_tmx.sidecar_path(layer, rank, glm53_tmx.WORLD_SIZE)
                    sz = spath.stat().st_size
                    meta, tensors = glm53_tmx.sidecar_header(spath)
                    glm53_tmx._validate_per_expert_v2_header(
                        meta, tensors, layer=layer, rank=rank,
                        expected_assignment_sha256=assign_sha,
                        expected_scale_storage=scale_storage,
                    )
                    files.append(glm53_tmx.TrellisMxSidecar(layer, rank, spath, sz, "", assign_sha))
            return glm53_tmx.TrellisMxRelease(
                root=root,
                manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                layers=tuple(range(glm53_tmx.FIRST_ROUTED_LAYER, glm53_tmx.LAST_MAIN_ROUTED_LAYER + 1)),
                world_size=glm53_tmx.WORLD_SIZE,
                mtp_layer=None,
                carrier_repository="zai-org/GLM-5.3-Flash-BF16",
                carrier_revision="a6c167b62691b2bac901344b65cb651a70f53e43",
                files=tuple(files),
                transform_sha256=assign_sha,
                per_expert=True,
                rate_set=("k2", "p25", "k3", "k4"),
                achieved_bits=float(manifest.get("achieved_bits", 2.375)),
                carrier_at_root=True,
            )

        glm53_tmx._is_per_expert_v2_overlay = _partial_v2_overlay

    orig_attn = GlmWeightLoader.load_attention
    orig_mlp = GlmWeightLoader.load_mlp
    orig_res = GlmWeightLoader.load_residual
    attn_cache: dict[tuple, object] = {}
    mlp_cache: dict[tuple, object] = {}
    res_cache: dict[tuple, object] = {}

    def _layer_sig(loader, layer: int) -> tuple[str, bool]:
        lt = layer_types[layer]
        is_moe = layer >= 3
        return (str(lt), bool(is_moe))

    def _dedup_attn(self, layer: int, *args, **kwargs):
        sig = _layer_sig(self, layer)
        cached = attn_cache.get(sig)
        if cached is not None:
            return cached
        val = orig_attn(self, layer, *args, **kwargs)
        attn_cache[sig] = val
        print(f"[warmup] Loaded prototype attention L{layer:02d} (sig={sig})", flush=True)
        return val

    def _dedup_mlp(self, layer: int, *args, **kwargs):
        sig = _layer_sig(self, layer)
        cached = mlp_cache.get(sig)
        if cached is not None:
            return cached
        val = orig_mlp(self, layer, *args, **kwargs)
        mlp_cache[sig] = val
        print(f"[warmup] Loaded prototype MLP L{layer:02d} (sig={sig})", flush=True)
        return val

    def _dedup_res(self, layer: int, *args, **kwargs):
        sig = _layer_sig(self, layer)
        cached = res_cache.get(sig)
        if cached is not None:
            return cached
        val = orig_res(self, layer, *args, **kwargs)
        res_cache[sig] = val
        return val

    GlmWeightLoader.load_attention = _dedup_attn
    GlmWeightLoader.load_mlp = _dedup_mlp
    GlmWeightLoader.load_residual = _dedup_res

    def _stop_before_capture(*args, **kwargs):
        print(
            "[warmup] session.tune() + shared-expert schedule tuning finished! "
            "Stopping cleanly before graph capture/export.",
            flush=True,
        )
        raise _WarmupComplete()

    glm53_bootstrap.capture_forwards = _stop_before_capture


def main() -> None:
    os.environ.setdefault("HYPERFLARE_GLM53_CSF_INLINE", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")

    model_dir = Path(
        os.environ.get(
            "GLM53_MODEL_DIR",
            "/home/sxuf/models/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC",
        )
    )
    _install_patches(model_dir)

    from hyperflare_recipes.cli import main as cli_main

    argv = [
        "export",
        str(model_dir),
        "--repo-id",
        os.environ.get("FLARE_REPO_ID", "brandonmusic/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC"),
        "--gpus",
        os.environ.get("GPUS", "0"),
        "--max-concurrency",
        os.environ.get("MAX_CONCURRENCY", "8"),
        "--image-concurrency",
        os.environ.get("IMAGE_CONCURRENCY", "2"),
        "--prefill-chunk-size",
        os.environ.get("PREFILL_CHUNK_SIZE", "4096"),
        "--speculative-method",
        "dflash2",
        "--mtp-draft-tokens",
        os.environ.get("MTP_DRAFT_TOKENS", "7"),
        "--speculative-token-capacity",
        os.environ.get("SPECULATIVE_TOKEN_CAPACITY", "64"),
        "--online-mxfp8",
        "--draft-head-quantization",
        os.environ.get("DRAFT_HEAD_QUANTIZATION", "nvfp4"),
        "--autotune-effort",
        os.environ.get("AUTOTUNE_EFFORT", "default"),
        "--compile-workers",
        "1",
        "--verbose",
    ]
    try:
        cli_main(argv)
    except _WarmupComplete:
        print("[warmup] Completed cleanly! All b12x + shared-expert caches populated.", flush=True)


if __name__ == "__main__":
    main()

