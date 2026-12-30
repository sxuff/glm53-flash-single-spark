#!/usr/bin/env python3
"""Export GLM-5.3-Flash TrellisMX 2.375bpw QEC + DFlash2 MXFP8 + online-MXFP8 + inline-CSF TP=1 native core."""
from __future__ import annotations

import os
from pathlib import Path


def _evict_model_page_cache(model_dir: Path) -> None:
    """Drop clean Linux page cache for checkpoint files before CUDA allocation on unified-memory GB10."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    count = 0
    for p in list(model_dir.glob("*.safetensors")) + list((model_dir / "sidecars").glob("*.safetensors")) + list((model_dir / "dflash2").glob("*.safetensors")):
        try:
            fd = os.open(str(p), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                count += 1
            finally:
                os.close(fd)
        except OSError:
            pass
    print(f"[export_glm53_v2] Evicted page cache for {count} checkpoint files.", flush=True)


def main() -> None:
    os.environ.setdefault("HYPERFLARE_GLM53_CSF_INLINE", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")

    model_dir = Path(
        os.environ.get(
            "GLM53_MODEL_DIR",
            "/home/sxuf/models/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC",
        )
    )
    _evict_model_page_cache(model_dir)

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
        os.environ.get("COMPILE_WORKERS", "1"),
        "--verbose",
    ]
    if os.environ.get("NO_COMPILE", "0") == "1":
        argv.append("--no-compile")
    cli_main(argv)


if __name__ == "__main__":
    main()

