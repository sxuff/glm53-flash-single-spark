# Credits and source pins

The `opt4` and turn-tail patches and the GX10 measurements are by sxuff. GR8 and the base single-Spark serving recipe are by KindlingAI and the upstream GR8 contributors. Z.ai developed GLM-5.3-Flash. KindlingAI published the EXLR8 checkpoint, and IncoAI published the DFlash2 drafter.

## Current recipe (`opt4`, November 30, 2026)

| Component | Source used for the run |
| --- | --- |
| GR8 engine | [Public commit e4950b4](https://github.com/kindlingai/gr8/tree/e4950b44d2cc0454b3919b28b1a483583b8ccd97) (`v1.7.1` + PR #650 GLM-5.3 vision loader). Complete Git tree: `1c0cb6423b086f472af1f061bf717e7f81568c80`. |
| Base recipe and image | [Recipe commit 30d5790](https://github.com/kindlingai/glm-5.3-flash-exlr8-1x-spark/tree/30d5790d5720ef7a181217b93c6041c7814be90a). `Dockerfile.opt4` pins the published runtime image by digest (`sha256:76e6fe0d4cf9d83645bb274e308714e0f3c471ead640db839689d4142f9b5974`). |
| `opt4` patch | `glm53f-opt4.patch`, SHA-256 `afe142e48d34e923be9c88429860f449844e6bdc8afcb0b11b23a11543f75501` (23 files, `+370/-101`). |
| Measured local image | Docker image ID `sha256:3e784598cdadb25fc138395699bfd710e80aead960c088acd2525c1b0ad59ea0`. Engine binary `g6m4_flash-int4` SHA-256: `ecda7fd06a963fe0854be71645aad4b7e69e043007e5b68d14d8aa890cfc8d9d`; frontend `g6front-rs` SHA-256: `31c58bfdf248fd4649d0b9505aea3e4c2709ddf825da6a932b718c4983891b1a`. A fresh build can produce different digests. |
| Target | [KindlingAI EXLR8 bit201, revision 901ad08](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/901ad084f0afd2400820504910d3e684133ce183). The model card identifies the MIT license. |
| Drafter | [IncoAI GLM-5.3-Flash DFlash2, revision bf582e4](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2/tree/bf582e4eacc1810f76656d1811693ff6c6737d2a), converted locally to native INT4 (`tp1-int4`) by GR8's `g6load dflash2 --int4 body --int4-codebooks 1`. The model card identifies CC BY-NC-ND 4.0. |

## Earlier turn-tail recipe (`gr8-tail:2`, November 18, 2026)

Kept in `glmtail.patch` and `Dockerfile.tail` for reproducibility of the November 18 and November 24 receipts:

| Component | Source used for the run |
| --- | --- |
| GR8 engine | [Public commit d598965](https://github.com/kindlingai/gr8/tree/d598965a1bbf3cd220ad9ad856bfd63da2466424), Git tree `3c0f8ddf3fe179e2444e1444599bfec9407a6b19`. |
| Turn-tail patch | `glmtail.patch`, SHA-256 `4e939f1faea365381586cfcb8959f1cbc7e60d99894430d8288138b24c4795ec`. |
| Measured local image | Docker image ID `sha256:2b2a2d9cee7ab07be7b035f21fdb6eceda55947d63c2f1fe0ea3f8572b106413`; `g6m4_flash-int4` SHA-256 `2ac0f69fc7a80f382534a5a84ee629e2cc0c10f052b9bd8904a0ceb9b2c4b7d4`. |

The November 24 settings run ([results/2026-11-24-gx10-skill](results/2026-11-24-gx10-skill/README.md)) followed [0xSero](https://github.com/0xSero)'s [inference-optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill) (commit `fda968e`); its method and its `bench.py` ran unchanged on the GB10.

The patches include context from GR8, and the launch options and cache configuration follow KindlingAI's single-Spark recipe. Both upstream repositories carry the same MIT notice, reproduced in [GR8-LICENSE.txt](GR8-LICENSE.txt). The benchmark's separate attribution is in [bench/README.md](bench/README.md). Model files and pretrained drafter weights download from their respective repositories on first boot.
