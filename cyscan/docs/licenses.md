# Models and licenses

Rule: check the license before downloading any checkpoint, and record it here. CyScan is intended
for commercial use, so only commercial-friendly licenses may be used in the product pipeline.

Status: README-ONLY = taken from the project's README table, not yet confirmed from the license
file or the model card. TODO = not checked yet.

| Component | Checkpoint | License | Commercial use | Status | Notes |
|---|---|---|---|---|---|
| Depth Anything 3 | DA3-BASE (0.12B) | Apache 2.0 | Yes | MODEL CARD, read 2026-12-31 | Chosen main model. Estimates depth and poses. Check whether a -1.1 retrained Base exists. |
| Depth Anything 3 | DA3-SMALL (0.08B) | Apache 2.0 | Yes | MODEL CARD, read 2026-12-31 | For laptop CPU smoke tests. |
| Depth Anything 3 | DA3-LARGE, DA3-GIANT, DA3NESTED-GIANT-LARGE (and -1.1) | CC BY-NC 4.0 | NO | README-ONLY | Research comparison only. Never in the product pipeline. |
| Depth Anything 3 | DA3METRIC-LARGE, DA3MONO-LARGE | Apache 2.0 | Yes | README-ONLY | Single-image models: no camera poses. |
| Depth Anything 3 | source code (repository) | Apache 2.0 | Yes | LICENSE FILE, read 2026-12-31 | Commit 3d835ec. |
| model-viewer | 4.4.0 | Apache 2.0 | Yes | LICENSE FILE, read 2026-12-31 | Web viewer, bundled in cyscan/viewer/ with its license. |
| evo | | GPL? | ? | TODO | Imported by DA3, not needed by CyScan and not installed: da3_adapter supplies a placeholder. |
| DA3-Streaming | loop-closure model (SALAD) | ? | ? | TODO | Only if streaming is adopted. |
| SAM 2 | sam2.1-hiera-small | Apache 2.0 | Yes | LICENSE FILE and model card, read 2026-12-31 | Masks. |
| gsplat | 1.5.3 | Apache 2.0 | Yes | LICENSE FILE, read 2026-12-31 | Splat training. |
| Spark | 2.5.0 | MIT | Yes | LICENSE FILE, read 2026-12-31 | Splat viewer, bundled in cyscan/viewer/splat/ with its license. |
| three.js | 0.180.0 | MIT | Yes | PACKAGE METADATA, license file bundled | Needed by Spark, bundled in cyscan/viewer/splat/. |
| VGGT | | ? | ? | TODO | Only if used as a fallback. |
| Open3D | 0.20.0 (installed with --no-deps) | MIT | Yes | PACKAGE METADATA | Read from the installed package's metadata ('pip show open3d') the license file itself is not read. |

Verified source for the DA3 rows: the project README model-card table
(github.com/ByteDance-Seed/Depth-Anything-3), read on 2026-12-04.


Enforcement: `da3_adapter.KNOWN_CHECKPOINTS` refuses any checkpoint that is not listed there, and any
non-commercial checkpoint unless `depth.allow_noncommercial` is set to true in a config override.

Second read of the DA3 README: DA3-BASE and DA3-SMALL are listed as Apache 2.0 and have no "-1.1"
variants. Their Hugging Face ids are depth-anything/DA3-BASE and depth-anything/DA3-SMALL. The "-1.1"
variants exist only for LARGE, GIANT and NESTED (all CC BY-NC 4.0); they are not in
da3_adapter.KNOWN_CHECKPOINTS, so they would be refused. The model card and license file of DA3-BASE
have still not been read: do that before the first download.

Open question: the README does not say whether the original DA3-BASE has the training bug that the
"-1.1" retrained versions of the larger models fixed.
