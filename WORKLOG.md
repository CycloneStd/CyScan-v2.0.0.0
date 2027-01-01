# CyScan work log

For review, and so that anyone (or any AI model) can pick up from here. Newest entry first below the status.
Rule from the project owner: every change made or planned is described in this file.

## Current status

Goal: product video in, true-to-size 3D model out. Deadline: about 2027-01-07.
The RTX 5050 machine is only available from Thursday 2027-01-07, so the plan must not depend on it.

| Stage | Command | Code | Tried on real data |
|---|---|---|---|
| 1 Frame selection | `cyscan preprocess VIDEO` | done | yes, one chair video |
| 2 Depth and cameras (Depth Anything 3) | `cyscan depth RUN` | done | yes: DA3-BASE, 112 chair frames, 22 s on a Tesla T4 (7.4 GB); DA3-SMALL on CPU |
| 3 Masks (SAM 2) | `cyscan masks RUN` | done | yes: whole chair cut out, 112 frames, Tesla T4 |
| 4 Scale from the marker | `cyscan scale RUN` | done | NO (the chair video has no marker) |
| 5 Mesh and .glb export | `cyscan mesh RUN` | done | shape only (invented scale), also from the splat's depth |
| 6 Gaussian splat (run it before the mesh) | `cyscan splat RUN` | done | yes: 112 chair frames on a Tesla T4, 89,999 splats, 4 minutes |
| 7 USDZ export | none | not started | - |
| Web viewer and quality report | `cyscan view RUN --serve` | done | yes, in desktop Chrome; AR not tried on a phone |
| Everything in one command | `cyscan run VIDEO` | done | NO (order of steps tested only) |

## Next steps

1. Done 2026-12-31: DA3-SMALL runs on the laptop CPU.
2. Try more frames, higher `process_res`, DA3-BASE (542 MB download), and lower `conf_drop_percent` to keep thin parts.
3. Owner records a new video with the marker (`cyscan_workspace/marker/`), planned for the morning of 2027-01-01.
4. Run all stages on it, compare the size with a ruler, tune the `mesh:` section of `cyscan/configs/default.yaml`.
5. Done 2026-12-31: `cyscan masks`; the mesh stage uses the masks.
6. Better meshes: more frames, thin parts, cleaner edges.
7. `cyscan splat` was tried and its depth improves the mesh. Next: look at its viewer in a browser, then add `splat` to `cyscan run` (skip it without a GPU). Older Scan3D code is in `../scan-to-3d-Poc`: READ ONLY, for its splat settings, Colab workflow, splat cleanup and viewer. Never copy it in or edit it.
8. Clothing: start with garments that stay still (on a mannequin or hanger, or laid flat).

### Scope (agreed with the owner on 2026-12-31)

- In: video to scaled .glb, background removal, quality report with preview pictures, mobile web viewer with AR, one
  command for everything, 2-3 demo objects, Gaussian splats, clothing. As realistic as possible.
- Out (the owner's team does these): seller accounts, marketplace, job queue, cloud backend.
- Audience: a teacher/mentor, who should see a finished pipeline. Not a live demo.
- Vision document: `CyScan_v2_Project_Description.md`.

## Known problems and risks

- The default model is DA3-BASE (542 MB), not downloaded yet. On this laptop pass the CPU settings with `--config`.
- AR needs the viewer on a public https address and a real phone; not tested.
- The scale stage has only been tested on synthetic data.
- Without masks, the floor and background are removed only by the box `mesh.region_min_m` / `region_max_m`.
- Fusion makes objects slightly too big: up to 1.6 cm on a simulated 30 cm box.
- Thin parts are lost when the mesh is made from the depth stage alone. With the splat's depth they mostly come back, but
  the back bars are still ragged and one rear leg is incomplete. Without a GPU there is no splat, so no such gain.
- SECURITY: commits `ac6b9c2` and `fb07b51`, found on GitHub's `phase-1-preprocess`, contain malware
  (`utils/session.py`). Never check out or run `backup/suspicious-commit-2026-12-04`. No current branch contains it.
  Still to do by the owner: revoke GitHub keys and tokens, 2FA, block force-pushes, check other computers used.

## How to use the free Colab GPU

- The `colab` CLI is signed in. The account has 0 compute units, but `colab new -s NAME --gpu T4` gave a free T4.
- ALWAYS stop it afterwards: `colab stop -s NAME`. Free sessions can be cut off at any time.
- Transfers are slow, downloads most of all: keep big files on the VM and fetch only small results.
- The VM also needs `pip install addict plyfile trimesh`. Ignore "socket is already closed" just after `new`: retry.

## Log

### 2027-01-01 (Claude, Opus 5.6) - committed on `dev/phase-4-geometry` for a pull request into `main`

- All 400 tests pass on the laptop. They use stand-ins for the AI models and the GPU training.
- The bundled viewer libraries (model-viewer, Spark, three.js) match the files published on npm, by SHA-256.
- Result of the splat trial (finished 2026-12-31, 23:53; 112 frames, Tesla T4): 89,999 splats, training 224 s. PSNR on unseen
  photos 14.0 dB on the whole object, 18.5 dB inside its outline; training photos 16.8 and 22.2 dB. Still low on outlines.
- CONFIRMED by `splat_mesh.png` (invented scale): the splat's depth brings back the legs and most of the back bars.
- No Colab session was running any more when checked.
- `environment.yml` lists only Python and pip: a new computer cannot be set up from it yet.

### 2026-12-31, near midnight (Claude, Opus 5.6)

- New stage `cyscan masks` (`stages/masks/`: `locate.py` finds the object in 3D, `sam2_adapter.py`, `stage.py`), connected to
  the mesh stage (`mesh.use_masks`) and to `cyscan run`. New dependency: transformers 5.27.1, from conda-forge.
- The masks remove floor and background from the mesh, but thin bars and legs are STILL missing from it (picture
  `masked_mesh.png`: 12 frames, DA3-SMALL, invented scale). So the background was not the cause.
- New stage `cyscan splat` (`stages/splat/`). It also saves the depth it renders and its corrected cameras, and the mesh stage
  uses those if they exist (`mesh.use_splat`). Idea, NOT yet confirmed: this brings the thin parts back.
- Why the first splat scored low (measured on `splat_try1.jpg`): 18-23 dB inside the object, 8-14 dB on thin parts and
  outlines, and the unseen photos were shifted by up to about 2 px of the small preview, because their cameras had not
  been corrected. Now cameras are corrected faster, and the held-out ones are aligned before scoring. Scores from before
  and after this change can therefore not be compared directly.
- Limit found: with 12 frames and DA3-SMALL (laptop) only the seat was located, so the masks lost bars and legs, and the
  stage's warning did not say why. Looking at every pixel helps a little (`PIXEL_STEP`). With DA3-BASE and 112 frames
  the whole chair is found. ALWAYS LOOK at the masks. On the laptop CPU, 12 masks take about 2 minutes.
- Viewer: "Realistic view" (splat, Spark 2.5.0 + three.js 0.180.0, both MIT, bundled) next to the 3D model. Works for runs
  with only a splat. Not yet looked at in a browser.
- `test_config.py`: the example of an unknown section was "splat", which now exists; changed to "marketplace".

### 2026-12-31, late evening (Claude, Opus 5.6)

- `depth.max_frames` (default 112): thins frames out evenly when there are too many for the GPU's memory.
- `da3_adapter.suitable_precision`: DA3 chose bfloat16 on the T4, which only emulates it, and then asked for up to
  390 GB. It now takes its float16 path on such cards. Before this fix, 48 frames already failed on a T4.
- Mask experiment, scripts in `cyscan_workspace/experiments/2026-12-31_masks_and_splat/`: finds the floor plane, takes the
  3D piece above the floor nearest to where the cameras look, and prompts SAM 2.1 small (Apache 2.0) with a box plus 6
  points from it. Whole chair cut out without clicks (25 s for 112 frames). A box without points lost the cushion.
- Splat experiment (`splat.py`, same folder): gsplat 1.5.3 on the T4, only the cut-out chair, starting from the depth
  points, 7000 steps, small camera corrections. 121,559 splats, 28.7 MB .ply. Training took about 4 minutes, but building
  gsplat's CUDA code took 13 minutes first: look for a way to reuse that build.
  Score on the object: 14.8 dB on training views, 13.5 dB on unseen views. That is low, although the pictures look very
  good (`splat_try1.jpg`: top = real unseen photos, bottom = splat). Probable cause, not verified: thin parts a pixel or
  two off. All test views lie close to training views; views from behind the chair were never filmed.
- Licences read: SAM 2 and gsplat are Apache 2.0, the Spark splat viewer is MIT.

### 2026-12-31 (Claude, Opus 5.6)

Environment (`cyscan` conda env):
- Replaced the pip copies of numpy, PyYAML, click, idna, Jinja2, MarkupSafe and typing_extensions with
  conda-forge ones, and installed PyTorch 2.6.0 (CPU), torchvision and helpers from conda-forge.
- The package lists from before are in `cyscan_workspace/env_backup/`.
- Do NOT `pip install` DA3 with its dependencies: it demands numpy<2 and would downgrade the env. Use `--no-deps`.
- `cyscan_workspace/models/DA3-SMALL/`: DA3-SMALL weights, revision `e08cab65`. The connection is slow and drops;
  the download was resumed and its SHA-256 matches Hugging Face.
- DA3 code: commit `3d835ec`, checksums verified, kept in `cyscan_workspace/third_party/`, installed with `--no-deps`.
- addict, matplotlib-base and scipy (needed by DA3) were installed from conda-forge.
- Licences read: the DA3 code licence file is Apache 2.0, and so are the DA3-SMALL and DA3-BASE model cards.

First real depth run (pictures and settings in `cyscan_workspace/first_real_run_2026-12-31/`):
- 12 frames at `process_res: 336` took 12 s on the CPU, with no contract warnings and a smooth camera arc.
  12 frames at 504 did not finish in 100 s (before the precision fix below).
- Depth is z-depth, confidence starts at 1, camera poses arrive as 3x4 (the adapter handles it).
- `chair_FAKE_SCALE.glb` is a trial mesh. Its size is INVENTED (cushion assumed 47 cm high): never quote it.
- To repeat: `HF_HUB_OFFLINE=1 cyscan depth RUN --config cyscan_workspace/first_real_run_2026-12-31/cpu_small.yaml`

Findings from reading the DA3 code:
- Its default resize does not crop, so `scale_intrinsics` is right. It loads images as RGB, so colours are not swapped.

Code (viewer and one-command run):
- `stages/export_viewer.py`, `cyscan/viewer/`: page with the 3D model, quality report and 4 capture photos, written to
  `07_exports/viewer/`. Uses model-viewer 4.4.0 (Apache 2.0, bundled, checksum verified), so it works offline.
- `mesh.json` has a new `scale_status`: "scale-calibrated" only if scale.json holds a marker fit, otherwise "unscaled".
  An unscaled model shows no size and offers no AR.
- `cli.py`: `cyscan view` and `cyscan run`. Tests: `test_viewer.py`.

Code:
- `stages/depth/da3_adapter.py`: placeholders for evo, moviepy and pycolmap. DA3 imports them at start but CyScan never
  uses them. evo is believed to be GPL (not verified), so do not add it to a commercial product without checking.
- `da3_adapter.py` also ignores DA3's half precision on the CPU only, where it was nearly twice as slow.
- `stages/geometry/mesh.py`: new mesh stage. `stages/geometry/glb.py`: own .glb writer, because the file Open3D
  wrote could not be read back in a quick test.
- `cli.py`, `config.py`, `configs/default.yaml`: the `cyscan mesh` command and its `mesh:` settings.
- `scripts/make_marker.py`: makes the marker as an A4 PDF (10 cm) and as a PNG for a screen.
- Tests: `test_glb.py`, `test_mesh_stage.py`, additions to `test_config.py`. Docs: `data_contracts.md`.
- `test_frame_quality_real.py` was already modified before this session (only a missing final newline).
