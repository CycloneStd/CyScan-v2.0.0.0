# Phase 2B: the GPU session

Goal: run the real Depth Anything 3 (DA3-BASE) on the frames of an existing run, on the school RTX 5050
machine, and check the output with your own eyes.

Rules: do the steps in order. If a step fails, stop, keep the full error text, and do not work around it.
Everything marked RECORD goes into the notes you bring back.

## A. Before leaving your own laptop
1. Make sure the code is on GitHub, or put it on a USB stick.
   - `git status -sb` : the first line must not say "ahead". If it does, run `git push`.
   - Without internet at the school, copy the tracked code (no data, no environment) to the stick:
     `git archive --format=tar -o /media/$USER/STICK/cyscan_code.tar HEAD`
2. Copy the run to the stick (231 MB of frames and logs):
   `cp -r cyscan_workspace/runs/20261203-131105_940cc2 /media/$USER/STICK/`
   (Replace STICK with the name of your stick; `ls /media/$USER` shows it.)

## B. Machine facts (RECORD all of it)
```
nvidia-smi
cat /etc/os-release | head -3
df -h ~
python3 --version
conda --version
curl -sI https://huggingface.co | head -1
```
- nvidia-smi: the card, its memory (VRAM) and the driver version.
- curl: should print a status line such as `HTTP/2 200`. If it prints nothing, the machine cannot
  reach the site where the model weights live, and we need another plan (download elsewhere, copy by USB).

## C. A clean Python environment
```
conda create -n cyscan-gpu python=3.11 -y
conda activate cyscan-gpu
```
No conda? Tell me, and use `python3 -m venv ~/cyscan-gpu && source ~/cyscan-gpu/bin/activate` instead.

## D. PyTorch that supports the RTX 5050
An RTX 5050 needs a PyTorch build made for CUDA 12.8 or newer. Open the "Get Started" page on
pytorch.org, choose: Stable, Linux, Pip, Python, and the newest CUDA that is 12.8 or higher, and copy
the install command it shows. RECORD the exact command, and paste it to me before running it.

Then check that PyTorch can really run on the card:
```
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); print(torch.cuda.get_arch_list()); x = torch.randn(1000, 1000, device='cuda'); print((x @ x).sum().item())"
```
Expected: `True`, a capability of `(12, 0)`, an arch list containing `sm_120`, and a number at the end.
A "no kernel image" error means this PyTorch build does not support the card: stop here.

## E. Depth Anything 3 itself
```
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
cd Depth-Anything-3
git rev-parse HEAD
```
RECORD the hash that `git rev-parse` prints: it pins the DA3 version.
```
pip install xformers
```
Now RE-RUN the PyTorch check from step D. Installing xformers can replace your PyTorch with a different
build. If the check now fails, stop and tell me what `pip list | grep -i -E "torch|xformers"` prints.
```
pip install -e .
da3 auto assets/examples/SOH --export-format glb --export-dir /tmp/da3_official_test --model-dir depth-anything/DA3-BASE
```
This is the project's own example, with the project's own tool. The first time, it downloads the DA3-BASE
weights (about 0.12 billion numbers; I have not checked the file size). When it works, RECORD the model
version that was downloaded:
```
ls ~/.cache/huggingface/hub/models--depth-anything--DA3-BASE/snapshots/
```
If the official example fails, the problem is the installation, not CyScan.

## F. CyScan on this machine
```
cd ~
mkdir cyscan && tar -xf /media/$USER/STICK/cyscan_code.tar -C cyscan
cd cyscan
pip install -e ".[dev]"
pip list | grep -i -E "numpy|torch|xformers"
```
RECORD the numpy line. If pip reports a version conflict between CyScan and DA3, stop and paste it.
```
sudo apt install -y ffmpeg
pytest -q
```
Expected: 262 passed. (The tests need ffmpeg; the depth stage itself does not.)
```
mkdir -p cyscan_workspace/runs
cp -r /media/$USER/STICK/20261203-131105_940cc2 cyscan_workspace/runs/
```

## G. Two checks of the real model, before the real run

1. Does it return what the contract expects, and in which colour order does it see our images?
```
python - <<'EOF'
import cv2, numpy as np
from depth_anything_3.api import DepthAnything3

paths = []
for i in range(3):
    image = np.zeros((300, 400, 3), np.uint8)
    image[:] = (0, 0, 255)                      # pure red (OpenCV writes blue, green, red)
    cv2.imwrite(f"/tmp/red_{i}.png", image)
    paths.append(f"/tmp/red_{i}.png")

model = DepthAnything3.from_pretrained("depth-anything/DA3-BASE").to("cuda")
prediction = model.inference(paths)
for name in ("depth", "conf", "extrinsics", "intrinsics", "processed_images"):
    value = getattr(prediction, name)
    print(name, value.shape, value.dtype)
print("processed_images mean (R, G, B):", prediction.processed_images.reshape(-1, 3).mean(axis=0))
EOF
```
   Expected: the colour line is close to `255 0 0`. If it is close to `0 0 255`, red and blue are swapped
   somewhere: stop. RECORD the five shape lines: they settle the 3x4 versus 4x4 question.

## H. The real run
```
cyscan depth 20261203-131105_940cc2
python -m cyscan.stages.depth.preview 20261203-131105_940cc2 --out ~/depth_preview
```
RECORD everything the first command prints (it includes peak GPU memory and the time).
If it runs out of memory, do not change code. Try, one at a time, and RECORD which one works:
- a smaller `depth.process_res` (for example 392) in a config override file, or
- fewer frames: run `cyscan preprocess` again with `preprocess.min_change: 0.05`.

## I. Look at the pictures
Open `~/depth_preview/preview_*.png` and `camera_path.png`. Each preview shows the frame, its depth
(red = near) and its confidence.
- Good: the chair is nearer (warmer) than the floor and the boxes behind it, and the depth varies
  smoothly. The camera path is a smooth partial arc: the video did not go all the way round the chair.
- Bad: depth that looks like random noise, or flat, or inverted. Suspect the weights did not load.
- Bad: a camera path that is a straight line, a tangle, or jumps.

## J. Bring back
Copy to the USB stick: the notes (every RECORD item), `~/depth_preview/`, and the run's
`02_depth/depth.json` and `02_depth/cameras.json`.