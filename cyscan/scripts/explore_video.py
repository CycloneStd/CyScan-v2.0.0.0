import argparse
import csv
import os
import time
from dataclasses import replace

import cv2
import numpy as np

from cyscan.config import load_config
from cyscan.stages.preprocess.frame_quality import thumbnail_difference
from cyscan.stages.preprocess.frame_reader import iter_frames
from cyscan.stages.preprocess.frame_selection import choose_frames, measure_frames
from cyscan.stages.preprocess.video_info import probe_video

PERCENTILE_LABELS = "min / 25% / median / 75% / 95% / max"


def spread(values, fmt) -> str:
    numbers = np.percentile(values, [0, 25, 50, 75, 95, 100])
    return " / ".join(format(v, fmt) for v in numbers)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--csv", help="write every frame's numbers to this CSV file")
    parser.add_argument("--save-lowest", type=int, default=0, metavar="N",
                        help="save the N least sharp frames (and one typical frame) as PNG files")
    parser.add_argument("--out", default="/tmp/cyscan_explore", help="folder for --save-lowest")
    args = parser.parse_args()

    base = load_config().preprocess
    info = probe_video(args.video)
    width, height = info.display_size
    print(f"Video: {info.codec}, stored {info.width}x{info.height}, shown {width}x{height} "
          f"(rotation {info.rotation_deg}), {info.fps:.2f} fps (nominal {info.nominal_fps:.2f}), "
          f"{info.duration_s:.2f} s, {info.frame_count} frames "
          f"({'exact' if info.frame_count_exact else 'estimated'})")

    start = time.monotonic()
    m = measure_frames(iter_frames(info))
    elapsed = time.monotonic() - start
    count = len(m.sharpness)
    print(f"Measured {count} frames in {elapsed:.1f} s ({elapsed / info.duration_s:.2f} s per second of video)")
    if count < 2:
        print("Too few frames to analyse.")
        return 1

    sharp = np.array(m.sharpness)
    print(f"\nSharpness  {PERCENTILE_LABELS}:\n  {spread(sharp, '.0f')}")
    print(f"  the least sharp frame is {sharp.min() / np.median(sharp):.2f} x the median")

    diffs = np.array([thumbnail_difference(a, b) for a, b in zip(m.thumbnails, m.thumbnails[1:])])
    print(f"\nDifference between neighbouring frames  {PERCENTILE_LABELS}:\n  {spread(diffs, '.4f')}")
    from_first = [thumbnail_difference(m.thumbnails[0], t) for t in m.thumbnails]
    print(f"  the largest difference between the first frame and any other frame: {max(from_first):.3f}")

    print(f"\nHow many frames each min_change keeps (blur_ratio {base.blur_ratio}):")
    for min_change in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12):
        result = choose_frames(m, replace(base, min_change=min_change, min_selected_frames=1))
        print(f"  min_change {min_change:.2f} -> kept {len(result.selected):4d} | "
              f"blurry {len(result.blurry):4d} | near-duplicate {len(result.redundant):4d}")

    print(f"\nHow many frames each blur_ratio drops as blurry (min_change {base.min_change}):")
    for blur_ratio in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        result = choose_frames(m, replace(base, blur_ratio=blur_ratio, min_selected_frames=1))
        print(f"  blur_ratio {blur_ratio:.1f} -> kept {len(result.selected):4d} | "
              f"blurry {len(result.blurry):4d} | near-duplicate {len(result.redundant):4d}")

    print("\nThe 8 least sharp frames:")
    for i in np.argsort(sharp)[:8]:
        print(f"  frame {int(i):5d}  at {m.timestamps[int(i)]:7.2f} s  sharpness {sharp[int(i)]:8.1f}")

    if args.csv:
        with open(args.csv, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["index", "timestamp_s", "sharpness", "diff_from_previous"])
            for i in range(count):
                writer.writerow([i, m.timestamps[i], m.sharpness[i], "" if i == 0 else diffs[i - 1]])
        print(f"\nPer-frame numbers written to {args.csv}")

    if args.save_lowest > 0:
        labels = {int(i): "lowest" for i in np.argsort(sharp)[: args.save_lowest]}
        labels[int(np.argmin(np.abs(sharp - np.median(sharp))))] = "typical"
        os.makedirs(args.out, exist_ok=True)
        frames = iter_frames(info)
        try:
            for frame in frames:
                if frame.index in labels:
                    name = f"{labels[frame.index]}_{frame.index:06d}.png"
                    cv2.imwrite(os.path.join(args.out, name), frame.image)
                if frame.index >= max(labels):
                    break
        finally:
            frames.close()
        print(f"\nSaved {len(labels)} frames to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())