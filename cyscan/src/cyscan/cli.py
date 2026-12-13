"""Command-line entry point: `cyscan preprocess VIDEO` and `cyscan depth RUN`."""

import argparse
import logging
import sys
from pathlib import Path

from cyscan import paths
from cyscan.config import ConfigError, load_config
from cyscan.logging_setup import setup_logging, shutdown_logging
from cyscan.run import create_run, load_run
from cyscan.stages.depth.contract import STAGE_DIR as DEPTH_STAGE_DIR
from cyscan.stages.depth.contract import DepthContractError
from cyscan.stages.depth.da3_adapter import load_da3
from cyscan.stages.depth.stage import DepthStageError, run_depth
from cyscan.stages.preprocess.frame_selection import SelectionError
from cyscan.stages.preprocess.stage import STAGE_DIR, run_preprocess
from cyscan.stages.preprocess.video_info import VideoError

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cyscan",
        description="CyScan: video-to-3D product digitization",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    preprocess = commands.add_parser(
        "preprocess",
        help="select the best frames from a product video",
    )
    preprocess.add_argument("video", type=Path, help="path to the product video")
    preprocess.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML file whose values override configs/default.yaml",
    )

    depth = commands.add_parser(
        "depth",
        help="estimate depth and camera poses for the frames of a run",
    )
    depth.add_argument(
        "run",
        help="a run id, the word 'latest', or the path of a run folder",
    )
    depth.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML file whose values override configs/default.yaml",
    )
    return parser


def preprocess_command(args) -> int:
    try:
        config = load_config(args.config)
        paths.ensure_workspace()
        run = create_run(args.video, config)
    except (ConfigError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    setup_logging(run.logs_dir)
    try:
        document = run_preprocess(args.video, config, run)
    except (VideoError, SelectionError, OSError) as error:
        logger.error("Preprocessing failed: %s", error)
        logger.error("Run folder (with logs): %s", run.root)
        return 1
    finally:
        shutdown_logging()

    summary = document["summary"]
    print(f"Run folder:   {run.root}")
    print(f"Frames saved: {run.root / STAGE_DIR}")
    print(
        f"Frames kept:  {summary['frames_kept']} of {summary['frames_in_video']} "
        f"({summary['dropped_blurry']} blurry and "
        f"{summary['dropped_redundant']} near-duplicates dropped)"
    )
    print(f"Time:         {summary['elapsed_s']} s")
    return 0


def depth_command(args) -> int:
    try:
        config = load_config(args.config)
        run = load_run(args.run)
        run.logs_dir.mkdir(exist_ok=True)
    except (ConfigError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    setup_logging(run.logs_dir)
    try:
        predict, info = load_da3(config.depth)
        document = run_depth(run, predict, info)
    except (DepthStageError, DepthContractError, OSError) as error:
        logger.error("Depth stage failed: %s", error)
        logger.error("Run folder (with logs): %s", run.root)
        return 1
    finally:
        shutdown_logging()

    model, size = document["model"], document["depth_image_size"]
    print(f"Run folder:   {run.root}")
    print(f"Depth saved:  {run.root / DEPTH_STAGE_DIR}")
    print(
        f"Model:        {model['name']} on {model['device']} "
        f"({model['license']}, {model['scale']} scale)"
    )
    print(
        f"Frames:       {document['source']['frame_count']} "
        f"(depth maps {size['width']}x{size['height']})"
    )
    print(f"Warnings:     {len(document['checks']['warnings'])}")
    peak = document["model_run"].get("peak_gpu_memory_bytes")
    if peak:
        print(f"Peak GPU memory: {peak / 1024 ** 3:.2f} GiB")
    print(
        f"Time:         {document['timing']['predict_s']} s in the model, "
        f"{document['timing']['total_s']} s in total"
    )
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "preprocess": preprocess_command,
        "depth": depth_command,
    }
    return handlers[args.command](args)
