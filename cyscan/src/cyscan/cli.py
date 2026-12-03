"""Command-line entry point: `cyscan preprocess VIDEO`."""

import argparse
import logging
import sys
from pathlib import Path

from cyscan import paths
from cyscan.config import ConfigError, load_config
from cyscan.logging_setup import setup_logging, shutdown_logging
from cyscan.run import create_run
from cyscan.stages.preprocess.frame_selection import SelectionError
from cyscan.stages.preprocess.stage import STAGE_DIR, run_preprocess
from cyscan.stages.preprocess.video_info import VideoError

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cyscan", description="CyScan: video-to-3D product digitization")
    commands = parser.add_subparsers(dest="command", required=True)

    preprocess = commands.add_parser("preprocess", help="select the best frames from a product video")
    preprocess.add_argument("video", type=Path, help="path to the product video")
    preprocess.add_argument(
        "--config", type=Path, default=None,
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
        f"({summary['dropped_blurry']} blurry and {summary['dropped_redundant']} near-duplicates dropped)"
    )
    print(f"Time:         {summary['elapsed_s']} s")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"preprocess": preprocess_command}
    return handlers[args.command](args)
