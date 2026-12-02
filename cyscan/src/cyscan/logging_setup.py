"""One logging setup for the whole project: same format, file plus terminal."""

import logging
import time
from pathlib import Path

LOGGER_NAME = "cyscan"
LOG_FILE_NAME = "cyscan.log"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def shutdown_logging() -> None:
    """Close and remove the handlers so log files are released."""
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def setup_logging(logs_dir: Path, level: int = logging.INFO) -> logging.Logger:
    """Send all 'cyscan.*' log messages to logs_dir/cyscan.log and to the terminal."""
    shutdown_logging()  # calling this twice must not duplicate every line

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False  # do not also pass messages to Python's root logger

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    formatter.converter = time.gmtime  # timestamps in UTC

    file_handler = logging.FileHandler(Path(logs_dir) / LOG_FILE_NAME, encoding="utf-8")
    console_handler = logging.StreamHandler()
    for handler in (file_handler, console_handler):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger