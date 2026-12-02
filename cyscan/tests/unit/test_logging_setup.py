import logging
import re

import pytest

from cyscan.logging_setup import LOG_FILE_NAME, setup_logging, shutdown_logging


@pytest.fixture(autouse=True)
def clean_logging():
    yield
    shutdown_logging()  # release the log file so tests cannot affect each other


def test_message_is_written_to_the_file_in_the_expected_format(tmp_path):
    setup_logging(tmp_path)
    logging.getLogger("cyscan.stages.demo").info("hello")
    line = (tmp_path / LOG_FILE_NAME).read_text().strip()
    pattern = r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \| INFO     \| cyscan\.stages\.demo \| hello"
    assert re.fullmatch(pattern, line)


def test_debug_messages_only_appear_when_level_is_debug(tmp_path):
    setup_logging(tmp_path, level=logging.INFO)
    logging.getLogger("cyscan.demo").debug("hidden")
    assert "hidden" not in (tmp_path / LOG_FILE_NAME).read_text()

    setup_logging(tmp_path, level=logging.DEBUG)
    logging.getLogger("cyscan.demo").debug("visible")
    assert "visible" in (tmp_path / LOG_FILE_NAME).read_text()


def test_calling_setup_twice_does_not_duplicate_lines(tmp_path):
    setup_logging(tmp_path)
    setup_logging(tmp_path)
    logging.getLogger("cyscan.demo").info("once")
    assert (tmp_path / LOG_FILE_NAME).read_text().count("once") == 1


def test_message_also_goes_to_the_terminal(tmp_path, capsys):
    setup_logging(tmp_path)
    logging.getLogger("cyscan.demo").warning("heads up")
    assert "heads up" in capsys.readouterr().err


def test_missing_log_folder_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        setup_logging(tmp_path / "does_not_exist")