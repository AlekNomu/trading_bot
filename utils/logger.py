"""
Centralised logging setup.
Call get_logger(__name__) in every module.
"""
import logging
import sys
from pathlib import Path

from config import LOG_LEVEL, LOG_FILE, LOG_FORMAT, LOG_DATE_FMT

_initialized = False


def setup_logging() -> None:
    global _initialized
    if _initialized:
        return

    root = logging.getLogger()
    root.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))

    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FMT)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    root.addHandler(ch)

    # File handler
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(formatter)
    root.addHandler(fh)

    # Silence noisy third-party libs
    for lib in ("urllib3", "asyncio", "ccxt", "matplotlib.font_manager"):
        logging.getLogger(lib).setLevel(logging.WARNING)

    _initialized = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)
