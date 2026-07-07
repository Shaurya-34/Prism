"""Central logging for PRISM.

Writes to a rotating file at logs/prism.log (gitignored). The TUI can't print
to stdout while it owns the terminal, so a file is the reliable place for full
tracebacks and API error bodies that the UI only shows truncated.

    from logsetup import get_logger
    log = get_logger()
    log.info("started")
    log.exception("pipeline failed")   # inside an except: captures traceback
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_PATH = Path(__file__).with_name("logs") / "prism.log"

# Level via env: PRISM_LOG_LEVEL=DEBUG for verbose runs.
_LEVEL = getattr(logging, os.environ.get("PRISM_LOG_LEVEL", "INFO").upper(), logging.INFO)


def get_logger(name: str = "prism") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:          # already configured
        return logger
    logger.setLevel(_LEVEL)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        LOG_PATH, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    )
    logger.addHandler(handler)
    logger.propagate = False
    return logger
