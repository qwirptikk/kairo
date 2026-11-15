"""Журнал KAIRO.

По умолчанию пишутся только серьёзные ошибки (ERROR и выше) — как в ТЗ.
С --debug пишется всё (DEBUG), удобно на время разработки.
Файл: ~/.local/state/kairo/kairo.log, с ротацией (3 файла по 1 МБ).
В консоль выводятся только предупреждения и ошибки, чтобы не мешать диалогу.
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import paths


def setup_logging(debug: bool = False, log_dir: Path | None = None) -> Path:
    log_dir = log_dir or paths.state_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "kairo.log"

    root = logging.getLogger("kairo")
    root.setLevel(logging.DEBUG if debug else logging.ERROR)
    root.handlers.clear()
    root.propagate = False

    fh = RotatingFileHandler(log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    root.addHandler(ch)
    return log_file
