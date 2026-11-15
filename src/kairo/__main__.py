"""Точка входа: python -m kairo"""

import argparse
import logging
import sys

from . import __version__, paths
from .config import ConfigError, load_config
from .log import setup_logging

log = logging.getLogger("kairo")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kairo", description="KAIRO — персональный ассистент")
    ap.add_argument("--config", help="путь к config.toml (по умолчанию %s)" % paths.config_file())
    ap.add_argument("--debug", action="store_true", help="подробный журнал")
    ap.add_argument("--version", action="version", version="KAIRO %s" % __version__)
    args = ap.parse_args(argv)

    log_file = setup_logging(debug=args.debug)
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print("Ошибка конфига: %s" % e, file=sys.stderr)
        return 2

    log.debug("Старт KAIRO %s, конфиг: %s", __version__, cfg.source)
    print("KAIRO %s" % __version__)
    print("  конфиг: %s" % (cfg.source or "не найден, значения по умолчанию"))
    print("  журнал: %s" % log_file)

    problems = []
    if cfg.llm.start_server:
        if cfg.llm.server_path is None or not cfg.llm.server_path.is_file():
            problems.append("llama-server не найден: [llm] server_path = %s" % cfg.llm.server_path)
        if cfg.llm.model_path is None or not cfg.llm.model_path.is_file():
            problems.append("модель не найдена: [llm] model_path = %s" % cfg.llm.model_path)
    for p in problems:
        print("  ⚠ %s" % p)
    if not problems:
        print("  модель: %s" % (cfg.llm.model_path if cfg.llm.start_server
                                else "внешний сервер %s:%d" % (cfg.llm.host, cfg.llm.port)))
        print("Каркас готов. Диалог появится на шаге 1.3.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
