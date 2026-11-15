"""Точка входа: python -m kairo"""

import argparse
import asyncio
import logging
import sys
import time

from . import __version__, paths
from .ai.client import LLMError, OpenAICompatClient
from .ai.server import LlamaServer, ServerError
from .config import Config, ConfigError, load_config
from .log import setup_logging

log = logging.getLogger("kairo")


def check(cfg: Config) -> list[str]:
    problems = []
    if cfg.llm.start_server:
        if cfg.llm.server_path is None or not cfg.llm.server_path.is_file():
            problems.append("llama-server не найден: [llm] server_path = %s" % cfg.llm.server_path)
        if cfg.llm.model_path is None or not cfg.llm.model_path.is_file():
            problems.append("модель не найдена: [llm] model_path = %s" % cfg.llm.model_path)
    return problems


async def ask(cfg: Config, question: str) -> int:
    """Временный режим шага 1.2: один вопрос, потоковый ответ."""
    server = LlamaServer(cfg.llm, paths.state_dir() / "llama-server.log") if cfg.llm.start_server else None
    client = OpenAICompatClient("http://%s:%d" % (cfg.llm.host, cfg.llm.port),
                                cfg.llm.temperature, cfg.llm.max_tokens)
    try:
        if server:
            print("Загружаю модель...", flush=True)
            t0 = time.monotonic()
            await server.start()
            print("Готово за %.1f с.\n" % (time.monotonic() - t0), flush=True)
        messages = [{"role": "system", "content": "Отвечай по-русски, коротко."},
                    {"role": "user", "content": question}]
        t0 = time.monotonic()
        first = None
        async for piece in client.stream(messages):
            if first is None:
                first = time.monotonic() - t0
            print(piece, end="", flush=True)
        print("\n\n(первый токен через %.1f с, всего %.1f с)" % (first or 0, time.monotonic() - t0))
        return 0
    except (ServerError, LLMError) as e:
        log.error("%s", e)
        return 1
    finally:
        await client.close()
        if server:
            await server.stop()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kairo", description="KAIRO — персональный ассистент")
    ap.add_argument("--config", help="путь к config.toml (по умолчанию %s)" % paths.config_file())
    ap.add_argument("--debug", action="store_true", help="подробный журнал")
    ap.add_argument("--ask", metavar="ВОПРОС", help="задать один вопрос модели (проверка шага 1.2)")
    ap.add_argument("--version", action="version", version="KAIRO %s" % __version__)
    args = ap.parse_args(argv)

    log_file = setup_logging(debug=args.debug)
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print("Ошибка конфига: %s" % e, file=sys.stderr)
        return 2
    log.debug("Старт KAIRO %s, конфиг: %s", __version__, cfg.source)

    problems = check(cfg)
    if args.ask is not None:
        if problems:
            for p in problems:
                print("⚠ %s" % p, file=sys.stderr)
            return 1
        try:
            return asyncio.run(ask(cfg, args.ask))
        except KeyboardInterrupt:
            return 130

    print("KAIRO %s" % __version__)
    print("  конфиг: %s" % (cfg.source or "не найден, значения по умолчанию"))
    print("  журнал: %s" % log_file)
    for p in problems:
        print("  ⚠ %s" % p)
    if not problems:
        print("  модель: %s" % (cfg.llm.model_path if cfg.llm.start_server
                                else "внешний сервер %s:%d" % (cfg.llm.host, cfg.llm.port)))
        print('Каркас готов. Проверка модели: python -m kairo --ask "Привет"')
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
