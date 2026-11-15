"""Управление процессом llama-server: запуск, ожидание готовности, остановка.

KAIRO запускает сервер сам и гасит его при выходе. Вывод сервера пишется
в отдельный файл (~/.local/state/kairo/llama-server.log), чтобы при проблемах
было где посмотреть, что случилось.
"""

import asyncio
import logging
import time
from pathlib import Path

import httpx

from ..config import LLMConfig

log = logging.getLogger("kairo.ai.server")


class ServerError(Exception):
    pass


class LlamaServer:
    def __init__(self, cfg: LLMConfig, log_path: Path):
        self.cfg = cfg
        self.log_path = log_path
        self.proc: asyncio.subprocess.Process | None = None
        self._log_file = None

    @property
    def base_url(self) -> str:
        return "http://%s:%d" % (self.cfg.host, self.cfg.port)

    def command(self) -> list[str]:
        c = self.cfg
        return [str(c.server_path), "-m", str(c.model_path),
                "-t", str(c.threads), "-c", str(c.ctx_size), "-ngl", "0", "-np", "1",
                "--jinja", "--reasoning", "off",
                "--host", c.host, "--port", str(c.port)]

    async def start(self) -> None:
        c = self.cfg
        if c.server_path is None or not c.server_path.is_file():
            raise ServerError("llama-server не найден: %s" % c.server_path)
        if c.model_path is None or not c.model_path.is_file():
            raise ServerError("модель не найдена: %s" % c.model_path)
        if await self._healthy():
            raise ServerError("порт %d уже занят другим сервером — останови его или поменяй [llm] port"
                              % c.port)

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "w", encoding="utf-8")
        log.debug("Запуск: %s", " ".join(self.command()))
        self.proc = await asyncio.create_subprocess_exec(
            *self.command(), stdout=self._log_file, stderr=asyncio.subprocess.STDOUT)

        deadline = time.monotonic() + c.startup_timeout
        while time.monotonic() < deadline:
            if self.proc.returncode is not None:
                await self._cleanup()
                raise ServerError("llama-server завершился при запуске (код %s), смотри %s"
                                  % (self.proc.returncode, self.log_path))
            if await self._healthy():
                log.debug("llama-server готов (pid %d)", self.proc.pid)
                return
            await asyncio.sleep(0.5)
        await self.stop()
        raise ServerError("llama-server не загрузил модель за %.0f с, смотри %s"
                          % (c.startup_timeout, self.log_path))

    async def _healthy(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(self.base_url + "/health")
                return r.status_code == 200 and r.json().get("status") == "ok"
        except (httpx.HTTPError, ValueError):
            return False

    async def stop(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            log.debug("Остановка llama-server")
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=10)
            except asyncio.TimeoutError:
                log.error("llama-server не завершился за 10 с, принудительная остановка")
                self.proc.kill()
                await self.proc.wait()
        await self._cleanup()

    async def _cleanup(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *exc):
        await self.stop()
