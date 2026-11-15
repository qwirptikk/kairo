"""Клиент языковой модели через OpenAI-совместимый API (llama-server).

Два режима:
    chat()   — дождаться полного ответа (нужно для вызова инструментов);
    stream() — получать текст по кусочкам, по мере генерации
               (чтобы KAIRO начинал говорить, не дожидаясь конца ответа).

Интерфейс LLMBackend описывает, что нужно остальному KAIRO от модели.
Любая другая реализация (сервер на ПК с RX 9070, облако) должна давать то же самое.
"""

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol

import httpx

log = logging.getLogger("kairo.ai.client")


class LLMError(Exception):
    pass


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str | None = None


@dataclass
class ChatResult:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens_per_second: float | None = None


class LLMBackend(Protocol):
    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResult: ...
    def stream(self, messages: list[dict]) -> AsyncIterator[str]: ...


class OpenAICompatClient:
    def __init__(self, base_url: str, temperature: float = 0.6, max_tokens: int = 400,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._http = httpx.AsyncClient(
            base_url=self.base_url, transport=transport,
            timeout=httpx.Timeout(connect=5.0, read=300.0, write=30.0, pool=5.0))

    async def close(self) -> None:
        await self._http.aclose()

    def _payload(self, messages, tools=None, stream=False) -> dict:
        p = {"messages": messages, "temperature": self.temperature,
             "max_tokens": self.max_tokens, "stream": stream}
        if tools:
            p["tools"] = tools
        return p

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResult:
        try:
            r = await self._http.post("/v1/chat/completions", json=self._payload(messages, tools))
            r.raise_for_status()
            data = r.json()
        except httpx.HTTPStatusError as e:
            raise LLMError("модель вернула ошибку %d: %s" % (e.response.status_code, e.response.text[:200])) from e
        except (httpx.HTTPError, ValueError) as e:
            raise LLMError("нет связи с моделью: %s" % e) from e

        msg = data["choices"][0]["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                log.error("Модель вернула некорректные аргументы инструмента: %r", fn.get("arguments"))
                args = {}
            calls.append(ToolCall(name=fn.get("name", ""), arguments=args, id=c.get("id")))
        tps = data.get("timings", {}).get("predicted_per_second")
        return ChatResult(content=(msg.get("content") or "").strip(), tool_calls=calls, tokens_per_second=tps)

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        try:
            async with self._http.stream("POST", "/v1/chat/completions",
                                         json=self._payload(messages, stream=True)) as r:
                if r.status_code != 200:
                    body = (await r.aread()).decode(errors="replace")
                    raise LLMError("модель вернула ошибку %d: %s" % (r.status_code, body[:200]))
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if choices:
                        piece = (choices[0].get("delta") or {}).get("content")
                        if piece:
                            yield piece
        except httpx.HTTPError as e:
            raise LLMError("нет связи с моделью: %s" % e) from e
