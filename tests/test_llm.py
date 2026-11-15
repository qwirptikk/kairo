"""Тесты клиента модели и управления сервером — без настоящей модели.

Клиент проверяется на подставном HTTP-транспорте, сервер — на маленьком
поддельном llama-server (python-скрипт, который отвечает на /health).
"""

import asyncio
import json
import socket
import sys
import textwrap

import httpx
import pytest

from kairo.ai.client import LLMError, OpenAICompatClient
from kairo.ai.server import LlamaServer, ServerError
from kairo.config import LLMConfig


def run(coro):
    return asyncio.run(coro)


# ---------- клиент ----------

def make_client(handler):
    return OpenAICompatClient("http://test", transport=httpx.MockTransport(handler))


def test_chat_text_and_tools():
    def handler(request):
        body = json.loads(request.content)
        assert body["stream"] is False and body["tools"][0]["function"]["name"] == "open_app"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "  Открываю.  ", "tool_calls": [
                {"id": "c1", "function": {"name": "open_app", "arguments": '{"name": "chrome"}'}}]}}],
            "timings": {"predicted_per_second": 5.5}})

    async def go():
        c = make_client(handler)
        try:
            return await c.chat([{"role": "user", "content": "x"}],
                                tools=[{"type": "function", "function": {"name": "open_app"}}])
        finally:
            await c.close()

    res = run(go())
    assert res.content == "Открываю."
    assert res.tool_calls[0].name == "open_app" and res.tool_calls[0].arguments == {"name": "chrome"}
    assert res.tokens_per_second == 5.5


def test_chat_bad_tool_arguments_do_not_crash():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": None, "tool_calls": [
            {"function": {"name": "open_app", "arguments": "{not json"}}]}}]})

    async def go():
        c = make_client(handler)
        try:
            return await c.chat([])
        finally:
            await c.close()

    res = run(go())
    assert res.content == "" and res.tool_calls[0].arguments == {}


def test_stream_pieces():
    sse = "".join("data: %s\n\n" % json.dumps({"choices": [{"delta": {"content": p}}]})
                  for p in ["При", "вет", "."]) + "data: [DONE]\n\n"

    def handler(request):
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    async def go():
        c = make_client(handler)
        try:
            return [p async for p in c.stream([])]
        finally:
            await c.close()

    assert run(go()) == ["При", "вет", "."]


def test_http_error_becomes_llm_error():
    def handler(request):
        return httpx.Response(500, text="boom")

    async def go():
        c = make_client(handler)
        try:
            await c.chat([])
        finally:
            await c.close()

    with pytest.raises(LLMError, match="500"):
        run(go())


# ---------- сервер ----------

FAKE_SERVER = textwrap.dedent('''\
    #!{python}
    import sys, json, http.server
    args = sys.argv[1:]
    if "--fail" in open(args[args.index("-m") + 1]).read():
        print("model load failed", flush=True); sys.exit(3)
    port = int(args[args.index("--port") + 1])
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            b = json.dumps({{"status": "ok"}}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(b)
    print("listening", flush=True)
    http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
''')


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def make_cfg(tmp_path, model_text="ok"):
    script = tmp_path / "llama-server"
    script.write_text(FAKE_SERVER.format(python=sys.executable))
    script.chmod(0o755)
    model = tmp_path / "m.gguf"
    model.write_text(model_text)
    return LLMConfig(server_path=script, model_path=model, port=free_port(), startup_timeout=10)


def test_server_start_and_stop(tmp_path):
    cfg = make_cfg(tmp_path)

    async def go():
        srv = LlamaServer(cfg, tmp_path / "srv.log")
        async with srv:
            assert srv.proc.returncode is None
            assert await srv._healthy()
        return srv

    srv = run(go())
    assert srv.proc.returncode is not None
    assert "listening" in (tmp_path / "srv.log").read_text()


def test_server_crash_on_start(tmp_path):
    cfg = make_cfg(tmp_path, model_text="--fail")

    async def go():
        await LlamaServer(cfg, tmp_path / "srv.log").start()

    with pytest.raises(ServerError, match="завершился"):
        run(go())


def test_server_missing_model(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg.model_path = tmp_path / "nope.gguf"
    with pytest.raises(ServerError, match="модель не найдена"):
        run(LlamaServer(cfg, tmp_path / "srv.log").start())


def test_server_port_busy(tmp_path):
    cfg = make_cfg(tmp_path)

    async def go():
        async with LlamaServer(cfg, tmp_path / "a.log"):
            await LlamaServer(cfg, tmp_path / "b.log").start()

    with pytest.raises(ServerError, match="занят"):
        run(go())
