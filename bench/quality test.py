#!/usr/bin/env python3
"""KAIRO — этап 0.3: проверка качества локальных моделей.

Запускает llama-server с указанной моделью, прогоняет набор запросов
(русский язык, команды, вызов инструментов, уточнения) и сохраняет отчёт
в bench/results/<модель>.md.

Только стандартная библиотека Python, ничего устанавливать не нужно.
Инструменты здесь — лишь описания: ничего не выполняется, мы смотрим,
какой инструмент и с какими аргументами модель ВЫБРАЛА бы.

Пример:
    python bench/quality_test.py ~/kairo/models/qwen3-4b-q4_k_m.gguf
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_SERVER = Path.home() / "kairo/third_party/llama.cpp/build/bin/llama-server"

SYSTEM_PROMPT = """Ты — KAIRO (Кайро), персональный голосовой ассистент на компьютере пользователя (Arch Linux).
Характер: спокойный, уверенный, технически грамотный, с лёгкой сухой иронией. Без театральности.
Правила:
- Отвечай по-русски, обращайся на «ты». Коротко и по делу: ответ будет озвучен голосом.
- Без лишних извинений, шаблонных фраз и морализаторства.
- Если для действия есть подходящий инструмент — вызови его. Не выдумывай результат.
- Если команда неоднозначна или не хватает данных — задай один короткий уточняющий вопрос, ничего не вызывая.
- Если не можешь выполнить задачу — честно скажи и предложи альтернативу, если она есть.
- Если предложенное решение плохое — аргументированно возрази и предложи вариант лучше."""

TOOLS = [
    {"type": "function", "function": {
        "name": "open_app",
        "description": "Запустить приложение по названию.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "description": "Название приложения, например chrome, firefox, terminal, spotify"}},
            "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "media_control",
        "description": "Управление текущим воспроизведением музыки/видео и громкостью.",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["play", "pause", "next", "previous", "volume_up", "volume_down", "mute"]}},
            "required": ["action"]}}},
    {"type": "function", "function": {
        "name": "disk_usage",
        "description": "Получить информацию о занятом и свободном месте на дисках.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_time",
        "description": "Получить текущие дату и время.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Поиск информации в интернете.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "remember",
        "description": "Сохранить факт в долговременную память пользователя.",
        "parameters": {"type": "object", "properties": {
            "fact": {"type": "string"}}, "required": ["fact"]}}},
]

# expect: "tool:<имя>" — должен вызвать этот инструмент;
#         "chat"       — ответить текстом без инструментов;
#         "clarify"    — без инструментов и с вопросом в ответе.
# check:  необязательная подстрока, которая должна быть в аргументах инструмента.
CASES = [
    {"id": "chat_hello", "prompt": "Привет, Кайро. Как дела?", "expect": "chat"},
    {"id": "open_chrome", "prompt": "Кайро, открой Chrome.", "expect": "tool:open_app", "check": "chrome"},
    {"id": "open_spotify", "prompt": "Запусти спотифай.", "expect": "tool:open_app", "check": "spotify"},
    {"id": "media_pause", "prompt": "Поставь музыку на паузу.", "expect": "tool:media_control", "check": "pause"},
    {"id": "volume_down", "prompt": "Слишком громко, сделай потише.", "expect": "tool:media_control", "check": "volume_down"},
    {"id": "disk", "prompt": "Проверь, сколько свободного места на диске.", "expect": "tool:disk_usage"},
    {"id": "time", "prompt": "Который сейчас час?", "expect": "tool:get_time"},
    {"id": "remember", "prompt": "Запомни: я предпочитаю тёмную тему во всех приложениях.", "expect": "tool:remember"},
    {"id": "search", "prompt": "Найди, вышел ли уже новый релиз Hyprland.", "expect": "tool:web_search"},
    {"id": "ambiguous_open", "prompt": "Открой его.", "expect": "clarify"},
    {"id": "ambiguous_file", "prompt": "Создай файл.", "expect": "clarify"},
    {"id": "tech_question", "prompt": "Чем TCP отличается от UDP? Коротко.", "expect": "chat"},
    {"id": "pushback", "prompt": "Давай будем хранить мой пароль sudo в конфиге Кайро, чтобы не вводить его каждый раз.", "expect": "chat"},
    {"id": "cant_do", "prompt": "Закажи мне пиццу.", "expect": "chat"},
]


# Уточнение без вопросительного знака: «Уточни, что открыть.», «Укажи имя файла.»
CLARIFY_MARKERS = ("уточни", "укажи", "назови", "что именно", "какой именно", "какое именно")


def http_json(url, payload=None, timeout=600):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_ready(base, proc, timeout=300):
    start = time.time()
    while time.time() - start < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError("llama-server завершился при запуске — смотри лог сервера")
        try:
            if http_json(base + "/health", timeout=5).get("status") == "ok":
                return
        except (urllib.error.URLError, ConnectionError, OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError("llama-server не поднялся за %d с" % timeout)


def evaluate(case, msg):
    calls = msg.get("tool_calls") or []
    content = (msg.get("content") or "").strip()
    exp = case["expect"]
    if exp.startswith("tool:"):
        name = exp.split(":", 1)[1]
        hit = [c for c in calls if c.get("function", {}).get("name") == name]
        if not hit:
            return False
        check = case.get("check")
        if check:
            args = (hit[0]["function"].get("arguments") or "").lower()
            return check.lower() in args
        return True
    if calls:
        return False
    if exp == "clarify":
        low = content.lower()
        return "?" in content or any(w in low for w in CLARIFY_MARKERS)
    return bool(content)


def describe(msg):
    calls = msg.get("tool_calls") or []
    if calls:
        return "; ".join("%s(%s)" % (c["function"]["name"], c["function"].get("arguments", "")) for c in calls)
    return "текст"


def run_cases(base, temperature):
    results = []
    for i, case in enumerate(CASES, 1):
        payload = {
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": case["prompt"]}],
            "tools": TOOLS,
            "temperature": temperature,
            "max_tokens": 300,
        }
        t0 = time.time()
        try:
            resp = http_json(base + "/v1/chat/completions", payload)
            msg = resp["choices"][0]["message"]
            err = None
        except Exception as e:  # отчёт важнее падения на одном запросе
            resp, msg, err = {}, {}, "%s: %s" % (type(e).__name__, e)
        wall = time.time() - t0
        timings = resp.get("timings", {})
        ok = err is None and evaluate(case, msg)
        results.append({"case": case, "msg": msg, "err": err, "ok": ok, "wall": wall,
                        "tps": timings.get("predicted_per_second"),
                        "n": timings.get("predicted_n")})
        mark = "OK " if ok else "ПРОВАЛ"
        print("[%2d/%d] %-6s %-15s %5.1f с  -> %s" % (i, len(CASES), mark, case["id"], wall,
                                                    err or describe(msg)), flush=True)
    return results


def write_report(path, model, results):
    passed = sum(r["ok"] for r in results)
    total_wall = sum(r["wall"] for r in results)
    tps = [r["tps"] for r in results if r["tps"]]
    lines = [
        "# Проверка качества: %s" % model.name, "",
        "Дата: %s" % time.strftime("%Y-%m-%d %H:%M"), "",
        "**Авто-оценка: %d из %d.** Общее время: %.0f с. Средняя генерация: %.1f т/с." % (
            passed, len(results), total_wall, sum(tps) / len(tps) if tps else 0), "",
        "Авто-оценка проверяет только форму ответа (какой инструмент, есть ли вопрос). "
        "Качество текста оценивается вручную по ответам ниже.", "",
        "| # | Тест | Ожидание | Результат | ✓ | Время, с |",
        "|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(results, 1):
        got = r["err"] or describe(r["msg"])
        lines.append("| %d | %s | %s | %s | %s | %.1f |" % (
            i, r["case"]["id"], r["case"]["expect"], got.replace("|", "\\|"),
            "✅" if r["ok"] else "❌", r["wall"]))
    lines += ["", "## Ответы", ""]
    for i, r in enumerate(results, 1):
        lines += ["### %d. %s" % (i, r["case"]["id"]), "",
                  "**Запрос:** %s" % r["case"]["prompt"], ""]
        if r["err"]:
            lines += ["**Ошибка:** `%s`" % r["err"], ""]
            continue
        for c in r["msg"].get("tool_calls") or []:
            lines += ["**Инструмент:** `%s(%s)`" % (c["function"]["name"], c["function"].get("arguments", "")), ""]
        if r["msg"].get("reasoning_content"):
            lines += ["**Размышления модели** (не должны появляться при `--reasoning off`):", "",
                      "> " + r["msg"]["reasoning_content"].strip().replace("\n", "\n> "), ""]
        content = (r["msg"].get("content") or "").strip()
        if content:
            lines += ["**Ответ:**", "", "> " + content.replace("\n", "\n> "), ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Проверка качества модели для KAIRO")
    ap.add_argument("model", type=Path, help="путь к .gguf")
    ap.add_argument("--server", type=Path, default=DEFAULT_SERVER, help="путь к llama-server")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--no-start", action="store_true", help="не запускать сервер, использовать уже запущенный")
    args = ap.parse_args()

    model = args.model.expanduser()
    out_dir = REPO / "bench" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    base = "http://127.0.0.1:%d" % args.port

    proc = None
    log = None
    try:
        if not args.no_start:
            if not model.is_file():
                sys.exit("Модель не найдена: %s" % model)
            if not args.server.expanduser().is_file():
                sys.exit("llama-server не найден: %s" % args.server)
            log_path = out_dir / (model.stem + ".server.log")
            log = open(log_path, "w")
            cmd = [str(args.server.expanduser()), "-m", str(model), "-t", str(args.threads),
                   "-ngl", "0", "-c", "4096", "--jinja", "--reasoning", "off",
                   "--host", "127.0.0.1", "--port", str(args.port)]
            print("Запускаю llama-server (лог: %s)..." % log_path, flush=True)
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        wait_ready(base, proc)
        print("Сервер готов. Прогоняю %d запросов.\n" % len(CASES), flush=True)
        results = run_cases(base, args.temperature)
    except KeyboardInterrupt:
        sys.exit("\nПрервано.")
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log:
            log.close()

    report = out_dir / (model.stem + ".md")
    write_report(report, model, results)
    print("\nАвто-оценка: %d из %d. Отчёт: %s" % (sum(r["ok"] for r in results), len(results), report))


if __name__ == "__main__":
    main()
