#!/usr/bin/env python3
"""KAIRO — этап 0.4: сравнение моделей распознавания речи (STT).

Два режима:
    python bench/stt_test.py record   — записать тестовые фразы с микрофона (через pw-record)
    python bench/stt_test.py run      — прогнать записи через модели и сохранить отчёт

Записи лежат в bench/audio/ (в git не попадают: это твой голос).
Отчёт — bench/results/stt.md.

Зависимость: onnx-asr (pip install "onnx-asr[cpu,hub]") — ставится в venv проекта.
Модели скачиваются с Hugging Face при первом запуске (~0.1–1 ГБ каждая).
"""

import argparse
import re
import signal
import subprocess
import sys
import time
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
AUDIO_DIR = REPO / "bench" / "audio"
RESULTS_DIR = REPO / "bench" / "results"

PHRASES = [
    "Кайро, открой Chrome.",
    "Поставь музыку на паузу.",
    "Запусти Spotify и включи следующий трек.",
    "Проверь, сколько свободного места на диске.",
    "Открой терминал и запусти htop.",
    "Найди в интернете, вышел ли новый релиз Hyprland.",
    "Запомни, что мой основной браузер — Firefox.",
    "Сделай громкость тридцать процентов.",
    "Создай файл заметки точка тэ икс тэ на рабочем столе.",
    "Который сейчас час?",
]

MODELS = [
    "gigaam-v3-e2e-rnnt",          # Сбер, русский, с пунктуацией
    "gigaam-v3-ctc",               # Сбер, русский, быстрее
    "t-tech/t-one",                # Т-Банк, русский, потоковая
    "alphacep/vosk-model-small-ru",  # Vosk, лёгкая
    "nemo-parakeet-tdt-0.6b-v3",   # NVIDIA, мультиязычная (EN+RU)
    "whisper-base",                # OpenAI Whisper base, мультиязычная
]


# ---------- запись ----------

def record():
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    print("Запись %d фраз. Говори обычным голосом, как будешь говорить с Кайро.\n" % len(PHRASES))
    i = 0
    while i < len(PHRASES):
        path = AUDIO_DIR / ("%02d.wav" % (i + 1))
        print("[%d/%d] «%s»" % (i + 1, len(PHRASES), PHRASES[i]))
        input("   Enter — начать запись...")
        proc = subprocess.Popen(["pw-record", "--rate", "16000", "--channels", "1",
                                 "--format", "s16", str(path)])
        input("   ● Запись идёт. Скажи фразу и нажми Enter...")
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=5)
        try:
            dur = wav_duration(path)
        except Exception as e:
            print("   Не удалось прочитать запись (%s). Повторим." % e)
            continue
        ans = input("   Записано %.1f с. Enter — дальше, r — перезаписать: " % dur).strip().lower()
        if ans != "r":
            i += 1
    print("\nГотово. Записи в %s" % AUDIO_DIR)


def wav_duration(path):
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


# ---------- оценка ----------

def normalize(text):
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s-]", " ", text)
    text = re.sub(r"(?<!\w)-|-(?!\w)", " ", text)
    return text.split()


def wer(ref, hyp):
    r, h = normalize(ref), normalize(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(len(r), 1)


def load(name, threads):
    import onnx_asr
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    try:
        return onnx_asr.load_model(name, quantization="int8", sess_options=opts), "int8"
    except Exception:
        return onnx_asr.load_model(name, sess_options=opts), "fp32"


def run(models, threads):
    try:
        import onnx_asr  # noqa: F401
    except ImportError:
        sys.exit('Нет onnx-asr. Активируй venv и выполни: pip install "onnx-asr[cpu,hub]"')

    files = sorted(AUDIO_DIR.glob("*.wav"))
    if not files:
        sys.exit("Нет записей в %s. Сначала: python bench/stt_test.py record" % AUDIO_DIR)
    pairs = [(f, PHRASES[int(f.stem) - 1], wav_duration(f)) for f in files]
    total_audio = sum(d for _, _, d in pairs)

    summary, details = [], []
    for name in models:
        print("\n=== %s ===" % name, flush=True)
        t0 = time.time()
        try:
            model, quant = load(name, threads)
        except Exception as e:
            print("  не загрузилась: %s" % e)
            summary.append({"name": name, "error": str(e)})
            continue
        load_s = time.time() - t0
        kwargs = {"language": "ru"} if "whisper" in name else {}
        model.recognize(str(pairs[0][0]), **kwargs)  # прогрев, не считаем

        rows, total_t, total_w = [], 0.0, 0.0
        for f, ref, dur in pairs:
            t1 = time.time()
            hyp = model.recognize(str(f), **kwargs)
            dt = time.time() - t1
            w = wer(ref, hyp)
            total_t += dt
            total_w += w
            rows.append((f.name, ref, hyp, w, dt))
            print("  %s  %.2f с  WER %3.0f%%  %s" % (f.name, dt, w * 100, hyp), flush=True)

        summary.append({"name": name, "quant": quant, "load": load_s,
                        "wer": total_w / len(pairs), "lat": total_t / len(pairs),
                        "rtf": total_t / total_audio})
        details.append((name, rows))

    write_report(summary, details, len(pairs), total_audio, threads)


def write_report(summary, details, n, total_audio, threads):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "stt.md"
    lines = [
        "# Сравнение STT", "",
        "Дата: %s. Фраз: %d, аудио всего %.1f с. Потоков CPU: %d." % (
            time.strftime("%Y-%m-%d %H:%M"), n, total_audio, threads), "",
        "WER — доля ошибочных слов (меньше — лучше). Английские названия, записанные кириллицей "
        "(«хром» вместо «Chrome»), WER считает ошибкой, хотя для команд это поправимо. "
        "RTF — время распознавания / длительность аудио (меньше 1 — быстрее реального времени).", "",
        "| Модель | Квант. | Загрузка, с | WER | Задержка на фразу, с | RTF |",
        "|---|---|---|---|---|---|",
    ]
    for s in summary:
        if "error" in s:
            lines.append("| %s | — | ошибка | — | — | — |" % s["name"])
        else:
            lines.append("| %s | %s | %.1f | %.0f%% | %.2f | %.3f |" % (
                s["name"], s["quant"], s["load"], s["wer"] * 100, s["lat"], s["rtf"]))
    lines += ["", "## Расшифровки", ""]
    for name, rows in details:
        lines += ["### %s" % name, "", "| Файл | Эталон | Распознано | WER |", "|---|---|---|---|"]
        for fname, ref, hyp, w, _ in rows:
            lines.append("| %s | %s | %s | %.0f%% |" % (fname, ref, hyp.replace("|", "\\|"), w * 100))
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nОтчёт: %s" % path)


def main():
    ap = argparse.ArgumentParser(description="Сравнение STT для KAIRO")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("record", help="записать тестовые фразы")
    p = sub.add_parser("run", help="прогнать модели")
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.cmd == "record":
        record()
    else:
        run(args.models, args.threads)


if __name__ == "__main__":
    main()
