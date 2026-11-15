#!/usr/bin/env python3
"""KAIRO — этап 0.5: сравнение синтеза речи (TTS).

    python bench/tts_test.py run      — синтезировать тестовые фразы всеми голосами, замерить скорость
    python bench/tts_test.py listen   — прослушать результаты по очереди (pw-play)

Голоса скачиваются при первом запуске в models/tts/.
Аудио — bench/tts_out/, отчёт — bench/results/tts.md.

Зависимости (в venv проекта): pip install piper-tts vosk-tts
для Silero — PyTorch CPU: pip install torch --index-url https://download.pytorch.org/whl/cpu
и scipy (модель v5 импортирует его внутри себя): pip install scipy
"""

import argparse
import subprocess
import sys
import time
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO / "models" / "tts"
OUT_DIR = REPO / "bench" / "tts_out"
RESULTS_DIR = REPO / "bench" / "results"

PHRASES = [
    "Работает. Можем двигаться дальше.",
    "Свободно двести двадцать три гигабайта из четырёхсот шестидесяти восьми. Чистить пока рано.",
    "Открываю Spotify. Хм, опять тот же плейлист, чумба?",
    "Я бы так не делал. Пароль sudo не должен лежать в конфиге — лучше настроить Polkit.",
]

PIPER_VOICES = ["ru_RU-denis-medium", "ru_RU-dmitri-medium", "ru_RU-ruslan-medium"]


def wav_duration(path):
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


# ---------- Piper ----------

def run_piper(results):
    try:
        from piper import PiperVoice
    except ImportError:
        print("piper-tts не установлен — пропускаю (pip install piper-tts)")
        return
    pdir = MODELS_DIR / "piper"
    pdir.mkdir(parents=True, exist_ok=True)
    for voice_name in PIPER_VOICES:
        onnx = pdir / (voice_name + ".onnx")
        if not onnx.exists():
            print("Скачиваю голос %s..." % voice_name, flush=True)
            subprocess.run([sys.executable, "-m", "piper.download_voices",
                            "--download-dir", str(pdir), voice_name], check=False)
        if not onnx.exists():
            results.append({"engine": "piper", "voice": voice_name, "error": "не скачался"})
            continue
        t0 = time.time()
        voice = PiperVoice.load(str(onnx))
        load_s = time.time() - t0
        list(voice.synthesize("Прогрев."))  # прогрев, не считаем
        for i, text in enumerate(PHRASES, 1):
            out = OUT_DIR / ("piper_%s_%d.wav" % (voice_name.split("-")[1], i))
            t1 = time.time()
            first = None
            with wave.open(str(out), "wb") as wf:
                fmt_set = False
                for chunk in voice.synthesize(text):  # по одному куску на предложение
                    if first is None:
                        first = time.time() - t1
                    if not fmt_set:
                        wf.setnchannels(chunk.sample_channels)
                        wf.setsampwidth(chunk.sample_width)
                        wf.setframerate(chunk.sample_rate)
                        fmt_set = True
                    wf.writeframes(chunk.audio_int16_bytes)
            total = time.time() - t1
            results.append(record(out, "piper", voice_name, i, total, first, load_s))


# ---------- Silero v5 ----------

# Silero понимает только кириллицу: латиница просто выпадает. В KAIRO этим займётся
# слой нормализации текста; здесь — минимальная замена для тестовых фраз.
TRANSLIT = {"Spotify": "Спотифай", "sudo": "судо", "Polkit": "Полкит"}
SILERO_URL = "https://models.silero.ai/models/tts/ru/v5_ru.pt"


def run_silero(results, speakers, sample_rate):
    try:
        import torch
    except ImportError:
        print("PyTorch не установлен — Silero пропущен")
        return
    torch.set_num_threads(4)
    sdir = MODELS_DIR / "silero"
    sdir.mkdir(parents=True, exist_ok=True)
    model_file = sdir / "v5_ru.pt"
    if not model_file.exists():
        print("Скачиваю Silero v5_ru...", flush=True)
        try:
            torch.hub.download_url_to_file(SILERO_URL, str(model_file))
        except Exception as e:
            results.append({"engine": "silero", "voice": "-", "error": "не скачался: %s" % e})
            return
    t0 = time.time()
    model = torch.package.PackageImporter(str(model_file)).load_pickle("tts_models", "model")
    model.to(torch.device("cpu"))
    load_s = time.time() - t0
    model.apply_tts(text="Прогрев.", speaker=speakers[0], sample_rate=sample_rate)
    for spk in speakers:
        for i, text in enumerate(PHRASES, 1):
            for lat, cyr in TRANSLIT.items():
                text = text.replace(lat, cyr)
            out = OUT_DIR / ("silero_%s_%d.wav" % (spk, i))
            t1 = time.time()
            try:
                audio = model.apply_tts(text=text, speaker=spk, sample_rate=sample_rate)
            except Exception as e:
                results.append({"engine": "silero", "voice": spk, "error": str(e)})
                break
            total = time.time() - t1
            pcm = (audio.clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
            with wave.open(str(out), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm)
            results.append(record(out, "silero", spk, i, total, None, load_s))


# ---------- Vosk TTS ----------

def run_vosk(results, max_speakers, model_ref):
    # vosk-tts по lang="ru" ошибочно выбирает модель РАСПОЗНАВАНИЯ (vosk-model-small-ru),
    # поэтому TTS-модель указываем явно: путь к распакованной папке или точное имя.
    try:
        from vosk_tts import Model, Synth
    except ImportError:
        print("vosk-tts не установлен — пропускаю (pip install vosk-tts)")
        return
    print("Загружаю Vosk TTS: %s" % model_ref, flush=True)
    t0 = time.time()
    try:
        if Path(model_ref).expanduser().is_dir():
            model = Model(model_path=str(Path(model_ref).expanduser()))
        else:
            model = Model(model_name=model_ref)
    except Exception as e:
        results.append({"engine": "vosk", "voice": "-", "error": str(e)})
        return
    load_s = time.time() - t0
    synth = Synth(model)
    cfg = model.config
    n = (cfg.get("num_speakers") or cfg.get("n_speakers")
         or cfg.get("data", {}).get("n_speakers") or cfg.get("model", {}).get("n_speakers") or max_speakers)
    n = min(int(n), max_speakers)
    synth.synth_audio("Прогрев.", speaker_id=0)
    for spk in range(n):
        for i, text in enumerate(PHRASES, 1):
            out = OUT_DIR / ("vosk_spk%d_%d.wav" % (spk, i))
            t1 = time.time()
            try:
                synth.synth(text, str(out), speaker_id=spk)
            except Exception as e:
                results.append({"engine": "vosk", "voice": "speaker %d" % spk, "error": str(e)})
                break
            results.append(record(out, "vosk", "speaker %d" % spk, i, time.time() - t1, None, load_s))


def record(out, engine, voice, i, total, first, load_s):
    dur = wav_duration(out)
    print("  %-6s %-22s фраза %d: %.2f с синтез, %.1f с аудио" % (engine, voice, i, total, dur), flush=True)
    return {"engine": engine, "voice": voice, "phrase": i, "time": total, "first": first,
            "dur": dur, "load": load_s, "file": out.name}


# ---------- отчёт и прослушивание ----------

def write_report(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    groups = {}
    for r in results:
        groups.setdefault((r["engine"], r["voice"]), []).append(r)
    lines = ["# Сравнение TTS", "", "Дата: %s. CPU." % time.strftime("%Y-%m-%d %H:%M"), "",
             "RTF — время синтеза / длительность аудио (меньше — быстрее). "
             "«Первый звук» — сколько ждать до начала озвучки первого предложения (только Piper).", "",
             "| Движок | Голос | Загрузка, с | Синтез фразы, с (среднее) | Первый звук, с | RTF | Оценка на слух |",
             "|---|---|---|---|---|---|---|"]
    for (engine, voice), rs in groups.items():
        ok = [r for r in rs if "error" not in r]
        if not ok:
            lines.append("| %s | %s | ошибка: %s | | | | |" % (engine, voice, rs[0].get("error", "")))
            continue
        avg_t = sum(r["time"] for r in ok) / len(ok)
        rtf = sum(r["time"] for r in ok) / sum(r["dur"] for r in ok)
        firsts = [r["first"] for r in ok if r["first"] is not None]
        first = "%.2f" % (sum(firsts) / len(firsts)) if firsts else "—"
        lines.append("| %s | %s | %.1f | %.2f | %s | %.3f | |" % (engine, voice, ok[0]["load"], avg_t, first, rtf))
    lines += ["", "## Фразы", ""] + ["%d. %s" % (i, p) for i, p in enumerate(PHRASES, 1)]
    path = RESULTS_DIR / "tts.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nОтчёт: %s" % path)


def listen(phrase):
    files = sorted(OUT_DIR.glob("*_%d.wav" % phrase))
    if not files:
        sys.exit("Нет аудио. Сначала: python bench/tts_test.py run")
    print("Фраза %d: «%s»\n" % (phrase, PHRASES[phrase - 1]))
    for f in files:
        input("Enter — %s" % f.stem.rsplit("_", 1)[0])
        subprocess.run(["pw-play", str(f)])


def main():
    ap = argparse.ArgumentParser(description="Сравнение TTS для KAIRO")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="синтез и замеры")
    p.add_argument("--no-piper", action="store_true", help="не запускать Piper")
    p.add_argument("--silero-speakers", nargs="+", default=["aidar", "eugene"])
    p.add_argument("--silero-rate", type=int, default=48000, choices=[8000, 24000, 48000])
    p.add_argument("--vosk-model", help="Vosk TTS: путь к папке модели или её имя (по умолчанию Vosk пропускается)")
    p.add_argument("--max-speakers", type=int, default=5, help="сколько голосов Vosk синтезировать")
    l = sub.add_parser("listen", help="прослушать одну фразу всеми голосами")
    l.add_argument("phrase", type=int, nargs="?", default=4, choices=range(1, len(PHRASES) + 1))
    args = ap.parse_args()

    if args.cmd == "listen":
        listen(args.phrase)
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    if not args.no_piper:
        run_piper(results)
    run_silero(results, args.silero_speakers, args.silero_rate)
    if args.vosk_model:
        run_vosk(results, args.max_speakers, args.vosk_model)
    else:
        print("Vosk TTS пропущен (укажи --vosk-model, чтобы включить)")
    write_report(results)


if __name__ == "__main__":
    main()
