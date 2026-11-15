#!/usr/bin/env python3
"""KAIRO — этап 0.6: ключевое слово «Кайро» через распознавание речи (вариант А).

    python bench/kws_test.py record   — записать обращения и фразы-ловушки
    python bench/kws_test.py run      — распознать GigaAM и посчитать срабатывания

Правило детектора: среди первых N слов (по умолчанию 3) есть слово, похожее на «кайро»
(расстояние редактирования ≤ порога или слово из списка алиасов).
Обращение в середине фразы («обсуждали проект Кайро») срабатывать не должно.

Записи — bench/audio/kws/ (в git не попадают), отчёт — bench/results/kws.md.
Использует функции из stt_test.py (лежит рядом).
"""

import argparse
import signal
import subprocess
import sys
import time
from pathlib import Path

from stt_test import load, normalize, wav_duration

REPO = Path(__file__).resolve().parent.parent
AUDIO_DIR = REPO / "bench" / "audio" / "kws"
RESULTS_DIR = REPO / "bench" / "results"

KEYWORD = "кайро"
ALIASES = {"кайро", "кайра", "каиро", "каира", "кайру", "кайре"}

# (имя файла, текст, должно ли сработать, подсказка как произнести)
CLIPS = [
    ("pos_01", "Кайро.", True, "спокойно, отдельно"),
    ("pos_02", "Кайро, открой Chrome.", True, "одной фразой"),
    ("pos_03", "Кайро, который час?", True, ""),
    ("pos_04", "Кайро, поставь на паузу.", True, ""),
    ("pos_05", "Кайро.", True, "тихо или отвернувшись от ноутбука"),
    ("pos_06", "Слушай, Кайро, сделай потише.", True, "обращение вторым словом"),
    ("pos_07", "Кайро?", True, "вопросительно"),
    ("pos_08", "Кайро, запомни это.", True, "быстро"),
    ("pos_09", "Кайро.", True, "громко, с другого конца комнаты, если можно"),
    ("pos_10", "Кайро, найди погоду на завтра.", True, ""),
    ("neg_01", "Я летом была в Каире.", False, ""),
    ("neg_02", "Это просто кара какая-то.", False, ""),
    ("neg_03", "Карл у Клары украл кораллы.", False, ""),
    ("neg_04", "Вот это кайф.", False, ""),
    ("neg_05", "Открой окно, пожалуйста.", False, "команда без обращения"),
    ("neg_06", "Какая сегодня погода?", False, ""),
    ("neg_07", "Кайрат, привет!", False, "имя Кайрат"),
    ("neg_08", "Корова мычит на лугу.", False, ""),
    ("neg_09", "Кайзер вышел из машины.", False, ""),
    ("neg_10", "Мы вчера обсуждали проект Кайро с друзьями.", False, "«Кайро» в середине фразы"),
]


def lev(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


def detect(text, first_n, max_dist):
    """Вернуть слово, которое сочли обращением, или None."""
    for w in normalize(text)[:first_n]:
        if w in ALIASES or lev(w, KEYWORD) <= max_dist:
            return w
    return None


# ---------- запись ----------

def record():
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    print("Запись %d клипов: 10 обращений и 10 ловушек. Говори естественно.\n" % len(CLIPS))
    i = 0
    while i < len(CLIPS):
        name, text, _, hint = CLIPS[i]
        path = AUDIO_DIR / (name + ".wav")
        print("[%d/%d] «%s»%s" % (i + 1, len(CLIPS), text, ("  (%s)" % hint) if hint else ""))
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


# ---------- прогон ----------

def run(model_name, first_n, threads):
    try:
        import onnx_asr  # noqa: F401
    except ImportError:
        sys.exit('Нет onnx-asr. Активируй venv: source .venv/bin/activate')
    clips = [(n, t, exp) for n, t, exp, _ in CLIPS if (AUDIO_DIR / (n + ".wav")).exists()]
    if not clips:
        sys.exit("Нет записей. Сначала: python bench/kws_test.py record")

    print("Загружаю %s..." % model_name, flush=True)
    model, quant = load(model_name, threads)
    model.recognize(str(AUDIO_DIR / (clips[0][0] + ".wav")))  # прогрев

    rows = []
    for name, text, expected in clips:
        t0 = time.time()
        hyp = model.recognize(str(AUDIO_DIR / (name + ".wav")))
        dt = time.time() - t0
        rows.append((name, text, expected, hyp, dt))
        print("  %s  %.2f с  %s" % (name, dt, hyp), flush=True)

    lines = ["# Ключевое слово «Кайро» через STT", "",
             "Дата: %s. Модель: %s (%s). Обращение ищется в первых %d словах." % (
                 time.strftime("%Y-%m-%d %H:%M"), model_name, quant, first_n), "",
             "## Итог по порогам", "",
             "Порог — допустимое расстояние редактирования до «кайро» (плюс алиасы: %s)." % ", ".join(sorted(ALIASES)), "",
             "| Порог | Поймано обращений | Ложные срабатывания |", "|---|---|---|"]
    for max_dist in (1, 2):
        pos = [r for r in rows if r[2]]
        neg = [r for r in rows if not r[2]]
        tp = sum(1 for r in pos if detect(r[3], first_n, max_dist))
        fp = sum(1 for r in neg if detect(r[3], first_n, max_dist))
        lines.append("| %d | %d из %d | %d из %d |" % (max_dist, tp, len(pos), fp, len(neg)))
        print("Порог %d: поймано %d/%d, ложных %d/%d" % (max_dist, tp, len(pos), fp, len(neg)))

    lines += ["", "## Клипы", "",
              "| Клип | Эталон | Распознано | Нужно | Порог 1 | Порог 2 | Время, с |",
              "|---|---|---|---|---|---|---|"]
    for name, text, expected, hyp, dt in rows:
        d1, d2 = detect(hyp, first_n, 1), detect(hyp, first_n, 2)
        mark = lambda d: ("✅ " if bool(d) == expected else "❌ ") + (d or "—")
        lines.append("| %s | %s | %s | %s | %s | %s | %.2f |" % (
            name, text, hyp.replace("|", "\\|"), "да" if expected else "нет", mark(d1), mark(d2), dt))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "kws.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nОтчёт: %s" % out)


def main():
    ap = argparse.ArgumentParser(description="Проверка «Кайро» через STT")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("record")
    p = sub.add_parser("run")
    p.add_argument("--model", default="gigaam-v3-e2e-rnnt")
    p.add_argument("--first-n", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.cmd == "record":
        record()
    else:
        run(args.model, args.first_n, args.threads)


if __name__ == "__main__":
    main()
