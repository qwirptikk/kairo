import logging

from kairo.log import setup_logging


def test_default_logs_only_errors(tmp_path):
    f = setup_logging(debug=False, log_dir=tmp_path)
    log = logging.getLogger("kairo.test")
    log.info("обычное сообщение")
    log.error("серьёзная ошибка")
    for h in logging.getLogger("kairo").handlers:
        h.flush()
    text = f.read_text(encoding="utf-8")
    assert "серьёзная ошибка" in text
    assert "обычное сообщение" not in text


def test_debug_logs_everything(tmp_path):
    f = setup_logging(debug=True, log_dir=tmp_path)
    logging.getLogger("kairo.test").debug("отладка")
    for h in logging.getLogger("kairo").handlers:
        h.flush()
    assert "отладка" in f.read_text(encoding="utf-8")
