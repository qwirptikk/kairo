from pathlib import Path

import pytest

from kairo import paths
from kairo.config import ConfigError, load_config


def write(tmp_path, text):
    p = tmp_path / "config.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_defaults_when_no_file(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg = load_config()
    assert cfg.source is None
    assert cfg.llm.port == 8088
    assert cfg.llm.start_server is True
    assert cfg.llm.model_path is None


def test_override_and_tilde(tmp_path):
    cfg = load_config(write(tmp_path, '[llm]\nport = 9000\nmodel_path = "~/m.gguf"\ntemperature = 1\n'))
    assert cfg.llm.port == 9000
    assert cfg.llm.model_path == Path.home() / "m.gguf"
    assert cfg.llm.temperature == 1.0 and isinstance(cfg.llm.temperature, float)
    assert cfg.llm.threads == 4  # не указан — по умолчанию


def test_unknown_key_is_error(tmp_path):
    with pytest.raises(ConfigError, match="treads"):
        load_config(write(tmp_path, "[llm]\ntreads = 4\n"))


def test_unknown_section_is_error(tmp_path):
    with pytest.raises(ConfigError, match="voice"):
        load_config(write(tmp_path, "[voice]\nx = 1\n"))


def test_wrong_type_is_error(tmp_path):
    with pytest.raises(ConfigError, match="port"):
        load_config(write(tmp_path, '[llm]\nport = "8088"\n'))
    with pytest.raises(ConfigError, match="start_server"):
        load_config(write(tmp_path, "[llm]\nstart_server = 1\n"))


def test_bad_syntax_is_error(tmp_path):
    with pytest.raises(ConfigError, match="синтаксиса"):
        load_config(write(tmp_path, "[llm\n"))


def test_explicit_missing_file_is_error(tmp_path):
    with pytest.raises(ConfigError, match="не найден"):
        load_config(tmp_path / "nope.toml")


def test_example_config_is_valid():
    example = Path(__file__).resolve().parent.parent / "config.example.toml"
    cfg = load_config(example)
    assert cfg.llm.model_path.name.endswith(".gguf")


def test_xdg_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "c"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "d"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "s"))
    assert paths.config_file() == tmp_path / "c" / "kairo" / "config.toml"
    assert paths.data_dir() == tmp_path / "d" / "kairo"
    assert paths.state_dir() == tmp_path / "s" / "kairo"
