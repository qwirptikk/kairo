"""Загрузка конфига из TOML.

Конфиг не обязателен целиком: всё, чего в нём нет, берётся из значений по умолчанию.
Неизвестные ключи — ошибка: так опечатка в имени параметра не пройдёт молча.
"""

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from . import paths


class ConfigError(Exception):
    pass


@dataclass
class LLMConfig:
    # Путь к модели .gguf. Обязателен, если KAIRO сам запускает llama-server.
    model_path: Path | None = None
    # Путь к бинарнику llama-server.
    server_path: Path | None = None
    # true — KAIRO сам запускает и останавливает llama-server;
    # false — подключается к уже запущенному по host:port.
    start_server: bool = True
    host: str = "127.0.0.1"
    port: int = 8088
    threads: int = 4
    ctx_size: int = 8192
    temperature: float = 0.6
    max_tokens: int = 400
    # Сколько секунд ждать, пока сервер загрузит модель.
    startup_timeout: float = 120.0


@dataclass
class AssistantConfig:
    name: str = "KAIRO"


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    assistant: AssistantConfig = field(default_factory=AssistantConfig)
    source: Path | None = None  # откуда загружен (None — только значения по умолчанию)


_SECTIONS = {"llm": LLMConfig, "assistant": AssistantConfig}


def _convert(cls, name: str, value, section: str):
    """Привести значение из TOML к типу поля dataclass."""
    f = next(f for f in fields(cls) if f.name == name)
    t = f.type
    where = "[%s] %s" % (section, name)
    if t in (Path, Path | None):
        if not isinstance(value, str):
            raise ConfigError("%s: ожидается путь-строка" % where)
        return Path(value).expanduser()
    if t is bool:
        if not isinstance(value, bool):
            raise ConfigError("%s: ожидается true или false" % where)
        return value
    if t is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError("%s: ожидается целое число" % where)
        return value
    if t is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError("%s: ожидается число" % where)
        return float(value)
    if t is str:
        if not isinstance(value, str):
            raise ConfigError("%s: ожидается строка" % where)
        return value
    return value


def load_config(path: Path | None = None) -> Config:
    """Загрузить конфиг. Без path — стандартный ~/.config/kairo/config.toml, если он есть."""
    explicit = path is not None
    path = Path(path).expanduser() if explicit else paths.config_file()
    cfg = Config()
    if not path.exists():
        if explicit:
            raise ConfigError("Конфиг не найден: %s" % path)
        return cfg
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError("Ошибка синтаксиса в %s: %s" % (path, e)) from e

    for section, values in raw.items():
        cls = _SECTIONS.get(section)
        if cls is None:
            raise ConfigError("Неизвестный раздел [%s] в %s" % (section, path))
        if not isinstance(values, dict):
            raise ConfigError("[%s] должен быть разделом с параметрами" % section)
        known = {f.name for f in fields(cls)}
        target = getattr(cfg, section)
        for key, value in values.items():
            if key not in known:
                raise ConfigError("Неизвестный параметр [%s] %s в %s" % (section, key, path))
            setattr(target, key, _convert(cls, key, value, section))
    cfg.source = path
    return cfg
