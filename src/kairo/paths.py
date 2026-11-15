"""Где KAIRO хранит конфиг, данные и журналы (по стандарту XDG).

Код живёт в репозитории, а всё личное — в домашних папках пользователя:
    конфиг   — ~/.config/kairo/
    данные   — ~/.local/share/kairo/   (память, история)
    состояние — ~/.local/state/kairo/  (журнал ошибок)
Переменные XDG_*_HOME переопределяют базовые папки.
"""

import os
from pathlib import Path

APP = "kairo"


def _xdg(var: str, default: str) -> Path:
    base = os.environ.get(var)
    return Path(base) if base else Path.home() / default


def config_dir() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config") / APP


def data_dir() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share") / APP


def state_dir() -> Path:
    return _xdg("XDG_STATE_HOME", ".local/state") / APP


def config_file() -> Path:
    return config_dir() / "config.toml"
