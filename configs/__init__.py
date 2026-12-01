"""Configuración compartida del proyecto.

`ROOT_DIR` apunta siempre a la raíz del repositorio, sin importar desde qué
carpeta se ejecute un flow, la API o los tests.
"""
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "config.yaml"


def cargar_config(ruta: Path | str | None = None) -> dict:
    """Lee el YAML de configuración (por defecto `configs/config.yaml`)."""
    ruta = Path(ruta) if ruta else CONFIG_PATH
    with open(ruta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ruta_proyecto(relativa: str | Path) -> Path:
    """Convierte una ruta relativa a la raíz del proyecto en absoluta."""
    ruta = Path(relativa)
    return ruta if ruta.is_absolute() else ROOT_DIR / ruta
