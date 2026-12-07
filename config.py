"""
config.py

Ruta de la carpeta de datos, en un solo lugar. Todos los scripts de
pipeline/ la importan de aca.

La ruta se toma, en este orden, de:
    1. la variable de entorno FACTOR_PLATFORM_DATA_ROOT;
    2. un archivo .env.local en la carpeta del repositorio, con una linea
       FACTOR_PLATFORM_DATA_ROOT=C:\\ruta\\a\\los\\datos\\SP500
       (.env.local no se sube al repositorio);
    3. si no hay ninguna de las dos, la carpeta data/SP500 dentro del repositorio.

Para ver que ruta esta usando:
    python config.py
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def _load_dotenv_local():
    env_path = REPO_ROOT / ".env.local"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv_local()

_env_value = os.environ.get("FACTOR_PLATFORM_DATA_ROOT")

if _env_value:
    DATA_ROOT = Path(_env_value)
else:
    DATA_ROOT = REPO_ROOT / "data" / "SP500"

PROCESSED_DIR = DATA_ROOT / "Processed"
RAW_DIR = DATA_ROOT / "Raw"
AUDIT_DIR = DATA_ROOT / "Audit"


if __name__ == "__main__":
    print(f"REPO_ROOT: {REPO_ROOT}")
    print(f"DATA_ROOT: {DATA_ROOT}")
    print(f"DATA_ROOT existe: {DATA_ROOT.exists()}")
    if not DATA_ROOT.exists():
        print(
            "\n>>> DATA_ROOT no existe en esa ruta. Configura "
            "FACTOR_PLATFORM_DATA_ROOT (variable de entorno o .env.local) "
            "apuntando a la carpeta de datos."
        )
