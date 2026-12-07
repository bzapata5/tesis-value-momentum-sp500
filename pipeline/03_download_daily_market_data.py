"""
03_download_daily_market_data.py

Etapa 3 del pipeline (ver README seccion 22 y 38).

Objetivo
--------
Descargar precios diarios CRUDOS (Open, High, Low, Close, Volume) para
todas las securities del Security Master, 01/01/1995 - 31/12/2025.

Decision metodologica confirmada empiricamente antes de este script (ver
test_price_adjustment_methods.py):

    - get_history(..., adjustments='RTS') devolvio EXACTAMENTE los mismos
      valores que adjustments='unadjusted' -> el parametro no esta
      aplicando ningun ajuste en esta cuenta.
    - TR.PriceClose(Adjusted=0/1) via get_data fallo directamente con
      LDError: "The 'ADJUSTED' is unrecognized" -> ese mecanismo no esta
      disponible en el entitlement de esta cuenta.

Por lo tanto: NINGUN mecanismo de ajuste de LSEG es confiable/disponible
aca. Este script baja precios CRUDOS unicamente. El ajuste por splits y
dividendos se hara LOCALMENTE en Python en una etapa posterior, a partir
de:
    - este archivo de precios crudos;
    - 04_download_corporate_actions.py (splits, dividendos).

Esto es coherente con el README original: "Los retornos se calcularan
localmente."

Este script NO calcula retornos ni aplica ningun ajuste. Solo descarga y
audita precios crudos.

Reglas metodologicas respetadas (ver README seccion 40 y 42):
    - Universo completo del Security Master, sin filtrar por elegibilidad
      todavia (eso se aplica recien al construir portfolios, no antes).
    - No se interpolan gaps de precio (regla 6).
    - No se corrige nada en silencio: securities sin datos, con precios
      <= 0, o con fechas duplicadas quedan documentadas en el audit, no
      se descartan del dataset.
    - Descarga resumible por checkpoint doble (batch de RICs x rango de
      anios), por la cuenta compartida de la universidad.

Uso:
    python 03_download_daily_market_data.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# 0. CONFIGURACION
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]   # carpeta del repositorio

import sys  # noqa: E402
sys.path.append(str(PROJECT_ROOT))
from config import DATA_ROOT  # noqa: E402  ruta de datos centralizada (ver config.py)
INPUT_PATH = DATA_ROOT / "Processed" / "SecurityMaster" / "security_master.csv"

RAW_DIR = DATA_ROOT / "Raw" / "MarketData"
PROCESSED_DIR = DATA_ROOT / "Processed" / "MarketData"
AUDIT_DIR = DATA_ROOT / "Audit" / "MarketData"

for d in (RAW_DIR, PROCESSED_DIR, AUDIT_DIR):
    d.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = RAW_DIR / "_checkpoint.json"
LOG_PATH = AUDIT_DIR / f"03_download_daily_market_data_{datetime.now():%Y%m%d_%H%M%S}.log"

RESEARCH_START = date(1995, 1, 1)
RESEARCH_END = date(2025, 12, 31)

RIC_BATCH_SIZE = 50
YEAR_CHUNK_SIZE = 5  # anios por request, para no pedir 31 anios de una

MAX_RETRIES = 5
RETRY_BACKOFF_SECONDS = 15

# Campos de Historical Pricing (NO son campos TR.*, son field codes de
# mercado). Confirmado funcionando en test_price_adjustment_methods.py.
PRICE_FIELDS = ["OPEN_PRC", "HIGH_1", "LOW_1", "TRDPRC_1", "ACVOL_UNS"]
FIELD_RENAME = {
    "OPEN_PRC": "Open",
    "HIGH_1": "High",
    "LOW_1": "Low",
    "TRDPRC_1": "Close",
    "ACVOL_UNS": "Volume",
}


# ---------------------------------------------------------------------------
# 1. LOGGING
# ---------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    logger = logging.getLogger("sp500_market_data")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")

    fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


log = setup_logging()


# ---------------------------------------------------------------------------
# 2. CHECKPOINT / RESUMABILIDAD
# ---------------------------------------------------------------------------

@dataclass
class Checkpoint:
    # cada entrada completada se guarda como "batchidx:yearstart"
    completed: list[str] = field(default_factory=list)
    # RICs que fallaron de forma aislada (no bloquean el resto)
    failed_rics: dict = field(default_factory=dict)  # ric -> lista de "yearstart" que fallaron

    @classmethod
    def load(cls) -> "Checkpoint":
        if CHECKPOINT_PATH.exists():
            data = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
            known = {"completed", "failed_rics"}
            data = {k: v for k, v in data.items() if k in known}
            return cls(**data)
        return cls()

    def save(self) -> None:
        CHECKPOINT_PATH.write_text(
            json.dumps(self.__dict__, indent=2), encoding="utf-8"
        )

    def is_done(self, batch_idx: int, year_start: int) -> bool:
        return f"{batch_idx}:{year_start}" in self.completed

    def mark_done(self, batch_idx: int, year_start: int) -> None:
        self.completed.append(f"{batch_idx}:{year_start}")
        self.save()

    def mark_ric_failed(self, ric: str, year_start: int) -> None:
        self.failed_rics.setdefault(ric, [])
        if year_start not in self.failed_rics[ric]:
            self.failed_rics[ric].append(year_start)
        self.save()


# ---------------------------------------------------------------------------
# 3. SESION LSEG
# ---------------------------------------------------------------------------

def open_lseg_session():
    import lseg.data as ld

    ld.open_session()
    log.info("Sesion LSEG abierta correctamente.")
    return ld


def with_retries(fn, *args, description: str, **kwargs):
    last_exc: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            wait = RETRY_BACKOFF_SECONDS * attempt
            log.warning(
                "Fallo en '%s' (intento %d/%d): %s. Reintentando en %ds...",
                description, attempt, MAX_RETRIES, exc, wait,
            )
            time.sleep(wait)
    log.error("'%s' fallo tras %d intentos.", description, MAX_RETRIES)
    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 4. INPUT / BATCHES
# ---------------------------------------------------------------------------

def load_universe() -> list[str]:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"No se encuentra {INPUT_PATH}. Correr primero la Etapa 2 "
            f"(02_build_security_master.py)."
        )
    df = pd.read_csv(INPUT_PATH)
    rics = sorted(df["RIC"].dropna().unique().tolist())
    log.info("Universo cargado desde Security Master: %d RICs.", len(rics))
    return rics


def make_ric_batches(rics: list[str], batch_size: int) -> list[list[str]]:
    return [rics[i:i + batch_size] for i in range(0, len(rics), batch_size)]


def make_year_chunks(start: date, end: date, chunk_years: int) -> list[tuple[int, int]]:
    chunks = []
    y = start.year
    while y <= end.year:
        y_end = min(y + chunk_years - 1, end.year)
        chunks.append((y, y_end))
        y = y_end + 1
    return chunks


# ---------------------------------------------------------------------------
# 5. DESCARGA CRUDA (con fallback recursivo por RIC problematico)
# ---------------------------------------------------------------------------

def fetch_history(ld, rics: list[str], start: date, end: date) -> pd.DataFrame:
    return ld.get_history(
        universe=rics,
        fields=PRICE_FIELDS,
        interval="daily",
        start=start.isoformat(),
        end=end.isoformat(),
    )


def reshape_to_long(raw: pd.DataFrame, rics: list[str]) -> pd.DataFrame:
    """Convierte el resultado de get_history (wide, posiblemente
    multi-columna por RIC) a formato largo: Date, RIC, Open, High, Low,
    Close, Volume.
    """
    raw = raw.copy()
    raw.index.name = "Date"

    if isinstance(raw.columns, pd.MultiIndex):
        # columnas tipo (RIC, Field)
        frames = []
        for ric in rics:
            if ric not in raw.columns.get_level_values(0):
                continue
            sub = raw[ric].copy()
            sub = sub.rename(columns=FIELD_RENAME)
            sub["RIC"] = ric
            sub = sub.reset_index()
            frames.append(sub)
        if not frames:
            return pd.DataFrame(columns=["Date", "RIC"] + list(FIELD_RENAME.values()))
        long_df = pd.concat(frames, ignore_index=True)
    else:
        # un solo RIC: columnas planas
        sub = raw.rename(columns=FIELD_RENAME)
        sub["RIC"] = rics[0]
        long_df = sub.reset_index()

    keep_cols = ["Date", "RIC"] + [c for c in FIELD_RENAME.values() if c in long_df.columns]
    return long_df[keep_cols]


def fetch_batch_with_fallback(
    ld, rics: list[str], year_start: int, year_end: int, ckpt: Checkpoint, depth: int = 0
) -> pd.DataFrame:
    """Intenta bajar el batch completo. Si falla, lo subdivide
    recursivamente para aislar el/los RIC problematicos en vez de perder
    todo el batch. Los RICs que fallan incluso solos quedan registrados
    en el checkpoint y se excluyen (con log), no detienen el pipeline.
    """
    start = date(year_start, 1, 1)
    end = date(year_end, 12, 31)

    try:
        raw = with_retries(
            fetch_history, ld, rics, start, end,
            description=f"historia {year_start}-{year_end} ({len(rics)} RICs, profundidad {depth})",
        )
        return reshape_to_long(raw, rics)
    except Exception as exc:
        if len(rics) == 1:
            log.warning(
                "RIC '%s' no se pudo descargar para %d-%d tras reintentos "
                "(%s). Se registra como fallido y se continua con el "
                "resto del universo.",
                rics[0], year_start, year_end, exc,
            )
            ckpt.mark_ric_failed(rics[0], year_start)
            return pd.DataFrame(columns=["Date", "RIC"] + list(FIELD_RENAME.values()))

        log.warning(
            "Batch de %d RICs fallo para %d-%d (%s). Subdividiendo para "
            "aislar el/los RIC problematicos...",
            len(rics), year_start, year_end, exc,
        )
        mid = len(rics) // 2
        left = fetch_batch_with_fallback(ld, rics[:mid], year_start, year_end, ckpt, depth + 1)
        right = fetch_batch_with_fallback(ld, rics[mid:], year_start, year_end, ckpt, depth + 1)
        return pd.concat([left, right], ignore_index=True)


def run_downloads(rics: list[str]) -> None:
    ckpt = Checkpoint.load()
    ld = with_retries(open_lseg_session, description="apertura de sesion LSEG")

    ric_batches = make_ric_batches(rics, RIC_BATCH_SIZE)
    year_chunks = make_year_chunks(RESEARCH_START, RESEARCH_END, YEAR_CHUNK_SIZE)

    total = len(ric_batches) * len(year_chunks)
    log.info(
        "Universo dividido en %d batches de RICs x %d chunks de anios = %d descargas.",
        len(ric_batches), len(year_chunks), total,
    )

    done_count = 0
    for batch_idx, batch in enumerate(ric_batches):
        for year_start, year_end in year_chunks:
            done_count += 1
            if ckpt.is_done(batch_idx, year_start):
                log.info(
                    "[%d/%d] Batch %d, anios %d-%d ya descargado, se omite.",
                    done_count, total, batch_idx, year_start, year_end,
                )
                continue

            log.info(
                "[%d/%d] Descargando batch %d (%d RICs), anios %d-%d...",
                done_count, total, batch_idx, len(batch), year_start, year_end,
            )
            long_df = fetch_batch_with_fallback(ld, batch, year_start, year_end, ckpt)

            out_path = RAW_DIR / f"prices_batch{batch_idx:03d}_{year_start}_{year_end}.csv"
            long_df.to_csv(out_path, index=False)
            ckpt.mark_done(batch_idx, year_start)
            log.info("Guardado %s (%d filas).", out_path.name, len(long_df))
            time.sleep(1)

    if ckpt.failed_rics:
        log.warning(
            "%d RICs tuvieron al menos un chunk de anios fallido. Ver "
            "checkpoint (%s) y el audit report para el detalle.",
            len(ckpt.failed_rics), CHECKPOINT_PATH,
        )

    log.info("Descarga cruda de precios completa.")


# ---------------------------------------------------------------------------
# 6. PROCESADO Y AUDITORIA
# ---------------------------------------------------------------------------

def build_processed_prices() -> tuple[pd.DataFrame, dict]:
    audit: dict = {"issues": []}

    files = sorted(RAW_DIR.glob("prices_batch*.csv"))
    if not files:
        raise FileNotFoundError(f"No hay batches de precios en {RAW_DIR}. Correr run_downloads() primero.")

    log.info("Consolidando %d archivos crudos de precios...", len(files))
    prices = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    prices["Date"] = pd.to_datetime(prices["Date"])

    # --- duplicados exactos (mismo RIC + Date + valores) ---
    n_before = len(prices)
    prices = prices.drop_duplicates()
    n_after_exact_dedup = len(prices)
    if n_before != n_after_exact_dedup:
        audit["issues"].append(
            f"{n_before - n_after_exact_dedup} filas eran duplicados exactos "
            f"(mismo RIC+Date+valores) y se eliminaron. Esto puede pasar "
            f"por solapamiento entre chunks de anios; no se considera "
            f"perdida de informacion."
        )

    # --- duplicados de (RIC, Date) con valores DISTINTOS: esto si es grave ---
    dup_mask = prices.duplicated(subset=["RIC", "Date"], keep=False)
    conflicting_dups = prices[dup_mask].sort_values(["RIC", "Date"])
    audit["n_conflicting_duplicate_rows"] = int(len(conflicting_dups))
    if len(conflicting_dups) > 0:
        audit["issues"].append(
            f"{len(conflicting_dups)} filas tienen (RIC, Date) duplicado "
            f"con valores DISTINTOS entre si. NO se eliminan ni se "
            f"promedian automaticamente: quedan todas en el processed "
            f"para revision manual. Ver 'conflicting_duplicates.csv' en "
            f"el audit."
        )
        conflicting_dups.to_csv(AUDIT_DIR / "conflicting_duplicates.csv", index=False)

    # --- precios <= 0 ---
    price_cols = ["Open", "High", "Low", "Close"]
    non_positive = prices[(prices[price_cols] <= 0).any(axis=1)]
    audit["n_non_positive_price_rows"] = int(len(non_positive))
    if len(non_positive) > 0:
        audit["issues"].append(
            f"{len(non_positive)} filas tienen algun precio <= 0. Quedan "
            f"en el dataset (regla: no modificar/descartar en silencio), "
            f"documentadas en 'non_positive_prices.csv'."
        )
        non_positive.to_csv(AUDIT_DIR / "non_positive_prices.csv", index=False)

    # --- cobertura por RIC ---
    coverage = prices.groupby("RIC")["Date"].agg(["min", "max", "count"]).reset_index()
    coverage.columns = ["RIC", "FirstDate", "LastDate", "NumObservations"]
    coverage_path = PROCESSED_DIR / "coverage_by_ric.csv"
    coverage.to_csv(coverage_path, index=False)

    # --- RICs del universo sin NINGUN precio ---
    universe_rics = set(load_universe())
    rics_with_data = set(prices["RIC"].unique())
    rics_without_data = sorted(universe_rics - rics_with_data)
    audit["rics_without_any_price_data"] = rics_without_data
    if rics_without_data:
        audit["issues"].append(
            f"{len(rics_without_data)} RICs del universo no tienen NINGUN "
            f"dato de precio descargado (ver checkpoint failed_rics para "
            f"el detalle de por que fallaron). Quedan en el universo, "
            f"NO se eliminan; se resuelve mas adelante si corresponde."
        )

    prices = prices.sort_values(["RIC", "Date"]).reset_index(drop=True)

    return prices, audit


def write_audit_report(prices: pd.DataFrame, audit: dict) -> None:
    ckpt = Checkpoint.load()

    report = {
        "generated_at": datetime.now().isoformat(),
        "counts": {
            "n_rows_total": int(len(prices)),
            "n_rics_with_data": int(prices["RIC"].nunique()),
            "n_conflicting_duplicate_rows": audit.get("n_conflicting_duplicate_rows", 0),
            "n_non_positive_price_rows": audit.get("n_non_positive_price_rows", 0),
            "n_rics_without_any_price_data": len(audit.get("rics_without_any_price_data", [])),
            "n_rics_with_partial_failures": len(ckpt.failed_rics),
        },
        "rics_without_any_price_data": audit.get("rics_without_any_price_data", []),
        "rics_with_partial_year_failures": ckpt.failed_rics,
        "other_issues": audit.get("issues", []),
    }

    out_path = AUDIT_DIR / "market_data_audit_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info("Reporte de auditoria escrito en %s", out_path)

    log.info("----- RESUMEN DE AUDITORIA — MARKET DATA -----")
    for k, v in report["counts"].items():
        log.info("%s: %s", k, v)
    if report["other_issues"]:
        log.warning("Otros issues detectados (%d), ver JSON de auditoria.", len(report["other_issues"]))


# ---------------------------------------------------------------------------
# 7. MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    log.info("=== Etapa 3: Daily Market Data (precios CRUDOS, sin ajuste) ===")
    log.info("PROJECT_ROOT resuelto en: %s", PROJECT_ROOT)
    log.info(
        "Recordatorio metodologico: el ajuste por splits/dividendos se "
        "hace LOCALMENTE en una etapa posterior, no via LSEG (ver "
        "docstring del script)."
    )

    rics = load_universe()
    run_downloads(rics)

    log.info("Construyendo dataset procesado de precios...")
    prices, audit = build_processed_prices()

    prices_path = PROCESSED_DIR / "daily_prices_raw.csv"
    prices.to_csv(prices_path, index=False)
    log.info("Precios procesados guardados en %s (%d filas).", prices_path, len(prices))

    write_audit_report(prices, audit)

    log.info(
        "=== Etapa 3 completa. Revisar %s antes de avanzar a la Etapa 4 "
        "(04_download_corporate_actions.py). ===",
        AUDIT_DIR,
    )


if __name__ == "__main__":
    main()