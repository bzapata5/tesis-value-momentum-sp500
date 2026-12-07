"""
04_download_corporate_actions.py

Etapa 4 del pipeline de la tesis — Corporate Actions.

VALIDACION PREVIA (04a_test_corporate_actions_fields.py)
--------------------------------------------------------
La cuenta LSEG utilizada confirmó empíricamente:

DIVIDENDOS
- TR.DivAnnouncementDate          OK
- TR.DivType                      OK
- TR.DivPaymentType               OK
- TR.DividendFrequency            OK
- TR.DivExDate                    OK
- TR.DivRecordDate                OK
- TR.DivPayDate                   OK
- TR.DivAdjustedGross             OK
- TR.DivUnadjustedGross           OK  <-- especialmente importante
- TR.DivAdjustedNet               OK
- TR.DivOriginalCurr              OK
- TR.CAIsRescinded                OK

CAPITAL CHANGES
- TR.CACorpActEventType           OK
- TR.CACorpActDesc                OK
- TR.CAAnnouncementDate           OK
- TR.CAExDate                     OK
- TR.CARecordDate                 OK
- TR.CAEffectiveDate              OK
- TR.CATermsOldShares             OK
- TR.CATermsNewShares             OK
- TR.CAAdjustmentFactor           OK
- TR.CAAdjustmentType             OK
- TR.CAIsRescinded                OK

TR.CAEventID y TR.CADateStatus fueron pedidos en el test pero no aparecieron
en la respuesta de esta cuenta. Por lo tanto NO se consideran campos
obligatorios del pipeline.

DECISION METODOLOGICA
---------------------
1) Los precios de la Etapa 3 son CRUDOS.
2) Para dividendos se preservan AMBOS montos:
       DivAdjustedGross
       DivUnadjustedGross
   El monto UNADJUSTED es el candidato natural para reconstruir el flujo de caja
   histórico sobre precios/acciones crudos. La decisión final se valida en la
   etapa de construcción de retornos.
3) Los capital changes se descargan sin filtrar por tipo. Esto trae splits,
   reverse splits y también eventos que NO deben modificar el precio, por
   ejemplo buybacks. Nada se aplica automáticamente.
4) Broad Events NO se descargan masivamente en esta etapa. El test mostró que
   EventType=ALL devuelve una capa muy amplia y repetitiva (incluyendo múltiples
   listings del mismo ex-dividend). Los eventos M&A se resolverán después de
   forma dirigida para securities que realmente lo necesiten.
5) Raw nunca se modifica.
6) Los eventos rescinded se conservan y se marcan; no se aplicarán
   económicamente.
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


# ============================================================================
# 0. CONFIGURACION
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]   # carpeta del repositorio

import sys  # noqa: E402
sys.path.append(str(PROJECT_ROOT))
from config import DATA_ROOT  # noqa: E402  ruta de datos centralizada (ver config.py)

INPUT_PATH = (
    DATA_ROOT
    / "Processed"
    / "SecurityMaster"
    / "security_master.csv"
)

RAW_DIR = DATA_ROOT / "Raw" / "CorporateActions"
PROCESSED_DIR = DATA_ROOT / "Processed" / "CorporateActions"
AUDIT_DIR = DATA_ROOT / "Audit" / "CorporateActions"

for d in (RAW_DIR, PROCESSED_DIR, AUDIT_DIR):
    d.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = RAW_DIR / "_checkpoint.json"
LOG_PATH = (
    AUDIT_DIR
    / f"04_download_corporate_actions_{datetime.now():%Y%m%d_%H%M%S}.log"
)

RESEARCH_START = date(1995, 1, 1)
RESEARCH_END = date(2025, 12, 31)

RIC_BATCH_SIZE = 40
YEAR_CHUNK_SIZE = 5

MAX_RETRIES = 5
RETRY_BACKOFF_SECONDS = 15
PAUSE_BETWEEN_REQUESTS = 1


# ============================================================================
# 1. CAMPOS CONFIRMADOS
# ============================================================================

DIVIDEND_FIELDS = [
    "TR.DivAnnouncementDate",
    "TR.DivType",
    "TR.DivPaymentType",
    "TR.DividendFrequency",
    "TR.DivExDate",
    "TR.DivRecordDate",
    "TR.DivPayDate",
    "TR.DivAdjustedGross",
    "TR.DivUnadjustedGross",
    "TR.DivAdjustedNet",
    "TR.DivOriginalCurr",
    "TR.CAIsRescinded",
]

CAPITAL_CHANGE_FIELDS = [
    "TR.CACorpActEventType",
    "TR.CACorpActDesc",
    "TR.CAAnnouncementDate",
    "TR.CAExDate",
    "TR.CARecordDate",
    "TR.CAEffectiveDate",
    "TR.CATermsOldShares",
    "TR.CATermsNewShares",
    "TR.CAAdjustmentFactor",
    "TR.CAAdjustmentType",
    "TR.CAIsRescinded",
]


# ============================================================================
# 2. LOGGING
# ============================================================================

def setup_logging() -> logging.Logger:
    logger = logging.getLogger("sp500_corporate_actions")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s"
    )

    fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


log = setup_logging()


# ============================================================================
# 3. CHECKPOINT
# ============================================================================

@dataclass
class Checkpoint:
    completed_dividends: list[str] = field(default_factory=list)
    completed_capital_changes: list[str] = field(default_factory=list)

    failed_dividend_rics: dict = field(default_factory=dict)
    failed_capital_change_rics: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "Checkpoint":
        if not CHECKPOINT_PATH.exists():
            return cls()

        data = json.loads(
            CHECKPOINT_PATH.read_text(encoding="utf-8")
        )

        known = set(cls.__dataclass_fields__.keys())

        return cls(
            **{
                k: v
                for k, v in data.items()
                if k in known
            }
        )

    def save(self) -> None:
        CHECKPOINT_PATH.write_text(
            json.dumps(self.__dict__, indent=2),
            encoding="utf-8",
        )


# ============================================================================
# 4. LSEG
# ============================================================================

def open_lseg_session():
    import lseg.data as ld

    ld.open_session()
    log.info("Sesion LSEG abierta correctamente.")
    return ld


def with_retries(
    fn,
    *args,
    description: str,
    **kwargs,
):
    last_exc: Optional[Exception] = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)

        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            wait = RETRY_BACKOFF_SECONDS * attempt

            log.warning(
                "Fallo en '%s' (intento %d/%d): %s. Reintento en %ds...",
                description,
                attempt,
                MAX_RETRIES,
                exc,
                wait,
            )

            time.sleep(wait)

    raise last_exc  # type: ignore[misc]


# ============================================================================
# 5. INPUT / BATCHES
# ============================================================================

def load_universe() -> list[str]:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"No existe {INPUT_PATH}. Correr primero la Etapa 2."
        )

    master = pd.read_csv(INPUT_PATH)

    if "RIC" not in master.columns:
        raise KeyError("security_master.csv no contiene columna RIC.")

    rics = sorted(
        master["RIC"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    log.info(
        "Universo cargado desde Security Master: %d RICs.",
        len(rics),
    )

    return rics


def make_ric_batches(
    rics: list[str],
    batch_size: int,
) -> list[list[str]]:
    return [
        rics[i:i + batch_size]
        for i in range(0, len(rics), batch_size)
    ]


def make_year_chunks() -> list[tuple[int, int]]:
    chunks = []
    y = RESEARCH_START.year

    while y <= RESEARCH_END.year:
        y_end = min(
            y + YEAR_CHUNK_SIZE - 1,
            RESEARCH_END.year,
        )

        chunks.append((y, y_end))
        y = y_end + 1

    return chunks


def chunk_dates(
    year_start: int,
    year_end: int,
) -> tuple[date, date]:
    start = date(year_start, 1, 1)
    end = date(year_end, 12, 31)

    if year_start == RESEARCH_START.year:
        start = RESEARCH_START

    if year_end == RESEARCH_END.year:
        end = RESEARCH_END

    return start, end


def checkpoint_key(
    batch_idx: int,
    year_start: int,
) -> str:
    return f"{batch_idx}:{year_start}"


# ============================================================================
# 6. FETCHERS
# ============================================================================

def fetch_dividends(
    ld,
    rics: list[str],
    start: date,
    end: date,
) -> pd.DataFrame:
    return ld.get_data(
        universe=rics,
        fields=DIVIDEND_FIELDS,
        parameters={
            "SDate": start.isoformat(),
            "EDate": end.isoformat(),
            "CAEventType": "SDI",
        },
        header_type=ld.HeaderType.NAME,
    )


def fetch_capital_changes(
    ld,
    rics: list[str],
    start: date,
    end: date,
) -> pd.DataFrame:
    # Sin CAEventType para traer todos los capital changes disponibles.
    return ld.get_data(
        universe=rics,
        fields=CAPITAL_CHANGE_FIELDS,
        parameters={
            "SDate": start.isoformat(),
            "EDate": end.isoformat(),
        },
        header_type=ld.HeaderType.NAME,
    )


# ============================================================================
# 7. FALLBACK RECURSIVO
# ============================================================================

def fetch_with_fallback(
    *,
    ld,
    rics: list[str],
    year_start: int,
    year_end: int,
    dataset_type: str,
    ckpt: Checkpoint,
    depth: int = 0,
) -> pd.DataFrame:

    start, end = chunk_dates(
        year_start,
        year_end,
    )

    if dataset_type == "dividends":
        fetcher = lambda xs: fetch_dividends(
            ld,
            xs,
            start,
            end,
        )
        failed_dict = ckpt.failed_dividend_rics

    elif dataset_type == "capital_changes":
        fetcher = lambda xs: fetch_capital_changes(
            ld,
            xs,
            start,
            end,
        )
        failed_dict = ckpt.failed_capital_change_rics

    else:
        raise ValueError(
            f"dataset_type desconocido: {dataset_type}"
        )

    try:
        return with_retries(
            fetcher,
            rics,
            description=(
                f"{dataset_type} {year_start}-{year_end} "
                f"({len(rics)} RICs, depth={depth})"
            ),
        )

    except Exception as exc:
        if len(rics) == 1:
            ric = rics[0]

            failed_dict.setdefault(ric, [])

            if year_start not in failed_dict[ric]:
                failed_dict[ric].append(year_start)

            ckpt.save()

            log.warning(
                "RIC '%s' fallo para %s %d-%d: %s",
                ric,
                dataset_type,
                year_start,
                year_end,
                exc,
            )

            return pd.DataFrame()

        mid = len(rics) // 2

        log.warning(
            "Batch %s de %d RICs fallo para %d-%d. "
            "Subdividiendo para aislar RIC problematico...",
            dataset_type,
            len(rics),
            year_start,
            year_end,
        )

        left = fetch_with_fallback(
            ld=ld,
            rics=rics[:mid],
            year_start=year_start,
            year_end=year_end,
            dataset_type=dataset_type,
            ckpt=ckpt,
            depth=depth + 1,
        )

        right = fetch_with_fallback(
            ld=ld,
            rics=rics[mid:],
            year_start=year_start,
            year_end=year_end,
            dataset_type=dataset_type,
            ckpt=ckpt,
            depth=depth + 1,
        )

        return pd.concat(
            [left, right],
            ignore_index=True,
        )


# ============================================================================
# 8. DESCARGA
# ============================================================================

def run_dataset_download(
    *,
    ld,
    rics: list[str],
    dataset_type: str,
    ckpt: Checkpoint,
) -> None:

    batches = make_ric_batches(
        rics,
        RIC_BATCH_SIZE,
    )

    year_chunks = make_year_chunks()

    if dataset_type == "dividends":
        completed = ckpt.completed_dividends
        prefix = "dividends"

    elif dataset_type == "capital_changes":
        completed = ckpt.completed_capital_changes
        prefix = "capital_changes"

    else:
        raise ValueError(dataset_type)

    total = len(batches) * len(year_chunks)
    counter = 0

    for batch_idx, batch in enumerate(batches):
        for year_start, year_end in year_chunks:
            counter += 1

            key = checkpoint_key(
                batch_idx,
                year_start,
            )

            out_path = (
                RAW_DIR
                / (
                    f"{prefix}_batch{batch_idx:03d}_"
                    f"{year_start}_{year_end}.csv"
                )
            )

            if key in completed and out_path.exists():
                log.info(
                    "[%s %d/%d] ya descargado, se omite.",
                    dataset_type,
                    counter,
                    total,
                )
                continue

            log.info(
                "[%s %d/%d] batch=%d | %d RICs | %d-%d",
                dataset_type,
                counter,
                total,
                batch_idx,
                len(batch),
                year_start,
                year_end,
            )

            df = fetch_with_fallback(
                ld=ld,
                rics=batch,
                year_start=year_start,
                year_end=year_end,
                dataset_type=dataset_type,
                ckpt=ckpt,
            )

            if not df.empty:
                df["_QueryYearStart"] = year_start
                df["_QueryYearEnd"] = year_end
                df["_DownloadedAt"] = datetime.now().isoformat(
                    timespec="seconds"
                )

            df.to_csv(
                out_path,
                index=False,
            )

            if key not in completed:
                completed.append(key)

            ckpt.save()

            log.info(
                "Guardado %s (%d filas).",
                out_path.name,
                len(df),
            )

            time.sleep(PAUSE_BETWEEN_REQUESTS)


def run_downloads(
    rics: list[str],
) -> None:
    ckpt = Checkpoint.load()

    ld = with_retries(
        open_lseg_session,
        description="apertura sesion LSEG",
    )

    try:
        log.info("=== A) DIVIDENDOS ===")

        run_dataset_download(
            ld=ld,
            rics=rics,
            dataset_type="dividends",
            ckpt=ckpt,
        )

        log.info("=== B) CAPITAL CHANGES ===")

        run_dataset_download(
            ld=ld,
            rics=rics,
            dataset_type="capital_changes",
            ckpt=ckpt,
        )

    finally:
        try:
            ld.close_session()
        except Exception:
            pass


# ============================================================================
# 9. CONSOLIDACION
# ============================================================================

def concat_raw(
    prefix: str,
) -> pd.DataFrame:
    files = sorted(
        RAW_DIR.glob(
            f"{prefix}_batch*.csv"
        )
    )

    if not files:
        return pd.DataFrame()

    frames = []

    for file in files:
        try:
            df = pd.read_csv(file)

            if not df.empty:
                frames.append(df)

        except pd.errors.EmptyDataError:
            pass

    if not frames:
        return pd.DataFrame()

    return pd.concat(
        frames,
        ignore_index=True,
    )


def find_col(
    df: pd.DataFrame,
    candidates: list[str],
) -> Optional[str]:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    return None


# ============================================================================
# 10. PROCESSED + AUDIT
# ============================================================================

def write_processed_and_audit(
    rics: list[str],
) -> None:
    ckpt = Checkpoint.load()

    dividends_raw = concat_raw("dividends")
    capital_raw = concat_raw("capital_changes")

    # ----------------------------------------------------------------------
    # Exact duplicate audit
    # ----------------------------------------------------------------------
    div_before = len(dividends_raw)
    cap_before = len(capital_raw)

    dividends = dividends_raw.drop_duplicates().copy()
    capital = capital_raw.drop_duplicates().copy()

    div_exact_dups = div_before - len(dividends)
    cap_exact_dups = cap_before - len(capital)

    # ----------------------------------------------------------------------
    # Guardar processed completo: NO filtrar rescinded, ceros, etc.
    # ----------------------------------------------------------------------
    dividends_path = PROCESSED_DIR / "dividends_all.csv"
    capital_path = PROCESSED_DIR / "capital_changes_all.csv"

    dividends.to_csv(
        dividends_path,
        index=False,
    )

    capital.to_csv(
        capital_path,
        index=False,
    )

    # ----------------------------------------------------------------------
    # Column mapping observado en test.
    # ----------------------------------------------------------------------
    div_ric_col = find_col(
        dividends,
        ["Instrument", "RIC"],
    )

    div_ex_col = find_col(
        dividends,
        [
            "TR.DIVEXDATE",
            "Dividend Ex Date",
            "Ex Date",
        ],
    )

    div_unadj_col = find_col(
        dividends,
        [
            "TR.DIVUNADJUSTEDGROSS",
            "Dividend Unadjusted Gross",
        ],
    )

    div_adj_col = find_col(
        dividends,
        [
            "TR.DIVADJUSTEDGROSS",
            "Dividend Adjusted Gross",
        ],
    )

    div_currency_col = find_col(
        dividends,
        [
            "TR.DIVORIGINALCURR",
            "Dividend Original Currency",
        ],
    )

    div_rescinded_col = find_col(
        dividends,
        [
            "TR.CAISRESCINDED",
            "Corporate Action Is Rescinded",
        ],
    )

    cap_ric_col = find_col(
        capital,
        ["Instrument", "RIC"],
    )

    cap_type_col = find_col(
        capital,
        [
            "TR.CACORPACTEVENTTYPE",
            "Corporate Action Event Type",
        ],
    )

    cap_factor_col = find_col(
        capital,
        [
            "TR.CAADJUSTMENTFACTOR",
            "Corporate Action Adjustment Factor",
            "Adjustment Factor",
        ],
    )

    cap_rescinded_col = find_col(
        capital,
        [
            "TR.CAISRESCINDED",
            "Corporate Action Is Rescinded",
        ],
    )

    # ----------------------------------------------------------------------
    # Economic dividend candidates:
    # NO reemplaza dividends_all.csv.
    #
    # Regla provisional:
    # - ex-date disponible
    # - gross unadjusted > 0
    # - no rescinded
    #
    # Esto elimina filas de frecuencia/placeholder con NaT y 0 que aparecieron
    # en el test, pero conserva el dataset completo por separado.
    # ----------------------------------------------------------------------
    dividends_economic = dividends.copy()

    if div_ex_col is not None:
        dividends_economic = dividends_economic[
            pd.to_datetime(
                dividends_economic[div_ex_col],
                errors="coerce",
            ).notna()
        ].copy()

    if div_unadj_col is not None:
        unadj_numeric = pd.to_numeric(
            dividends_economic[div_unadj_col],
            errors="coerce",
        )

        dividends_economic = dividends_economic[
            unadj_numeric > 0
        ].copy()

    if div_rescinded_col is not None:
        rescinded = (
            dividends_economic[div_rescinded_col]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(["true", "1", "yes"])
        )

        dividends_economic = dividends_economic[
            ~rescinded
        ].copy()

    dividends_economic.to_csv(
        PROCESSED_DIR
        / "dividends_economic_candidates.csv",
        index=False,
    )

    # ----------------------------------------------------------------------
    # Capital actions que POTENCIALMENTE ajustan precio:
    # factor != 1 y no rescinded.
    #
    # Todavía NO aplicamos el factor.
    # ----------------------------------------------------------------------
    capital_adjustment_candidates = capital.copy()

    if cap_factor_col is not None:
        factor_numeric = pd.to_numeric(
            capital_adjustment_candidates[
                cap_factor_col
            ],
            errors="coerce",
        )

        capital_adjustment_candidates = (
            capital_adjustment_candidates[
                factor_numeric.notna()
                & (factor_numeric != 1.0)
            ]
            .copy()
        )

    if cap_rescinded_col is not None:
        rescinded = (
            capital_adjustment_candidates[
                cap_rescinded_col
            ]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(["true", "1", "yes"])
        )

        capital_adjustment_candidates = (
            capital_adjustment_candidates[
                ~rescinded
            ]
            .copy()
        )

    capital_adjustment_candidates.to_csv(
        PROCESSED_DIR
        / "capital_adjustment_candidates.csv",
        index=False,
    )

    # ----------------------------------------------------------------------
    # Auditoria
    # ----------------------------------------------------------------------
    div_rics = (
        set(
            dividends[div_ric_col]
            .dropna()
            .astype(str)
        )
        if div_ric_col is not None
        else set()
    )

    cap_rics = (
        set(
            capital[cap_ric_col]
            .dropna()
            .astype(str)
        )
        if cap_ric_col is not None
        else set()
    )

    event_type_counts = (
        capital[cap_type_col]
        .value_counts(dropna=False)
        .to_dict()
        if cap_type_col is not None
        else {}
    )

    missing_unadjusted = (
        int(
            dividends[
                div_unadj_col
            ].isna().sum()
        )
        if div_unadj_col is not None
        else None
    )

    missing_ex_date = (
        int(
            pd.to_datetime(
                dividends[div_ex_col],
                errors="coerce",
            ).isna().sum()
        )
        if div_ex_col is not None
        else None
    )

    zero_or_negative_unadjusted = None

    if div_unadj_col is not None:
        numeric = pd.to_numeric(
            dividends[div_unadj_col],
            errors="coerce",
        )

        zero_or_negative_unadjusted = int(
            (
                numeric.notna()
                & (numeric <= 0)
            ).sum()
        )

    report = {
        "generated_at": datetime.now().isoformat(),
        "period": {
            "start": RESEARCH_START.isoformat(),
            "end": RESEARCH_END.isoformat(),
        },
        "universe": {
            "n_rics": len(rics),
        },
        "dividends": {
            "n_rows_all": int(len(dividends)),
            "n_rows_economic_candidates": int(
                len(dividends_economic)
            ),
            "n_rics_with_any_dividend_rows": len(div_rics),
            "n_exact_duplicate_rows_removed": div_exact_dups,
            "unadjusted_gross_column": div_unadj_col,
            "adjusted_gross_column": div_adj_col,
            "currency_column": div_currency_col,
            "ex_date_column": div_ex_col,
            "rescinded_column": div_rescinded_col,
            "n_missing_unadjusted_gross": missing_unadjusted,
            "n_missing_ex_date": missing_ex_date,
            "n_zero_or_negative_unadjusted_gross": (
                zero_or_negative_unadjusted
            ),
            "failed_rics": ckpt.failed_dividend_rics,
        },
        "capital_changes": {
            "n_rows_all": int(len(capital)),
            "n_rows_adjustment_candidates": int(
                len(capital_adjustment_candidates)
            ),
            "n_rics_with_any_capital_change_rows": len(cap_rics),
            "n_exact_duplicate_rows_removed": cap_exact_dups,
            "event_type_column": cap_type_col,
            "adjustment_factor_column": cap_factor_col,
            "rescinded_column": cap_rescinded_col,
            "event_type_counts": event_type_counts,
            "failed_rics": ckpt.failed_capital_change_rics,
        },
        "notes": [
            (
                "dividends_all.csv y capital_changes_all.csv preservan "
                "todo el contenido procesado sin aplicar economicamente."
            ),
            (
                "dividends_economic_candidates.csv es un filtro provisional: "
                "ExDate no nulo + DivUnadjustedGross > 0 + no rescinded."
            ),
            (
                "capital_adjustment_candidates.csv es un filtro provisional: "
                "AdjustmentFactor no nulo y distinto de 1 + no rescinded."
            ),
            (
                "Broad Events no se descargaron masivamente porque el test "
                "EventType=ALL mostro mucho ruido/duplicacion por listings. "
                "M&A se consultara de forma dirigida posteriormente."
            ),
        ],
    }

    audit_path = (
        AUDIT_DIR
        / "corporate_actions_audit_report.json"
    )

    audit_path.write_text(
        json.dumps(
            report,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    log.info(
        "----- RESUMEN CORPORATE ACTIONS -----"
    )
    log.info(
        "Dividend rows (all): %d",
        len(dividends),
    )
    log.info(
        "Dividend economic candidates: %d",
        len(dividends_economic),
    )
    log.info(
        "Capital-change rows (all): %d",
        len(capital),
    )
    log.info(
        "Capital adjustment candidates: %d",
        len(capital_adjustment_candidates),
    )
    log.info(
        "RICs with dividend rows: %d",
        len(div_rics),
    )
    log.info(
        "RICs with capital-change rows: %d",
        len(cap_rics),
    )
    log.info(
        "Audit: %s",
        audit_path,
    )


# ============================================================================
# 11. MAIN
# ============================================================================

def main() -> None:
    log.info(
        "=== Etapa 4: Corporate Actions ==="
    )
    log.info(
        "Research: %s -> %s",
        RESEARCH_START,
        RESEARCH_END,
    )
    log.info(
        "Broad Events: NO se descargan masivamente en esta etapa."
    )

    rics = load_universe()

    run_downloads(rics)

    log.info(
        "Consolidando y auditando Corporate Actions..."
    )

    write_processed_and_audit(rics)

    log.info(
        "=== Etapa 4 descarga completa. "
        "NO calcular retornos todavia; revisar Audit/CorporateActions. ==="
    )


if __name__ == "__main__":
    main()