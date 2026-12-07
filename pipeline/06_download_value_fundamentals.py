"""
06_download_value_fundamentals.py

Etapa 06 — Descarga de fundamentals trimestrales para Value.

METODOLOGIA
-----------
Universo:
    Data/SP500/Processed/Membership/research_universe_1995_2025.csv

Para cada RIC:
    QueryStartDate = FirstEligibleDate - 6 meses fiscales/trimestres
                   = FirstEligibleDate - 18 meses calendario

    QueryEndDate   = 2025-12-31

IMPORTANTE:
- Los 6 trimestres previos NO vuelven elegible al instrumento antes.
- Solo proveen historia suficiente para construir TTM cuando la security
  entra al universo.
- Se descarga ReportingState=Orig para preservar la informacion originalmente
  reportada y poder definir posteriormente reglas point-in-time.
- NO se define lag en esta etapa.
- NO se calcula P/B, P/E, TEV/EBITDA, P/FCF ni EV/Sales.
- NO se hace forward-fill.
- NO se filtran observaciones por AnnouncementDate.
- NO se calculan retornos.

METRICAS OBJETIVO POSTERIORES
-----------------------------
1. P/B
2. P/E
3. TEV / EBITDA
4. P / FCF
5. EV / Sales (extension / robustness)

FUNDAMENTALS DESCARGADOS
------------------------
Income Statement:
- Total Revenue
- EBITDA
- Income before discontinued operations / extraordinary items

Balance Sheet:
- Common Equity
- Total Debt
- Long-Term Debt
- Cash & Short-Term Investments
- Debt + Preferred Equity + Minority Interest
- Minority Interest
- Total Assets (control)

Cash Flow:
- Net Cash Flow from Operations
- Levered Free Operating Cash Flow (se conserva como campo auxiliar/control)

Shares:
- Common Shares Outstanding

Metadata:
- Period End Date
- Fiscal Period
- Original Announcement Date (INC/BAL/CAS)
- Statement Date (INC/BAL/CAS)
- field-specific dates para controlar alineacion

NOTA FCF
--------
Serur define FCF = CFO - CAPEX. Este script descarga CFO y ademas LeveredFOCF
como control. El item exacto de CAPEX debe validarse en Data Item Browser /
preflight antes de usarlo para la metrica final. No se sustituye silenciosamente
la definicion de Serur por LeveredFOCF.

OUTPUTS
-------
Raw:
    Data/SP500/Raw/Fundamentals/ValueQuarterly/<RIC_SAFE>.csv

Processed:
    Data/SP500/Processed/Fundamentals/value_fundamentals_quarterly_raw.csv

Audit:
    Data/SP500/Audit/Fundamentals/value_fundamentals_download_audit.json
    Data/SP500/Audit/Fundamentals/value_fundamentals_failed_rics.csv
    Data/SP500/Audit/Fundamentals/value_fundamentals_coverage_by_ric.csv

Checkpoint:
    Data/SP500/Raw/Fundamentals/ValueQuarterly/checkpoint_completed_rics.csv
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd


# ============================================================================
# 0. CONFIG
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]   # carpeta del repositorio

import sys  # noqa: E402
sys.path.append(str(PROJECT_ROOT))
from config import DATA_ROOT  # noqa: E402  ruta de datos centralizada (ver config.py)

UNIVERSE_PATH = (
    DATA_ROOT
    / "Processed"
    / "Membership"
    / "research_universe_1995_2025.csv"
)

RAW_DIR = (
    DATA_ROOT
    / "Raw"
    / "Fundamentals"
    / "ValueQuarterly"
)

PROCESSED_DIR = (
    DATA_ROOT
    / "Processed"
    / "Fundamentals"
)

AUDIT_DIR = (
    DATA_ROOT
    / "Audit"
    / "Fundamentals"
)

for d in [
    RAW_DIR,
    PROCESSED_DIR,
    AUDIT_DIR,
]:
    d.mkdir(
        parents=True,
        exist_ok=True,
    )

CHECKPOINT_PATH = (
    RAW_DIR
    / "checkpoint_completed_rics.csv"
)

FINAL_PATH = (
    PROCESSED_DIR
    / "value_fundamentals_quarterly_raw.csv"
)

AUDIT_JSON_PATH = (
    AUDIT_DIR
    / "value_fundamentals_download_audit.json"
)

FAILED_PATH = (
    AUDIT_DIR
    / "value_fundamentals_failed_rics.csv"
)

COVERAGE_PATH = (
    AUDIT_DIR
    / "value_fundamentals_coverage_by_ric.csv"
)

END_DATE = pd.Timestamp(
    "2025-12-31"
)

PRE_ELIGIBILITY_MONTHS = 18

MAX_RETRIES = 4
RETRY_SECONDS = 3

# Una pequeña pausa reduce problemas de backend.
PAUSE_BETWEEN_RICS = 1.0

# ----------------------------------------------------------------------------
# Rate limiting (HTTP 429) — politica SEPARADA de los reintentos genericos.
#
# Motivo: en la corrida anterior, LSEG empezo a devolver 429 Too Many
# Requests de forma sistematica a partir de ~RIC 530/1272. Con el backoff
# corto generico (3s/6s/9s/12s) cada security agotaba sus reintentos en
# segundos y quedaba marcada como FAILED, aunque el problema no era falta
# de datos sino throttling. Este backoff largo y especifico existe para
# darle tiempo real a LSEG de liberar la ventana de rate limit antes de
# reintentar, en vez de insistir rapido y agotar los intentos en vano.
# ----------------------------------------------------------------------------

RATE_LIMIT_BACKOFF_SCHEDULE = [30, 60, 120, 240]  # segundos, uno por intento

# Si varios RICs DISTINTOS seguidos terminan en 429 (no solo reintentos
# dentro de un mismo RIC), es señal de que el rate limit es a nivel
# cuenta/sesion, no del instrumento puntual. En ese caso conviene frenar
# TODO el script un rato en vez de seguir golpeando la API RIC por RIC.
CONSECUTIVE_RATE_LIMIT_THRESHOLD = 3
GLOBAL_COOLDOWN_SECONDS = 300  # 5 minutos


# ============================================================================
# 1. LSEG FIELDS
# ============================================================================

FIELDS = [
    # ------------------------------------------------------------------------
    # Temporal anchors
    # ------------------------------------------------------------------------
    "TR.F.PeriodEndDate",
    "TR.F.PeriodEndDate.fperiod",

    # Publication / statement metadata by statement type
    "TR.F.OriginalAnnouncementDate(StType=INC)",
    "TR.F.StatementDate(StType=INC)",

    "TR.F.OriginalAnnouncementDate(StType=BAL)",
    "TR.F.StatementDate(StType=BAL)",

    "TR.F.OriginalAnnouncementDate(StType=CAS)",
    "TR.F.StatementDate(StType=CAS)",

    # ------------------------------------------------------------------------
    # Income Statement
    # ------------------------------------------------------------------------
    "TR.F.TotRevenue.date",
    "TR.F.TotRevenue.fperiod",
    "TR.F.TotRevenue",

    "TR.F.EBITDA.date",
    "TR.F.EBITDA.fperiod",
    "TR.F.EBITDA",

    "TR.F.IncBefDiscOpsExordItems.date",
    "TR.F.IncBefDiscOpsExordItems.fperiod",
    "TR.F.IncBefDiscOpsExordItems",

    # ------------------------------------------------------------------------
    # Balance Sheet
    # ------------------------------------------------------------------------
    "TR.F.ComEqTot.date",
    "TR.F.ComEqTot.fperiod",
    "TR.F.ComEqTot",

    "TR.F.DebtTot",
    "TR.F.DebtLTTot",

    "TR.F.CashSTInvstTot",

    # Useful for later TEV construction / checks.
    "TR.F.DebtInclPrefEqMinIntrTot",
    "TR.F.MinIntr",

    "TR.F.TotAssets",

    # ------------------------------------------------------------------------
    # Cash Flow
    # ------------------------------------------------------------------------
    "TR.F.NetCashFlowOp.date",
    "TR.F.NetCashFlowOp.fperiod",
    "TR.F.NetCashFlowOp",

    # Auxiliary only. Do not silently use as Serur's CFO-CAPEX definition.
    "TR.F.LeveredFOCF",

    # ------------------------------------------------------------------------
    # Shares
    # ------------------------------------------------------------------------
    "TR.F.ComShrOutsTot",
]


PARAMETERS_BASE = {
    "Period": "FQ0",
    "Frq": "FQ",
    "ReportingState": "Orig",

    # USD is convenient because the securities are US-listed and the
    # market-value side of the ratios will be in USD.
    "Curn": "USD",

    # Preserve full units rather than millions.
    "Scale": 0,
}


# ============================================================================
# 2. LOGGING
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(message)s"
    ),
)

logger = logging.getLogger(
    "value_fundamentals"
)


class RateLimitError(Exception):
    """LSEG devolvio HTTP 429 (Too Many Requests). Distinto de un error
    real de datos: no significa que el RIC carezca de fundamentals."""
    pass


def is_rate_limit_error(exc: Exception) -> bool:
    """Deteccion best-effort de un 429 dentro de la excepcion cruda que
    tira lseg-data (no siempre viene tipada, a veces es un string dentro
    del mensaje de una excepcion generica del transporte HTTP)."""
    msg = str(exc).lower()
    return (
        "429" in msg
        or "too many requests" in msg
        or "rate limit" in msg
        or "throttl" in msg
    )


# ============================================================================
# 3. HELPERS
# ============================================================================

def safe_ric_filename(
    ric: str,
) -> str:

    replacements = {
        "/": "_",
        "\\": "_",
        ":": "_",
        "*": "_",
        "?": "_",
        '"': "_",
        "<": "_",
        ">": "_",
        "|": "_",
        "^": "_",
    }

    out = str(
        ric
    )

    for old, new in replacements.items():
        out = out.replace(
            old,
            new,
        )

    return out


def load_universe() -> pd.DataFrame:

    if not UNIVERSE_PATH.exists():
        raise FileNotFoundError(
            f"No se encuentra el universo:\n{UNIVERSE_PATH}"
        )

    df = pd.read_csv(
        UNIVERSE_PATH,
        low_memory=False,
    )

    ric_candidates = [
        "RIC",
        "Instrument",
    ]

    ric_col = next(
        (
            c
            for c in ric_candidates
            if c in df.columns
        ),
        None,
    )

    if ric_col is None:
        raise KeyError(
            "No encuentro columna RIC/Instrument en research_universe."
        )

    if "FirstEligibleDate" not in df.columns:
        raise KeyError(
            "No encuentro FirstEligibleDate en research_universe."
        )

    out = df[
        [
            ric_col,
            "FirstEligibleDate",
        ]
    ].copy()

    out.columns = [
        "RIC",
        "FirstEligibleDate",
    ]

    out["RIC"] = (
        out["RIC"]
        .astype(str)
        .str.strip()
    )

    out[
        "FirstEligibleDate"
    ] = pd.to_datetime(
        out["FirstEligibleDate"],
        errors="coerce",
    )

    if out[
        "FirstEligibleDate"
    ].isna().any():

        bad = out[
            out["FirstEligibleDate"].isna()
        ]

        raise ValueError(
            "Hay FirstEligibleDate inválidas:\n"
            + bad.to_string(
                index=False
            )
        )

    out = (
        out
        .drop_duplicates(
            subset=["RIC"]
        )
        .sort_values(
            [
                "FirstEligibleDate",
                "RIC",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    return out


def query_start_date(
    first_eligible_date: pd.Timestamp,
) -> pd.Timestamp:

    return (
        first_eligible_date
        - pd.DateOffset(
            months=PRE_ELIGIBILITY_MONTHS
        )
    )


def load_completed() -> set[str]:

    if not CHECKPOINT_PATH.exists():
        return set()

    try:
        cp = pd.read_csv(
            CHECKPOINT_PATH
        )

        if "RIC" not in cp.columns:
            return set()

        return set(
            cp["RIC"]
            .dropna()
            .astype(str)
        )

    except Exception:
        return set()


def save_completed(
    completed: set[str],
) -> None:

    pd.DataFrame(
        {
            "RIC": sorted(
                completed
            )
        }
    ).to_csv(
        CHECKPOINT_PATH,
        index=False,
    )


def raw_path_for_ric(
    ric: str,
) -> Path:

    return (
        RAW_DIR
        / (
            safe_ric_filename(
                ric
            )
            + ".csv"
        )
    )


def request_one_ric(
    ld,
    ric: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    rate_limit_tracker: dict,
) -> pd.DataFrame:
    """Descarga un RIC, con dos politicas de reintento separadas:

    - 429 / rate limit: backoff largo (RATE_LIMIT_BACKOFF_SCHEDULE),
      porque insistir rapido solo empeora el throttling. Si se agotan
      todos los intentos, se levanta RateLimitError explicitamente (NO
      un RuntimeError generico) para que quien llama pueda registrar el
      fallo como tecnico/transitorio y no como ausencia real de datos.
    - Cualquier otro error: se mantiene el comportamiento original
      (MAX_RETRIES intentos, backoff corto RETRY_SECONDS * intento).

    rate_limit_tracker es un dict mutable compartido entre llamadas
    ({'consecutive': int}) que el loop principal usa para decidir si
    aplicar un cooldown global tras varios 429 seguidos entre RICs
    distintos (no solo reintentos del mismo RIC).
    """

    parameters = dict(
        PARAMETERS_BASE
    )

    parameters[
        "SDate"
    ] = start_date.strftime(
        "%Y-%m-%d"
    )

    parameters[
        "EDate"
    ] = end_date.strftime(
        "%Y-%m-%d"
    )

    last_error = None
    rate_limit_attempt = 0

    total_attempts = MAX_RETRIES + len(RATE_LIMIT_BACKOFF_SCHEDULE)
    attempt = 0

    while attempt < total_attempts:
        attempt += 1

        try:
            df = ld.get_data(
                universe=[ric],
                fields=FIELDS,
                parameters=parameters,
                header_type=ld.HeaderType.NAME,
            )

            if df is None:
                raise RuntimeError(
                    "LSEG devolvió None."
                )

            # Exito: resetea el contador de 429 consecutivos entre RICs.
            rate_limit_tracker["consecutive"] = 0
            return df

        except Exception as exc:
            last_error = exc

            if is_rate_limit_error(exc):
                if rate_limit_attempt >= len(RATE_LIMIT_BACKOFF_SCHEDULE):
                    # Se agotó el schedule de rate limit. No se cuenta
                    # como NO_DATA: se levanta un tipo de error distinto.
                    rate_limit_tracker["consecutive"] += 1
                    raise RateLimitError(
                        f"429 persistente en {ric} tras "
                        f"{len(RATE_LIMIT_BACKOFF_SCHEDULE)} reintentos "
                        f"largos: {last_error!r}"
                    )

                wait = RATE_LIMIT_BACKOFF_SCHEDULE[rate_limit_attempt]
                rate_limit_attempt += 1

                logger.warning(
                    "%s | HTTP 429 (rate limit), intento %s/%s -> "
                    "esperando %ss antes de reintentar...",
                    ric,
                    rate_limit_attempt,
                    len(RATE_LIMIT_BACKOFF_SCHEDULE),
                    wait,
                )

                time.sleep(wait)
                # Este intento no consume el presupuesto de reintentos
                # "genericos": se resta 1 a attempt para no penalizar al
                # RIC por un problema de throttling, no de sus datos.
                attempt -= 1
                continue

            # Error generico (no rate limit): comportamiento original.
            logger.warning(
                "%s | intento %s/%s falló: %r",
                ric,
                attempt,
                MAX_RETRIES,
                exc,
            )

            if attempt < MAX_RETRIES:
                time.sleep(
                    RETRY_SECONDS
                    * attempt
                )
            elif attempt >= MAX_RETRIES:
                break

    raise RuntimeError(
        f"No se pudo descargar {ric}: {last_error!r}"
    )


# ============================================================================
# 4. PREFLIGHT
# ============================================================================

def preflight(
    ld,
    universe: pd.DataFrame,
) -> None:

    """
    Antes de lanzar 1,272 RICs, prueba los campos sobre tres securities.
    Si LSEG rechaza el set de fields, aborta.
    """

    sample = (
        universe[
            universe["RIC"].isin(
                [
                    "AAPL.OQ",
                    "MSFT.OQ",
                    "GE.N",
                ]
            )
        ]
        .head(3)
    )

    if sample.empty:
        sample = universe.head(
            3
        )

    logger.info(
        "----- PREFLIGHT FUNDAMENTALS -----"
    )

    preflight_tracker = {"consecutive": 0}

    for row in sample.itertuples(
        index=False
    ):

        start = max(
            query_start_date(
                row.FirstEligibleDate
            ),
            pd.Timestamp(
                "2018-01-01"
            ),
        )

        # Preflight corto
        end = min(
            END_DATE,
            start
            + pd.DateOffset(
                years=3
            ),
        )

        try:
            df = request_one_ric(
                ld,
                row.RIC,
                start,
                end,
                preflight_tracker,
            )
        except RateLimitError as exc:
            # El preflight es solo una validacion de que los fields son
            # aceptados por LSEG; NO es esencial para poder arrancar la
            # descarga real. Si justo ahora la cuenta esta rate-limited,
            # no tiene sentido tirar todo el script abajo por esto: se
            # avisa y se sigue directo al loop principal, que tiene su
            # propia maquinaria completa de reintentos/cooldown por RIC.
            logger.warning(
                "PREFLIGHT %s | rate limited persistente (%r). "
                "Se omite la validacion de preflight y se continua "
                "directo a la descarga principal (tiene su propio "
                "manejo de 429 RIC por RIC).",
                row.RIC,
                exc,
            )
            return

        logger.info(
            "PREFLIGHT %s | rows=%s | cols=%s",
            row.RIC,
            len(df),
            len(df.columns),
        )

        if df.empty:
            raise RuntimeError(
                f"Preflight vacío para {row.RIC}"
            )

    logger.info(
        "----- PREFLIGHT OK -----"
    )


# ============================================================================
# 5. MAIN DOWNLOAD
# ============================================================================

def main():

    import lseg.data as ld

    universe = load_universe()

    logger.info(
        "=== ETAPA 06 — VALUE FUNDAMENTALS ==="
    )

    logger.info(
        "RICs universo: %s",
        len(universe),
    )

    logger.info(
        "Buffer pre-elegibility: %s meses (~6 trimestres)",
        PRE_ELIGIBILITY_MONTHS,
    )

    logger.info(
        "End date: %s",
        END_DATE.date(),
    )

    completed = load_completed()

    failed_rows = []

    # Tracker compartido entre RICs distintos para detectar rachas de 429
    # (no solo reintentos dentro de un mismo RIC) y aplicar un cooldown
    # global cuando corresponda.
    rate_limit_tracker = {"consecutive": 0}

    ld.open_session()

    try:

        # ------------------------------------------------------------------
        # Preflight
        # ------------------------------------------------------------------

        preflight(
            ld,
            universe,
        )

        # ------------------------------------------------------------------
        # Download
        # ------------------------------------------------------------------

        total = len(
            universe
        )

        for i, row in enumerate(
            universe.itertuples(
                index=False
            ),
            start=1,
        ):

            ric = row.RIC

            if ric in completed:
                logger.info(
                    "[%s/%s] %s | checkpoint -> skip",
                    i,
                    total,
                    ric,
                )
                continue

            first_eligible = pd.Timestamp(
                row.FirstEligibleDate
            )

            start_date = query_start_date(
                first_eligible
            )

            logger.info(
                "[%s/%s] %s | Eligible=%s | QueryStart=%s",
                i,
                total,
                ric,
                first_eligible.date(),
                start_date.date(),
            )

            try:
                df = request_one_ric(
                    ld,
                    ric,
                    start_date,
                    END_DATE,
                    rate_limit_tracker,
                )

                df = df.copy()

                # Preserve our universe metadata.
                df[
                    "_UniverseRIC"
                ] = ric

                df[
                    "_FirstEligibleDate"
                ] = first_eligible.strftime(
                    "%Y-%m-%d"
                )

                df[
                    "_QueryStartDate"
                ] = start_date.strftime(
                    "%Y-%m-%d"
                )

                df[
                    "_QueryEndDate"
                ] = END_DATE.strftime(
                    "%Y-%m-%d"
                )

                df[
                    "_DownloadedAt"
                ] = datetime.now().isoformat()

                path = raw_path_for_ric(
                    ric
                )

                df.to_csv(
                    path,
                    index=False,
                )

                completed.add(
                    ric
                )

                save_completed(
                    completed
                )

                logger.info(
                    "%s | OK | rows=%s",
                    ric,
                    len(df),
                )

            except RateLimitError as exc:

                # NO se cuenta como NO_DATA: es un fallo tecnico/
                # transitorio. El RIC NO se agrega a `completed`, asi
                # que se reintenta automaticamente en la proxima corrida
                # (o mas adelante en esta misma corrida, si el cooldown
                # global resuelve el throttling).
                logger.error(
                    "%s | RATE_LIMITED | %r",
                    ric,
                    exc,
                )

                failed_rows.append(
                    {
                        "RIC": ric,
                        "FirstEligibleDate": (
                            first_eligible.strftime(
                                "%Y-%m-%d"
                            )
                        ),
                        "QueryStartDate": (
                            start_date.strftime(
                                "%Y-%m-%d"
                            )
                        ),
                        "ErrorType": "RATE_LIMITED",
                        "Error": repr(
                            exc
                        ),
                    }
                )

                if (
                    rate_limit_tracker["consecutive"]
                    >= CONSECUTIVE_RATE_LIMIT_THRESHOLD
                ):
                    logger.warning(
                        "%s RICs distintos seguidos terminaron en 429. "
                        "Aplicando cooldown global de %ss antes de "
                        "seguir, para no seguir golpeando la API a "
                        "nivel cuenta/sesion...",
                        rate_limit_tracker["consecutive"],
                        GLOBAL_COOLDOWN_SECONDS,
                    )
                    time.sleep(GLOBAL_COOLDOWN_SECONDS)
                    rate_limit_tracker["consecutive"] = 0

            except Exception as exc:

                logger.error(
                    "%s | FAILED | %r",
                    ric,
                    exc,
                )

                failed_rows.append(
                    {
                        "RIC": ric,
                        "FirstEligibleDate": (
                            first_eligible.strftime(
                                "%Y-%m-%d"
                            )
                        ),
                        "QueryStartDate": (
                            start_date.strftime(
                                "%Y-%m-%d"
                            )
                        ),
                        "ErrorType": "OTHER_ERROR",
                        "Error": repr(
                            exc
                        ),
                    }
                )

            time.sleep(
                PAUSE_BETWEEN_RICS
            )

    finally:
        try:
            ld.close_session()
        except Exception:
            pass


    # =========================================================================
    # 6. CONSOLIDATION
    # =========================================================================

    logger.info(
        "----- CONSOLIDANDO RAW -----"
    )

    frames = []

    missing_raw_rics = []

    for row in universe.itertuples(
        index=False
    ):

        path = raw_path_for_ric(
            row.RIC
        )

        if not path.exists():
            missing_raw_rics.append(
                row.RIC
            )
            continue

        try:
            df = pd.read_csv(
                path,
                low_memory=False,
            )

            frames.append(
                df
            )

        except Exception as exc:
            missing_raw_rics.append(
                row.RIC
            )

            failed_rows.append(
                {
                    "RIC": row.RIC,
                    "FirstEligibleDate": str(
                        row.FirstEligibleDate
                    ),
                    "QueryStartDate": None,
                    "ErrorType": "RAW_READ_ERROR",
                    "Error": (
                        "RAW_READ_ERROR: "
                        + repr(
                            exc
                        )
                    ),
                }
            )


    if frames:
        final = pd.concat(
            frames,
            ignore_index=True,
            sort=False,
        )
    else:
        final = pd.DataFrame()


    final.to_csv(
        FINAL_PATH,
        index=False,
    )


    # =========================================================================
    # 7. COVERAGE AUDIT
    # =========================================================================

    coverage_rows = []

    instrument_col = (
        "Instrument"
        if "Instrument" in final.columns
        else "_UniverseRIC"
    )

    date_candidates = [
        "TR.F.TOTREVENUE.DATE",
        "TR.F.PERIODENDDATE",
        "TR.F.TOTREVENUE.date",
        "TR.F.PeriodEndDate",
    ]

    period_date_col = next(
        (
            c
            for c in date_candidates
            if c in final.columns
        ),
        None,
    )

    for row in universe.itertuples(
        index=False
    ):

        if final.empty:
            g = pd.DataFrame()
        else:
            g = final[
                final[
                    "_UniverseRIC"
                ].astype(str)
                == str(
                    row.RIC
                )
            ]

        if (
            not g.empty
            and period_date_col is not None
        ):

            d = pd.to_datetime(
                g[
                    period_date_col
                ],
                errors="coerce",
            )

            first_period = (
                d.min()
                if d.notna().any()
                else pd.NaT
            )

            last_period = (
                d.max()
                if d.notna().any()
                else pd.NaT
            )

        else:
            first_period = pd.NaT
            last_period = pd.NaT

        coverage_rows.append(
            {
                "RIC": row.RIC,
                "FirstEligibleDate": (
                    pd.Timestamp(
                        row.FirstEligibleDate
                    ).strftime(
                        "%Y-%m-%d"
                    )
                ),
                "ExpectedQueryStart": (
                    query_start_date(
                        pd.Timestamp(
                            row.FirstEligibleDate
                        )
                    ).strftime(
                        "%Y-%m-%d"
                    )
                ),
                "Rows": int(
                    len(g)
                ),
                "FirstObservedFundamentalDate": (
                    None
                    if pd.isna(
                        first_period
                    )
                    else first_period.strftime(
                        "%Y-%m-%d"
                    )
                ),
                "LastObservedFundamentalDate": (
                    None
                    if pd.isna(
                        last_period
                    )
                    else last_period.strftime(
                        "%Y-%m-%d"
                    )
                ),
            }
        )

    coverage = pd.DataFrame(
        coverage_rows
    )

    coverage.to_csv(
        COVERAGE_PATH,
        index=False,
    )


    # =========================================================================
    # 8. FAILURES
    # =========================================================================

    failed = pd.DataFrame(
        failed_rows
    )

    if failed.empty:
        failed = pd.DataFrame(
            columns=[
                "RIC",
                "FirstEligibleDate",
                "QueryStartDate",
                "ErrorType",
                "Error",
            ]
        )

    failed.to_csv(
        FAILED_PATH,
        index=False,
    )


    # =========================================================================
    # 9. AUDIT JSON
    # =========================================================================

    n_rics_with_rows = int(
        (
            coverage["Rows"]
            > 0
        ).sum()
    )

    report = {
        "generated_at": (
            datetime.now().isoformat()
        ),

        "methodology": {
            "frequency": "FQ",
            "reporting_state": "Orig",
            "currency": "USD",
            "scale": 0,
            "pre_eligibility_months": (
                PRE_ELIGIBILITY_MONTHS
            ),
            "research_end": (
                END_DATE.strftime(
                    "%Y-%m-%d"
                )
            ),
            "lag_applied": False,
            "ratios_calculated": False,
            "ttm_calculated": False,
            "forward_fill_applied": False,
        },

        "universe": {
            "n_rics": int(
                len(universe)
            ),
            "n_rics_with_raw_file": int(
                len(universe)
                - len(
                    missing_raw_rics
                )
            ),
            "n_rics_with_rows": (
                n_rics_with_rows
            ),
            "n_missing_raw_rics": int(
                len(
                    missing_raw_rics
                )
            ),
        },

        "data": {
            "n_rows_consolidated": int(
                len(final)
            ),
            "n_columns": int(
                len(final.columns)
            ),
        },

        "failures": {
            "n_failed_records": int(
                len(failed)
            ),
            "failed_rics": (
                sorted(
                    failed[
                        "RIC"
                    ]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
                if not failed.empty
                else []
            ),
            "by_error_type": (
                failed["ErrorType"]
                .fillna("UNKNOWN")
                .value_counts()
                .to_dict()
                if not failed.empty
                else {}
            ),
            "rate_limited_rics": (
                sorted(
                    failed.loc[
                        failed["ErrorType"] == "RATE_LIMITED",
                        "RIC",
                    ]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
                if not failed.empty
                else []
            ),
            "note": (
                "RICs con ErrorType=RATE_LIMITED son fallos tecnicos "
                "(HTTP 429), NO evidencia de ausencia de fundamentals. "
                "No estan en el checkpoint de completados y se "
                "reintentan automaticamente en la proxima corrida del "
                "script."
            ),
        },

        "value_metrics_planned": [
            "P/B",
            "P/E",
            "TEV/EBITDA",
            "P/FCF",
            "EV/Sales",
        ],

        "notes": [
            (
                "Six pre-eligibility quarters are downloaded only as "
                "historical inputs for TTM construction; they do not change "
                "FirstEligibleDate."
            ),
            (
                "ReportingState=Orig is used to preserve originally reported "
                "fundamentals for later point-in-time usability analysis."
            ),
            (
                "OriginalAnnouncementDate and StatementDate are preserved "
                "separately for INC, BAL and CAS."
            ),
            (
                "No availability lag is imposed at download stage."
            ),
            (
                "Serur-style FCF is intended to be CFO minus CAPEX. "
                "NetCashFlowOp is downloaded. LeveredFOCF is preserved only "
                "as an auxiliary/control field until the exact CAPEX item is "
                "validated."
            ),
        ],
    }

    AUDIT_JSON_PATH.write_text(
        json.dumps(
            report,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


    # =========================================================================
    # 10. FINAL SUMMARY
    # =========================================================================

    logger.info(
        "===== RESUMEN FUNDAMENTALS ====="
    )

    logger.info(
        "Universe RICs: %s",
        len(universe),
    )

    logger.info(
        "RICs with rows: %s",
        n_rics_with_rows,
    )

    logger.info(
        "Consolidated rows: %s",
        len(final),
    )

    logger.info(
        "Failed records: %s",
        len(failed),
    )

    if not failed.empty:
        for error_type, count in (
            failed["ErrorType"].fillna("UNKNOWN").value_counts().items()
        ):
            logger.info(
                "  - %s: %s",
                error_type,
                count,
            )

    logger.info(
        "Processed: %s",
        FINAL_PATH,
    )

    logger.info(
        "Audit: %s",
        AUDIT_JSON_PATH,
    )

    logger.info(
        "=== Etapa 06 descarga completa. "
        "NO calcular ratios ni aplicar lag todavia. ==="
    )


if __name__ == "__main__":
    main()