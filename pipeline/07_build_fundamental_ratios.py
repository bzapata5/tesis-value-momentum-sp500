"""
07_build_fundamental_ratios.py

Etapa 7 del pipeline: construye, para cada RIC x RebalanceDate, los
ratios de Value (BE/ME y EV/EBITDA) a partir de:

    - fundamental_availability_by_rebalance_FINAL.csv  (QUE periodo usar,
      ya resuelto point-in-time por RIC/StatementType/RebalanceDate)
    - value_fundamentals_quarterly_raw.csv              (los VALORES
      contables de cada trimestre)
    - daily_prices_observed.csv                         (precio para
      Market Cap)

Este script NO vuelve a decidir disponibilidad point-in-time (eso ya
esta cerrado en la Etapa 6k). Solo toma la decision YA hecha
(SelectedFiscalPeriod por statement type) y la traduce en TTM, stocks,
Market Cap, EV y ratios.

Decisiones metodologicas (confirmadas en conversacion previa):

    1. EV = MarketCap + DebtTot - CashSTInvstTot + MinIntr
       (componentes desagregados, no el campo combinado
       DebtInclPrefEqMinIntrTot, por transparencia/auditabilidad).

    2. TTM todo-o-nada: si de los 4 trimestres necesarios para el TTM de
       una variable de flujo (Revenue, EBITDA, Net Income, CFO) falta
       CUALQUIERA en el raw, el TTM completo de esa variable para ese
       RIC/rebalanceo queda en NaN y se marca con un flag. No se
       imputa ni se anualiza con menos de 4 trimestres.

    3. Denominador negativo/no usable (Book Equity <= 0, o TTM EBITDA
       <= 0): el ratio correspondiente queda en NaN y la security se
       EXCLUYE del ranking de ese factor en ese rebalanceo (no se le
       asigna un percentil artificial). No se elimina del universo ni
       de otros factores (ej. puede seguir siendo valida para Momentum).

    4. Shares outstanding: se usa el ComShrOutsTot DEL MISMO balance de
       donde sale el Book Equity (mismo SelectedFiscalPeriod del
       statement BAL), no una fuente de shares mas actualizada. Esto
       es consistente con el principio point-in-time ya aplicado en
       todo el resto del pipeline.

    5. TTM de variables de flujo: se identifica el trimestre ancla via
       SelectedFiscalPeriod (statement INC para Revenue/EBITDA/Net
       Income, statement CAS para CFO) y se retrocede 3 trimestres
       fiscales adicionales (parseando el label "FY####Q#"). Los 4
       valores trimestrales se suman. El statement BAL (variables de
       stock: ComEqTot, DebtTot, CashSTInvstTot, MinIntr,
       ComShrOutsTot) NO se suma: se usa directo el valor del
       trimestre seleccionado.

Nada se corrige/imputa en silencio: cada exclusion queda flageada en el
output y contada en el audit report.

Uso:
    python 07_build_fundamental_ratios.py
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime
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

AVAILABILITY_PATH = DATA_ROOT / "Processed" / "Fundamentals" / "fundamental_availability_by_rebalance_FINAL.csv"
RAW_FUNDAMENTALS_PATH = DATA_ROOT / "Processed" / "Fundamentals" / "value_fundamentals_quarterly_raw.csv"
PRICES_PATH = DATA_ROOT / "Processed" / "MarketData" / "daily_prices_observed.csv"

PROCESSED_DIR = DATA_ROOT / "Processed" / "Fundamentals"
AUDIT_DIR = DATA_ROOT / "Audit" / "Fundamentals"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = PROCESSED_DIR / "fundamental_ratios_by_rebalance.csv"
AUDIT_PATH = AUDIT_DIR / "07_fundamental_ratios_audit.json"
LOG_PATH = AUDIT_DIR / f"07_build_fundamental_ratios_{datetime.now():%Y%m%d_%H%M%S}.log"


# ---------------------------------------------------------------------------
# 1. LOGGING
# ---------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    logger = logging.getLogger("fundamental_ratios")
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
# 2. HELPERS: fiscal period parsing
# ---------------------------------------------------------------------------

FPERIOD_RE = re.compile(r"^FY(\d{4})Q([1-4])$")


def parse_fperiod(fperiod: str) -> Optional[tuple[int, int]]:
    if not isinstance(fperiod, str):
        return None
    m = FPERIOD_RE.match(fperiod.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def format_fperiod(year: int, quarter: int) -> str:
    return f"FY{year}Q{quarter}"


def previous_fperiod(fperiod: str) -> Optional[str]:
    """Retrocede UN trimestre fiscal. FY2000Q1 -> FY1999Q4, etc."""
    parsed = parse_fperiod(fperiod)
    if parsed is None:
        return None
    year, quarter = parsed
    if quarter == 1:
        return format_fperiod(year - 1, 4)
    return format_fperiod(year, quarter - 1)


def last_n_fperiods(fperiod: str, n: int = 4) -> Optional[list]:
    """Devuelve [fperiod, fperiod-1, fperiod-2, ..., fperiod-(n-1)].
    None si el fperiod ancla no se pudo parsear."""
    if parse_fperiod(fperiod) is None:
        return None
    periods = [fperiod]
    current = fperiod
    for _ in range(n - 1):
        current = previous_fperiod(current)
        if current is None:
            return None
        periods.append(current)
    return periods


# ---------------------------------------------------------------------------
# 3. CARGA Y PREPARACION DE INSUMOS
# ---------------------------------------------------------------------------

RAW_COLUMNS_MAP = {
    "Instrument": "RIC",
    "TR.F.PERIODENDDATE.FPERIOD": "FPeriod",
    "TR.F.TOTREVENUE": "Revenue",
    "TR.F.EBITDA": "EBITDA",
    "TR.F.INCBEFDISCOPSEXORDITEMS": "NetIncome",
    "TR.F.COMEQTOT": "ComEqTot",
    "TR.F.DEBTTOT": "DebtTot",
    "TR.F.CASHSTINVSTTOT": "CashSTInvstTot",
    "TR.F.MININTR": "MinIntr",
    "TR.F.NETCASHFLOWOP": "CFO",
    "TR.F.COMSHROUTSTOT": "SharesOut",
}


def load_raw_fundamentals() -> pd.DataFrame:
    log.info("Cargando fundamentals raw: %s", RAW_FUNDAMENTALS_PATH)
    df = pd.read_csv(RAW_FUNDAMENTALS_PATH)

    missing_cols = [c for c in RAW_COLUMNS_MAP if c not in df.columns]
    if missing_cols:
        raise KeyError(f"Faltan columnas esperadas en el raw: {missing_cols}")

    df = df[list(RAW_COLUMNS_MAP.keys())].rename(columns=RAW_COLUMNS_MAP)

    # Sanity: (RIC, FPeriod) deberia ser unico. Si no lo es, NO se
    # descarta nada automaticamente: se loguea y se usa la primera
    # ocurrencia (comportamiento de drop_duplicates keep='first'),
    # documentado para revision.
    dup_mask = df.duplicated(subset=["RIC", "FPeriod"], keep=False)
    n_dupes = int(dup_mask.sum())
    if n_dupes:
        log.warning(
            "%d filas con (RIC, FPeriod) duplicado en el raw. Se usa la "
            "primera ocurrencia de cada combinacion; ver "
            "duplicated_raw_fundamentals.csv en el audit.",
            n_dupes,
        )
        df[dup_mask].to_csv(AUDIT_DIR / "duplicated_raw_fundamentals.csv", index=False)

    df = df.drop_duplicates(subset=["RIC", "FPeriod"], keep="first")
    df = df.set_index(["RIC", "FPeriod"])
    return df


def load_availability() -> pd.DataFrame:
    log.info("Cargando mapa de disponibilidad point-in-time: %s", AVAILABILITY_PATH)
    df = pd.read_csv(AVAILABILITY_PATH)
    expected = {"RIC", "StatementType", "RebalanceDate", "SelectedFiscalPeriod", "SelectionStatus"}
    missing = expected - set(df.columns)
    if missing:
        raise KeyError(f"Faltan columnas esperadas en availability: {missing}")
    return df


def load_prices() -> pd.DataFrame:
    log.info("Cargando precios: %s", PRICES_PATH)
    df = pd.read_csv(PRICES_PATH, usecols=["Date", "RIC", "Close"])
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# ---------------------------------------------------------------------------
# 4. TTM Y STOCKS POR (RIC, REBALANCEDATE)
# ---------------------------------------------------------------------------

STOCK_FIELDS_BAL = ["ComEqTot", "DebtTot", "CashSTInvstTot", "MinIntr", "SharesOut"]


def compute_ttm(raw_lookup: pd.DataFrame, ric: str, anchor_fperiod: str, field: str,
                 audit_flags: list) -> Optional[float]:
    periods = last_n_fperiods(anchor_fperiod, 4)
    if periods is None:
        audit_flags.append(f"UNPARSEABLE_FPERIOD:{field}:{anchor_fperiod}")
        return None

    values = []
    for p in periods:
        try:
            v = raw_lookup.loc[(ric, p), field]
        except KeyError:
            audit_flags.append(f"TTM_INCOMPLETE:{field}:missing:{p}")
            return None
        if pd.isna(v):
            audit_flags.append(f"TTM_INCOMPLETE:{field}:nan:{p}")
            return None
        values.append(v)

    return float(sum(values))


def build_ratios(availability: pd.DataFrame, raw_lookup: pd.DataFrame, prices: pd.DataFrame):
    audit_counts = {
        "n_ric_rebalance_pairs": 0,
        "n_missing_inc_selection": 0,
        "n_missing_cas_selection": 0,
        "n_missing_bal_selection": 0,
        "n_ttm_incomplete_revenue": 0,
        "n_ttm_incomplete_ebitda": 0,
        "n_ttm_incomplete_netincome": 0,
        "n_ttm_incomplete_cfo": 0,
        "n_excluded_negative_be": 0,
        "n_excluded_negative_ebitda": 0,
        "n_missing_price": 0,
        "n_unparseable_fperiod": 0,
    }

    # Pivotear availability: una fila por (RIC, RebalanceDate), con
    # columnas separadas por StatementType.
    pivot = availability.pivot_table(
        index=["RIC", "RebalanceDate"],
        columns="StatementType",
        values=["SelectedFiscalPeriod", "SelectionStatus"],
        aggfunc="first",
    )
    pivot.columns = [f"{stmt}_{col}" for col, stmt in pivot.columns]
    pivot = pivot.reset_index()

    prices_idx = prices.set_index(["RIC", "Date"])["Close"]

    rows = []
    for row in pivot.itertuples(index=False):
        audit_counts["n_ric_rebalance_pairs"] += 1
        ric = row.RIC
        rebal_date = row.RebalanceDate
        flags = []

        out = {"RIC": ric, "RebalanceDate": rebal_date}

        # --- INC: Revenue, EBITDA, NetIncome (TTM) ---
        inc_status = getattr(row, "INC_SelectionStatus", None)
        inc_fperiod = getattr(row, "INC_SelectedFiscalPeriod", None)
        if inc_status == "NO_AVAILABLE" or pd.isna(inc_fperiod):
            audit_counts["n_missing_inc_selection"] += 1
            flags.append("MISSING_INC_SELECTION")
            out["TTM_Revenue"] = None
            out["TTM_EBITDA"] = None
            out["TTM_NetIncome"] = None
        else:
            out["TTM_Revenue"] = compute_ttm(raw_lookup, ric, inc_fperiod, "Revenue", flags)
            out["TTM_EBITDA"] = compute_ttm(raw_lookup, ric, inc_fperiod, "EBITDA", flags)
            out["TTM_NetIncome"] = compute_ttm(raw_lookup, ric, inc_fperiod, "NetIncome", flags)
            if out["TTM_Revenue"] is None:
                audit_counts["n_ttm_incomplete_revenue"] += 1
            if out["TTM_EBITDA"] is None:
                audit_counts["n_ttm_incomplete_ebitda"] += 1
            if out["TTM_NetIncome"] is None:
                audit_counts["n_ttm_incomplete_netincome"] += 1

        # --- CAS: CFO (TTM) ---
        cas_status = getattr(row, "CAS_SelectionStatus", None)
        cas_fperiod = getattr(row, "CAS_SelectedFiscalPeriod", None)
        if cas_status == "NO_AVAILABLE" or pd.isna(cas_fperiod):
            audit_counts["n_missing_cas_selection"] += 1
            flags.append("MISSING_CAS_SELECTION")
            out["TTM_CFO"] = None
        else:
            out["TTM_CFO"] = compute_ttm(raw_lookup, ric, cas_fperiod, "CFO", flags)
            if out["TTM_CFO"] is None:
                audit_counts["n_ttm_incomplete_cfo"] += 1

        # --- BAL: stocks contables (sin TTM, valor directo) ---
        bal_status = getattr(row, "BAL_SelectionStatus", None)
        bal_fperiod = getattr(row, "BAL_SelectedFiscalPeriod", None)
        if bal_status == "NO_AVAILABLE" or pd.isna(bal_fperiod):
            audit_counts["n_missing_bal_selection"] += 1
            flags.append("MISSING_BAL_SELECTION")
            for f in STOCK_FIELDS_BAL:
                out[f] = None
        else:
            try:
                bal_row = raw_lookup.loc[(ric, bal_fperiod)]
                for f in STOCK_FIELDS_BAL:
                    val = bal_row[f]
                    out[f] = None if pd.isna(val) else float(val)
            except KeyError:
                flags.append(f"BAL_FPERIOD_NOT_IN_RAW:{bal_fperiod}")
                for f in STOCK_FIELDS_BAL:
                    out[f] = None

        # --- Precio y Market Cap ---
        try:
            price = prices_idx.loc[(ric, pd.Timestamp(rebal_date))]
            if isinstance(price, pd.Series):
                price = price.iloc[0]
        except KeyError:
            price = None
            audit_counts["n_missing_price"] += 1
            flags.append("MISSING_PRICE_AT_REBALANCE")

        out["Price"] = price
        shares = out.get("SharesOut")
        out["MarketCap"] = (price * shares) if (price is not None and shares is not None) else None

        # --- EV (componentes desagregados) ---
        # MinIntr vacio se trata como 0 (no como dato faltante): en el
        # raw esta vacio en ~63% de las filas, lo cual es inconsistente
        # con "dato faltante al azar" y consistente con la convencion
        # contable habitual de LSEG de dejar el campo en blanco cuando
        # la empresa no tiene interes minoritario, en vez de reportar
        # un 0 explicito. DebtTot y CashSTInvstTot NO se asumen en 0 si
        # faltan (vacios en solo 5% y 2.2% de las filas respectivamente,
        # mucho mas consistente con dato genuinamente faltante que con
        # "no aplica" - una empresa casi nunca tiene caja cero real).
        min_intr = out.get("MinIntr")
        min_intr_for_ev = 0.0 if min_intr is None else min_intr

        if out["MarketCap"] is not None and out.get("DebtTot") is not None and \
           out.get("CashSTInvstTot") is not None:
            out["EV"] = out["MarketCap"] + out["DebtTot"] - out["CashSTInvstTot"] + min_intr_for_ev
        else:
            out["EV"] = None

        # --- Ratios ---
        be = out.get("ComEqTot")
        if out["MarketCap"] and be is not None:
            if be <= 0:
                audit_counts["n_excluded_negative_be"] += 1
                flags.append("EXCLUDED_NEGATIVE_BE")
                out["BE_ME"] = None
            else:
                out["BE_ME"] = be / out["MarketCap"]
        else:
            out["BE_ME"] = None

        ebitda = out.get("TTM_EBITDA")
        if out["EV"] and ebitda is not None:
            if ebitda <= 0:
                audit_counts["n_excluded_negative_ebitda"] += 1
                flags.append("EXCLUDED_NEGATIVE_EBITDA")
                out["EV_EBITDA"] = None
                out["EBITDA_EV"] = None
            else:
                out["EV_EBITDA"] = out["EV"] / ebitda
                out["EBITDA_EV"] = ebitda / out["EV"]
        else:
            out["EV_EBITDA"] = None
            out["EBITDA_EV"] = None

        out["Flags"] = ";".join(flags) if flags else ""
        rows.append(out)

    result = pd.DataFrame(rows)
    unparseable = sum(1 for r in rows if "UNPARSEABLE" in r.get("Flags", ""))
    audit_counts["n_unparseable_fperiod"] = unparseable

    return result, audit_counts


# ---------------------------------------------------------------------------
# 5. MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    log.info("=== Etapa 7: Fundamental Ratios (BE/ME, EV/EBITDA) por rebalanceo ===")

    raw_lookup = load_raw_fundamentals()
    availability = load_availability()
    prices = load_prices()

    log.info("Construyendo TTM, stocks, Market Cap, EV y ratios...")
    result, audit_counts = build_ratios(availability, raw_lookup, prices)

    result.to_csv(OUTPUT_PATH, index=False)
    log.info("Guardado %s (%d filas).", OUTPUT_PATH, len(result))

    audit_report = {
        "generated_at": datetime.now().isoformat(),
        "methodology": {
            "ev_formula": "MarketCap + DebtTot - CashSTInvstTot + MinIntr",
            "ttm_rule": "todo-o-nada: 4/4 trimestres requeridos, sin imputacion",
            "negative_denominator_rule": "excluido del ranking (NaN), no eliminado del universo",
            "shares_outstanding_source": "mismo balance BAL de donde sale ComEqTot",
        },
        "counts": audit_counts,
    }
    AUDIT_PATH.write_text(json.dumps(audit_report, indent=2, default=str), encoding="utf-8")
    log.info("Audit report en %s", AUDIT_PATH)

    log.info("----- RESUMEN -----")
    for k, v in audit_counts.items():
        log.info("%s: %s", k, v)

    n_be_me_valid = result["BE_ME"].notna().sum()
    n_ev_ebitda_valid = result["EV_EBITDA"].notna().sum()
    log.info("BE_ME valido: %d / %d filas", n_be_me_valid, len(result))
    log.info("EV_EBITDA valido: %d / %d filas", n_ev_ebitda_valid, len(result))

    log.info("=== Etapa 7 completa. Revisar el audit antes de avanzar al Script 2 (Momentum). ===")


if __name__ == "__main__":
    main()
