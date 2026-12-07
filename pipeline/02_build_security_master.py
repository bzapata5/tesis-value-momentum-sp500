"""
02_build_security_master.py

Etapa 2 del pipeline (ver README seccion 44).

Objetivo
--------
Para cada uno de los RICs del universo de investigacion (output de la
Etapa 1, research_universe_1995_2025.csv), consultar metadata descriptiva
en LSEG y dejar un Security Master auditado:

    - RIC, Nombre, ISIN, CUSIP, Ticker, PermID de organizacion,
      Primary RIC, Instrument Type, Exchange, pais de HQ;
    - deteccion de RICs no resueltos (sin metadata devuelta);
    - deteccion de ISIN / PermID / Primary RIC duplicados entre distintos
      RICs (posible continuidad historica entre security lines);
    - NADA de esto se fusiona automaticamente. Este script reporta, no
      decide. La decision de que identificador sera el "SecurityID"
      estable de largo plazo queda pendiente (README seccion 21).

Este script NO descarga precios (README seccion 44, explicito).

Reglas metodologicas respetadas (ver README seccion 40 y 42):
    - No se fusionan RICs automaticamente por nombre parecido (regla 11).
    - No se modifican archivos Raw una vez escritos (regla 14).
    - Nada se corrige/descarta en silencio: todo caso ambiguo queda en el
      audit report (regla 13).
    - Descarga resumible por checkpoint, igual que en la Etapa 1, porque
      la cuenta de LSEG es compartida por la universidad y puede
      desconectarse.

Uso:
    python 02_build_security_master.py

Requiere: LSEG Workspace abierto, sesion valida, y que ya exista
    Data/SP500/Processed/Membership/research_universe_1995_2025.csv
(output de 01_build_sp500_membership_history.py + su reconciliacion).
"""

from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# 0. CONFIGURACION
# ---------------------------------------------------------------------------

# Ajustar si este script no vive en Tesis/Scripts/SP500/
PROJECT_ROOT = Path(__file__).resolve().parents[1]   # carpeta del repositorio

import sys  # noqa: E402
sys.path.append(str(PROJECT_ROOT))
from config import DATA_ROOT  # noqa: E402  ruta de datos centralizada (ver config.py)
INPUT_PATH = DATA_ROOT / "Processed" / "Membership" / "research_universe_1995_2025.csv"

RAW_DIR = DATA_ROOT / "Raw" / "SecurityMaster"
PROCESSED_DIR = DATA_ROOT / "Processed" / "SecurityMaster"
AUDIT_DIR = DATA_ROOT / "Audit" / "SecurityMaster"

for d in (RAW_DIR, PROCESSED_DIR, AUDIT_DIR):
    d.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = RAW_DIR / "_checkpoint.json"
LOG_PATH = AUDIT_DIR / f"02_build_security_master_{datetime.now():%Y%m%d_%H%M%S}.log"

# Tamanio de batch para las consultas a LSEG. Un valor conservador para no
# forzar timeouts en una cuenta compartida con muchos usuarios simultaneos.
BATCH_SIZE = 100

MAX_RETRIES = 5
RETRY_BACKOFF_SECONDS = 15

# --- Campos CORE: confirmados en documentacion oficial / cookbook de LSEG.
CORE_FIELDS = [
    "TR.CommonName",
    "TR.ISIN",
    "TR.CUSIP",
    "TR.TickerSymbol",
    "TR.OrganizationID",     # -> columna "Organization PermID"
    "TR.PrimaryRICCode",
    "TR.InstrumentType",
    "TR.ExchangeName",
    "TR.HeadquartersCountry",
]

# --- Campos EXTENDIDOS: utiles pero no verificados con certeza en la
# documentacion disponible al momento de escribir este script (moneda de
# cotizacion, SEDOL). Se piden en una llamada SEPARADA y con manejo de
# error propio: si fallan, no tiran abajo la descarga de los campos core,
# y el problema queda documentado en el audit en vez de hacer fallar todo
# el script por un campo secundario.
EXTENDED_FIELDS = [
    "TR.TradeCurrencyCode",
    "TR.SEDOL",
]


# ---------------------------------------------------------------------------
# 1. LOGGING
# ---------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    logger = logging.getLogger("sp500_security_master")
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
    completed_core_batches: list[int] = field(default_factory=list)
    completed_extended_batches: list[int] = field(default_factory=list)
    extended_fields_available: Optional[bool] = None  # None = aun no se sabe

    @classmethod
    def load(cls) -> "Checkpoint":
        if CHECKPOINT_PATH.exists():
            data = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
            known = {"completed_core_batches", "completed_extended_batches",
                     "extended_fields_available"}
            data = {k: v for k, v in data.items() if k in known}
            return cls(**data)
        return cls()

    def save(self) -> None:
        CHECKPOINT_PATH.write_text(
            json.dumps(self.__dict__, indent=2), encoding="utf-8"
        )


# ---------------------------------------------------------------------------
# 3. SESION LSEG
# ---------------------------------------------------------------------------

def open_lseg_session():
    import lseg.data as ld  # import local: falla rapido y claro si no esta instalada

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
# 4. INPUT
# ---------------------------------------------------------------------------

def load_research_universe() -> pd.DataFrame:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"No se encuentra {INPUT_PATH}. Este script requiere el output "
            f"de la Etapa 1 (research_universe_1995_2025.csv) ya generado "
            f"y reconciliado."
        )
    df = pd.read_csv(INPUT_PATH)
    if "RIC" not in df.columns:
        raise KeyError(
            f"research_universe_1995_2025.csv no tiene columna 'RIC'. "
            f"Columnas encontradas: {list(df.columns)}"
        )
    rics = df["RIC"].dropna().unique().tolist()
    log.info("Universo de investigacion cargado: %d RICs unicos.", len(rics))
    return df, rics


def make_batches(rics: list[str], batch_size: int) -> list[list[str]]:
    return [rics[i:i + batch_size] for i in range(0, len(rics), batch_size)]


# ---------------------------------------------------------------------------
# 5. DESCARGA CRUDA
# ---------------------------------------------------------------------------

def fetch_batch(ld, rics: list[str], fields: list[str]) -> pd.DataFrame:
    return ld.get_data(rics, fields)


def run_downloads(rics: list[str]) -> bool:
    """Descarga (o reanuda) la metadata cruda en batches.

    Devuelve True si los campos extendidos estan disponibles, False si no.
    """
    ckpt = Checkpoint.load()
    ld = with_retries(open_lseg_session, description="apertura de sesion LSEG")

    batches = make_batches(rics, BATCH_SIZE)
    log.info("Universo dividido en %d batches de hasta %d RICs.", len(batches), BATCH_SIZE)

    # --- campos core ------------------------------------------------------
    for i, batch in enumerate(batches):
        if i in ckpt.completed_core_batches:
            log.info("Batch core %d/%d ya descargado, se omite.", i + 1, len(batches))
            continue

        log.info("Descargando metadata CORE, batch %d/%d (%d RICs)...", i + 1, len(batches), len(batch))
        df_batch = with_retries(
            fetch_batch, ld, batch, CORE_FIELDS,
            description=f"security master core batch {i}",
        )
        df_batch.to_csv(RAW_DIR / f"core_batch_{i:03d}.csv", index=False)
        ckpt.completed_core_batches.append(i)
        ckpt.save()
        log.info("Batch core %d guardado (%d filas).", i, len(df_batch))
        time.sleep(1)

    # --- campos extendidos (best-effort) -----------------------------------
    if ckpt.extended_fields_available is False:
        log.warning(
            "Los campos extendidos (%s) fallaron en una corrida anterior y "
            "se marcaron como no disponibles. Se omite el intento; "
            "revisar manualmente si se quiere reintentar (borrar ese flag "
            "del checkpoint).",
            EXTENDED_FIELDS,
        )
    else:
        try:
            for i, batch in enumerate(batches):
                if i in ckpt.completed_extended_batches:
                    log.info("Batch extendido %d/%d ya descargado, se omite.", i + 1, len(batches))
                    continue

                log.info("Descargando metadata EXTENDIDA, batch %d/%d...", i + 1, len(batches))
                df_batch = with_retries(
                    fetch_batch, ld, batch, EXTENDED_FIELDS,
                    description=f"security master extended batch {i}",
                )
                df_batch.to_csv(RAW_DIR / f"extended_batch_{i:03d}.csv", index=False)
                ckpt.completed_extended_batches.append(i)
                ckpt.extended_fields_available = True
                ckpt.save()
                log.info("Batch extendido %d guardado (%d filas).", i, len(df_batch))
                time.sleep(1)
        except Exception as exc:
            log.warning(
                "Los campos extendidos (%s) no se pudieron descargar "
                "(%s). Esto NO detiene el pipeline: el Security Master se "
                "arma igual solo con los campos core, y se documenta en "
                "el audit report que faltan campos extendidos por "
                "verificar en una version futura del script.",
                EXTENDED_FIELDS, exc,
            )
            ckpt.extended_fields_available = False
            ckpt.save()

    log.info("Descarga cruda de Security Master completa.")
    return bool(ckpt.extended_fields_available)


# ---------------------------------------------------------------------------
# 6. CONSTRUCCION DEL SECURITY MASTER PROCESADO
# ---------------------------------------------------------------------------

def load_raw_core() -> pd.DataFrame:
    files = sorted(RAW_DIR.glob("core_batch_*.csv"))
    if not files:
        raise FileNotFoundError(f"No hay batches core en {RAW_DIR}. Correr run_downloads() primero.")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def load_raw_extended() -> Optional[pd.DataFrame]:
    files = sorted(RAW_DIR.glob("extended_batch_*.csv"))
    if not files:
        return None
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def build_security_master(universe_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    audit: dict = {"issues": []}

    core = load_raw_core()

    # Nombres "amigables" que devuelve get_data para cada TR field. Se
    # resuelven de forma flexible (no se asume un unico nombre posible) y
    # se deja constancia de que columnas se usaron, igual que en la
    # Etapa 1.
    def find_col(df: pd.DataFrame, candidates: list[str], required: bool = True) -> Optional[str]:
        for c in candidates:
            if c in df.columns:
                return c
        if required:
            raise KeyError(f"No se encontro ninguna columna de {candidates} en {list(df.columns)}")
        return None

    col_ric = find_col(core, ["Instrument", "RIC"])
    col_name = find_col(core, ["Company Common Name", "Name"], required=False)
    col_isin = find_col(core, ["ISIN"], required=False)
    col_cusip = find_col(core, ["CUSIP"], required=False)
    col_ticker = find_col(core, ["Ticker Symbol", "TickerSymbol", "Ticker"], required=False)
    col_permid = find_col(core, ["Organization PermID", "OrganizationID"], required=False)
    col_primary_ric = find_col(core, ["Primary RIC Code", "Primary RIC", "PrimaryRICCode"], required=False)
    col_instr_type = find_col(core, ["Instrument Type", "InstrumentType"], required=False)
    col_exchange = find_col(core, ["Exchange Name", "ExchangeName"], required=False)
    col_country = find_col(core, ["Headquarters Country", "HeadquartersCountry", "Country of Headquarters"], required=False)

    log.info(
        "Columnas resueltas en core -> RIC:'%s' Name:'%s' ISIN:'%s' CUSIP:'%s' "
        "Ticker:'%s' PermID:'%s' PrimaryRIC:'%s' InstrType:'%s' Exchange:'%s' Country:'%s'",
        col_ric, col_name, col_isin, col_cusip, col_ticker, col_permid,
        col_primary_ric, col_instr_type, col_exchange, col_country,
    )

    master = pd.DataFrame({"RIC": core[col_ric]})
    master["Name"] = core[col_name] if col_name else None
    master["ISIN"] = core[col_isin] if col_isin else None
    master["CUSIP"] = core[col_cusip] if col_cusip else None
    master["TickerSymbol"] = core[col_ticker] if col_ticker else None
    master["OrganizationPermID"] = core[col_permid] if col_permid else None
    master["PrimaryRIC"] = core[col_primary_ric] if col_primary_ric else None
    master["InstrumentType"] = core[col_instr_type] if col_instr_type else None
    master["ExchangeName"] = core[col_exchange] if col_exchange else None
    master["HeadquartersCountry"] = core[col_country] if col_country else None

    for missing_field, colname in [
        ("ISIN", col_isin), ("CUSIP", col_cusip), ("TickerSymbol", col_ticker),
        ("OrganizationPermID", col_permid), ("PrimaryRIC", col_primary_ric),
        ("InstrumentType", col_instr_type), ("ExchangeName", col_exchange),
        ("HeadquartersCountry", col_country),
    ]:
        if colname is None:
            audit["issues"].append(
                f"Campo core '{missing_field}' no se pudo resolver en la "
                f"respuesta de LSEG (columnas disponibles: "
                f"{list(core.columns)}). Queda como NULL en todo el "
                f"Security Master."
            )

    # --- campos extendidos, si estan disponibles ---------------------------
    extended = load_raw_extended()
    if extended is not None:
        ext_ric = find_col(extended, ["Instrument", "RIC"])
        ext_currency = find_col(extended, ["Trade Currency Code", "TradeCurrencyCode", "Currency"], required=False)
        ext_sedol = find_col(extended, ["SEDOL"], required=False)

        ext_slim = pd.DataFrame({"RIC": extended[ext_ric]})
        if ext_currency:
            ext_slim["Currency"] = extended[ext_currency]
        if ext_sedol:
            ext_slim["SEDOL"] = extended[ext_sedol]

        master = master.merge(ext_slim, on="RIC", how="left")
    else:
        master["Currency"] = None
        master["SEDOL"] = None
        audit["issues"].append(
            "Campos extendidos (Currency, SEDOL) no disponibles en esta "
            "corrida. Ver log para el motivo. No bloquea el Security "
            "Master, pero falta completarlos antes de depender de ellos."
        )

    # --- RICs no resueltos: presentes en el universo pero sin metadata ----
    universe_rics = set(universe_df["RIC"].dropna().unique())
    resolved_rics = set(master["RIC"].dropna().unique())
    unresolved = sorted(universe_rics - resolved_rics)
    if unresolved:
        audit["issues"].append(
            f"{len(unresolved)} RICs del universo de investigacion no "
            f"aparecen en la respuesta de metadata de LSEG (posibles RICs "
            f"muy antiguos, descontinuados o con symbology distinta). "
            f"Quedan listados en 'unresolved_rics' del audit report para "
            f"revision manual, NO se eliminan del universo."
        )

    # security con TODOS los campos identificadores vacios: LSEG devolvio
    # la fila pero sin metadata util (distinto de "no aparece" arriba).
    identifier_cols = ["ISIN", "CUSIP", "TickerSymbol", "OrganizationPermID", "PrimaryRIC"]
    all_null_mask = master[identifier_cols].isna().all(axis=1)
    fully_unresolved = master.loc[all_null_mask, "RIC"].tolist()

    audit["unresolved_rics_missing_from_response"] = unresolved
    audit["fully_unresolved_rics_empty_metadata"] = fully_unresolved

    # --- duplicados: se REPORTAN, no se fusionan ---------------------------
    def duplicate_groups(df: pd.DataFrame, col: str) -> dict:
        dup = df[df[col].notna()].groupby(col)["RIC"].apply(list)
        dup = dup[dup.apply(len) > 1]
        return dup.to_dict()

    dup_isin = duplicate_groups(master, "ISIN")
    dup_permid = duplicate_groups(master, "OrganizationPermID")
    dup_primary_ric = duplicate_groups(master, "PrimaryRIC")

    audit["duplicate_isin_groups"] = dup_isin
    audit["duplicate_permid_groups"] = dup_permid
    audit["duplicate_primary_ric_groups"] = dup_primary_ric

    master["FlagUnresolved"] = master["RIC"].isin(fully_unresolved)
    master["FlagDuplicateISIN"] = master["ISIN"].isin(
        [k for k, v in dup_isin.items()]
    )
    master["FlagDuplicatePermID"] = master["OrganizationPermID"].isin(
        [k for k, v in dup_permid.items()]
    )

    # --- ContinuityHint: heuristica de auditoria, NO vinculante ------------
    # Objetivo: dentro de los grupos duplicados por ISIN o por PermID,
    # distinguir a simple vista:
    #   - ISIN_SAME_INSTRUMENT: mismo ISIN => por definicion es la MISMA
    #     security, solo cambio de RIC en el tiempo. Continuidad casi segura.
    #   - PERMID_SHARE_CLASS_SUFFIX_PATTERN: tickers que difieren solo en
    #     una letra de sufijo al final (ej. GOOG/GOOGL, NWS/NWSA, UA/UAA).
    #     Patron tipico de clases de acciones DISTINTAS de la misma empresa.
    #     README seccion 20: esto NO debe fusionarse.
    #   - PERMID_SAME_TICKER: mismo ticker, distinto ISIN (ej. Dollar
    #     General, Prologis). Tipico de reorganizaciones/reIPOs de la
    #     misma linea de negocio.
    #   - PERMID_DIFFERENT_TICKER_ROOT: tickers sin relacion aparente
    #     (ej. AMR/AAL, CHK/EXE, PVT/UNM). Tipico de cambios de nombre o
    #     fusiones absorbidas; a menudo el propio campo PrimaryRIC de LSEG
    #     ya apunta de la linea vieja a la nueva.
    #   - PERMID_AMBIGUOUS_MISSING_TICKER: no se puede clasificar por
    #     falta de TickerSymbol en alguno de los RICs del grupo.
    #
    # IMPORTANTE: esto es un HINT para revision manual, no una decision.
    # Ningun RIC se fusiona, renombra ni descarta a partir de esto.
    def classify_ticker_pair(ticker_a, ticker_b) -> str:
        if pd.isna(ticker_a) or pd.isna(ticker_b):
            return "PERMID_AMBIGUOUS_MISSING_TICKER"
        a, b = str(ticker_a).strip().upper(), str(ticker_b).strip().upper()
        if a == b:
            return "PERMID_SAME_TICKER"
        shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
        if longer.startswith(shorter) and len(longer) - len(shorter) == 1:
            return "PERMID_SHARE_CLASS_SUFFIX_PATTERN"
        if len(a) == len(b) and a[:-1] == b[:-1]:
            return "PERMID_SHARE_CLASS_SUFFIX_PATTERN"
        return "PERMID_DIFFERENT_TICKER_ROOT"

    continuity_hint = pd.Series(index=master.index, dtype=object)
    continuity_group_key = pd.Series(index=master.index, dtype=object)

    ric_to_ticker = dict(zip(master["RIC"], master["TickerSymbol"]))

    for isin, rics in dup_isin.items():
        mask = master["RIC"].isin(rics)
        continuity_hint.loc[mask] = "ISIN_SAME_INSTRUMENT"
        continuity_group_key.loc[mask] = f"ISIN:{isin}"

    for permid, rics in dup_permid.items():
        mask = master["RIC"].isin(rics) & continuity_hint.isna()
        if not mask.any():
            continue  # ya cubierto por un grupo de ISIN, no lo pisamos
        labels = set()
        rics_in_group = [r for r in rics if r in ric_to_ticker]
        for a_idx in range(len(rics_in_group)):
            for b_idx in range(a_idx + 1, len(rics_in_group)):
                labels.add(classify_ticker_pair(
                    ric_to_ticker[rics_in_group[a_idx]],
                    ric_to_ticker[rics_in_group[b_idx]],
                ))
        if "PERMID_SHARE_CLASS_SUFFIX_PATTERN" in labels:
            final_label = "PERMID_SHARE_CLASS_SUFFIX_PATTERN"
        elif "PERMID_SAME_TICKER" in labels or "PERMID_DIFFERENT_TICKER_ROOT" in labels:
            final_label = "PERMID_LIKELY_CONTINUITY"
        else:
            final_label = "PERMID_AMBIGUOUS_MISSING_TICKER"

        continuity_hint.loc[mask] = final_label
        continuity_group_key.loc[mask] = f"PermID:{permid}"

    master["ContinuityHint"] = continuity_hint
    master["ContinuityGroupKey"] = continuity_group_key

    audit["continuity_hint_counts"] = (
        master["ContinuityHint"].value_counts(dropna=True).to_dict()
    )

    return master, audit


# ---------------------------------------------------------------------------
# 7. AUDITORIA
# ---------------------------------------------------------------------------

def write_audit_report(master: pd.DataFrame, universe_df: pd.DataFrame, audit: dict) -> None:
    report = {
        "generated_at": datetime.now().isoformat(),
        "counts": {
            "n_rics_in_research_universe": int(universe_df["RIC"].nunique()),
            "n_rics_in_security_master": int(len(master)),
            "n_unresolved_missing_from_response": len(audit.get("unresolved_rics_missing_from_response", [])),
            "n_fully_unresolved_empty_metadata": len(audit.get("fully_unresolved_rics_empty_metadata", [])),
            "n_duplicate_isin_groups": len(audit.get("duplicate_isin_groups", {})),
            "n_duplicate_permid_groups": len(audit.get("duplicate_permid_groups", {})),
            "n_duplicate_primary_ric_groups": len(audit.get("duplicate_primary_ric_groups", {})),
            "n_missing_isin": int(master["ISIN"].isna().sum()),
            "n_missing_permid": int(master["OrganizationPermID"].isna().sum()),
            "n_missing_primary_ric": int(master["PrimaryRIC"].isna().sum()),
            "continuity_hint_counts": audit.get("continuity_hint_counts", {}),
        },
        "unresolved_rics_missing_from_response": audit.get("unresolved_rics_missing_from_response", []),
        "fully_unresolved_rics_empty_metadata": audit.get("fully_unresolved_rics_empty_metadata", []),
        "duplicate_isin_groups": audit.get("duplicate_isin_groups", {}),
        "duplicate_permid_groups": audit.get("duplicate_permid_groups", {}),
        "duplicate_primary_ric_groups": audit.get("duplicate_primary_ric_groups", {}),
        "other_issues": audit.get("issues", []),
    }

    out_path = AUDIT_DIR / "security_master_audit_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info("Reporte de auditoria escrito en %s", out_path)

    log.info("----- RESUMEN DE AUDITORIA — SECURITY MASTER -----")
    for k, v in report["counts"].items():
        log.info("%s: %s", k, v)
    if report["other_issues"]:
        log.warning("Otros issues detectados (%d), ver JSON de auditoria.", len(report["other_issues"]))


# ---------------------------------------------------------------------------
# 8. MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    log.info("=== Etapa 2: Security Master ===")
    log.info("PROJECT_ROOT resuelto en: %s", PROJECT_ROOT)

    universe_df, rics = load_research_universe()

    run_downloads(rics)

    log.info("Construyendo Security Master procesado...")
    master, audit = build_security_master(universe_df)

    master_path = PROCESSED_DIR / "security_master.csv"
    master.to_csv(master_path, index=False)
    log.info("Security Master guardado en %s (%d filas).", master_path, len(master))

    write_audit_report(master, universe_df, audit)

    log.info(
        "=== Etapa 2 (primera pasada) completa. Revisar %s antes de "
        "decidir el identificador estable y avanzar a la Etapa 3 "
        "(03_download_daily_market_data.py). NO se descargaron precios. ===",
        AUDIT_DIR,
    )


if __name__ == "__main__":
    main()