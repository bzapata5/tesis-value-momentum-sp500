"""
01_build_sp500_membership_history.py

Etapa 1 — Historial de membership del S&P 500.

OBJETIVO
--------
Construir un universo histórico auditable para la tesis (1995-01-01 a
2025-12-31), evitando depender de snapshots históricos directos de 0#.SPX.

METODO
------
1) Se usa una composición ACTUAL de 0#.SPX como anchor.
2) Se descargan Joiners/Leavers desde 1995-01-01 hasta la fecha exacta del anchor.
   - 1995-2025 = muestra de investigación.
   - después de 2025 = puente técnico solamente.
3) Se reconstruye el estado al 1994-12-31 algebraicamente por RIC:

       InitialMembership = CurrentMembership - (JoinCount - LeaveCount)

4) El universo de investigación queda definido por:
   - miembros ya presentes al inicio de 1995; o
   - primer JOIN efectivo entre 1995-01-01 y 2025-12-31.
5) Salir luego del índice NO elimina la security del universo de la tesis.

IMPORTANTE
----------
Los eventos posteriores a 2025-12-31 se usan solo para conectar el anchor
actual con el final de 2025. Nunca forman parte de la muestra del backtest.
"""

from __future__ import annotations

import json
import logging
import sys
import time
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
RAW_DIR = DATA_ROOT / "Raw" / "Membership"
PROCESSED_DIR = DATA_ROOT / "Processed" / "Membership"
AUDIT_DIR = DATA_ROOT / "Audit" / "Membership"

for directory in (RAW_DIR, PROCESSED_DIR, AUDIT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

LOG_PATH = AUDIT_DIR / f"01_membership_{datetime.now():%Y%m%d_%H%M%S}.log"

INDEX_RIC = ".SPX"
CHAIN_RIC = "0#.SPX"

RESEARCH_START = date(1995, 1, 1)
RESEARCH_END = date(2025, 12, 31)
BASELINE_DATE = date(1994, 12, 31)

MAX_RETRIES = 5
RETRY_BACKOFF_SECONDS = 15
PAUSE_BETWEEN_REQUESTS = 1

CURRENT_SNAPSHOT_PATH = RAW_DIR / "current_constituents.csv"

CHANGE_TYPE_MAP = {
    "joiner": "JOIN",
    "join": "JOIN",
    "added": "JOIN",
    "addition": "JOIN",
    "leaver": "LEAVE",
    "leave": "LEAVE",
    "removed": "LEAVE",
    "deletion": "LEAVE",
}


# ============================================================================
# 1. LOGGING
# ============================================================================

def setup_logging() -> logging.Logger:
    logger = logging.getLogger("sp500_membership")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")

    file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


log = setup_logging()


# ============================================================================
# 2. LSEG
# ============================================================================

def open_lseg_session():
    import lseg.data as ld

    ld.open_session()
    log.info("Sesion LSEG abierta correctamente.")
    return ld


def with_retries(fn, *args, description: str, **kwargs):
    last_exception: Optional[Exception] = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            last_exception = exc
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

    raise last_exception  # type: ignore[misc]


def fetch_current_constituents(ld) -> pd.DataFrame:
    df = ld.get_data(CHAIN_RIC, ["TR.RIC", "TR.CommonName"])

    if "RIC" not in df.columns:
        raise KeyError(
            "LSEG no devolvio columna 'RIC' para 0#.SPX. "
            f"Columnas: {list(df.columns)}"
        )

    columns = ["RIC"]
    if "Company Common Name" in df.columns:
        columns.append("Company Common Name")

    df = df[columns].copy()
    df["SnapshotDate"] = date.today().isoformat()
    df["DownloadedAt"] = datetime.now().isoformat(timespec="seconds")
    return df


def fetch_leavers_joiners(ld, start_date: date, end_date: date) -> pd.DataFrame:
    fields = [
        "TR.IndexJLConstituentRIC",
        "TR.IndexJLConstituentName",
        "TR.IndexJLConstituentChangeDate",
        "TR.IndexJLConstituentRIC.change",
    ]

    params = {
        "SDate": start_date.strftime("%Y%m%d"),
        "EDate": end_date.strftime("%Y%m%d"),
        "IC": "B",
    }

    return ld.get_data(INDEX_RIC, fields, params)


# ============================================================================
# 3. HELPERS
# ============================================================================

def find_col(
    df: pd.DataFrame,
    candidates: list[str],
    required: bool = True,
) -> Optional[str]:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    if required:
        raise KeyError(
            f"No se encontro ninguna columna de {candidates}. "
            f"Columnas: {list(df.columns)}"
        )

    return None


def normalize_change_type(value: object) -> Optional[str]:
    if pd.isna(value):
        return None
    return CHANGE_TYPE_MAP.get(str(value).strip().lower())


def normalize_ric_series(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .replace({"": pd.NA})
    )


# ============================================================================
# 4. ANCHOR ACTUAL
# ============================================================================

def load_or_download_current_snapshot(ld) -> tuple[pd.DataFrame, date]:
    if CURRENT_SNAPSHOT_PATH.exists():
        df = pd.read_csv(CURRENT_SNAPSHOT_PATH)

        if "SnapshotDate" in df.columns:
            values = df["SnapshotDate"].dropna().astype(str).unique().tolist()
            if len(values) != 1:
                raise ValueError(
                    "current_constituents.csv tiene cero o multiples SnapshotDate."
                )
            anchor_date = pd.Timestamp(values[0]).date()

        elif "DownloadedAt" in df.columns:
            values = df["DownloadedAt"].dropna().astype(str).unique().tolist()
            if not values:
                raise ValueError(
                    "current_constituents.csv no permite recuperar fecha de descarga."
                )
            anchor_date = pd.Timestamp(values[0]).date()
            df["SnapshotDate"] = anchor_date.isoformat()
            df.to_csv(CURRENT_SNAPSHOT_PATH, index=False)

        else:
            raise ValueError(
                "current_constituents.csv no contiene SnapshotDate ni DownloadedAt. "
                "Borrarlo y volver a ejecutar para crear un anchor auditable."
            )

        log.info(
            "Usando snapshot existente: %s | %d filas | anchor=%s",
            CURRENT_SNAPSHOT_PATH,
            len(df),
            anchor_date,
        )
        return df, anchor_date

    log.info("Descargando composicion actual del S&P 500...")
    df = with_retries(
        fetch_current_constituents,
        ld,
        description="composicion actual del S&P 500",
    )
    df.to_csv(CURRENT_SNAPSHOT_PATH, index=False)
    anchor_date = pd.Timestamp(df["SnapshotDate"].iloc[0]).date()

    log.info(
        "Snapshot actual guardado: %s | %d filas | anchor=%s",
        CURRENT_SNAPSHOT_PATH,
        len(df),
        anchor_date,
    )
    return df, anchor_date


# ============================================================================
# 5. DESCARGA DE EVENTOS
# ============================================================================

def event_window_for_year(year: int, anchor_date: date) -> tuple[date, date]:
    start_date = date(year, 1, 1)
    end_date = date(year, 12, 31)

    if year == RESEARCH_START.year:
        start_date = RESEARCH_START

    if year == anchor_date.year:
        end_date = anchor_date

    return start_date, end_date


def raw_chunk_path(year: int) -> Path:
    return RAW_DIR / f"leavers_joiners_{year}.csv"


def existing_chunk_covers_window(
    path: Path,
    expected_start: date,
    expected_end: date,
) -> bool:
    if not path.exists():
        return False

    # Los históricos 1995-2025 ya descargados se conservan tal cual.
    if expected_end <= RESEARCH_END:
        return True

    # Para el bridge post-2025 exigimos metadata exacta de cobertura.
    try:
        df = pd.read_csv(path)

        if "_QueryStart" not in df.columns or "_QueryEnd" not in df.columns:
            return False

        starts = df["_QueryStart"].dropna().astype(str).unique().tolist()
        ends = df["_QueryEnd"].dropna().astype(str).unique().tolist()

        if len(starts) != 1 or len(ends) != 1:
            return False

        actual_start = pd.Timestamp(starts[0]).date()
        actual_end = pd.Timestamp(ends[0]).date()

        return actual_start == expected_start and actual_end == expected_end
    except Exception:
        return False


def ensure_event_chunks(ld, anchor_date: date) -> None:
    if anchor_date < RESEARCH_END:
        raise ValueError(
            f"Anchor {anchor_date} anterior a research end {RESEARCH_END}."
        )

    for year in range(RESEARCH_START.year, anchor_date.year + 1):
        start_date, end_date = event_window_for_year(year, anchor_date)
        path = raw_chunk_path(year)

        if existing_chunk_covers_window(path, start_date, end_date):
            role = "RESEARCH" if year <= RESEARCH_END.year else "BRIDGE"
            log.info("Chunk %d ya disponible (%s), se omite.", year, role)
            continue

        role = "RESEARCH" if end_date <= RESEARCH_END else "BRIDGE-ONLY"
        log.info(
            "Descargando Joiners/Leavers %d: %s -> %s [%s]",
            year,
            start_date,
            end_date,
            role,
        )

        df = with_retries(
            fetch_leavers_joiners,
            ld,
            start_date,
            end_date,
            description=f"Joiners/Leavers {year}",
        )

        df["_QueryStart"] = start_date.isoformat()
        df["_QueryEnd"] = end_date.isoformat()
        df["_DownloadedAt"] = datetime.now().isoformat(timespec="seconds")
        df["_Role"] = role

        df.to_csv(path, index=False)
        log.info("Guardado %s (%d filas).", path, len(df))
        time.sleep(PAUSE_BETWEEN_REQUESTS)


# ============================================================================
# 6. NORMALIZAR EVENTOS RAW
# ============================================================================

def load_and_normalize_events(anchor_date: date) -> tuple[pd.DataFrame, dict]:
    frames: list[pd.DataFrame] = []
    unmapped_values: set[str] = set()

    for year in range(RESEARCH_START.year, anchor_date.year + 1):
        path = raw_chunk_path(year)
        if not path.exists():
            raise FileNotFoundError(f"Falta chunk esperado: {path}")

        raw = pd.read_csv(path)

        col_ric = find_col(raw, ["Constituent RIC", "RIC"])
        col_name = find_col(
            raw,
            ["Constituent Name", "Company Common Name", "Name"],
            required=False,
        )
        col_date = find_col(
            raw,
            ["Change Date", "Constituent Change Date", "Date"],
        )
        col_change = find_col(raw, ["Change", "change"])

        normalized_change = raw[col_change].apply(normalize_change_type)

        unknown_mask = normalized_change.isna() & raw[col_change].notna()
        for value in raw.loc[unknown_mask, col_change].astype(str):
            unmapped_values.add(value)

        frame = pd.DataFrame(
            {
                "RIC": normalize_ric_series(raw[col_ric]),
                "Name": (
                    raw[col_name]
                    if col_name is not None
                    else pd.Series(pd.NA, index=raw.index)
                ),
                "EventDate": pd.to_datetime(raw[col_date], errors="coerce"),
                "EventType": normalized_change,
                "RawYear": year,
                "RawRow": range(len(raw)),
            }
        )
        frames.append(frame)

    events = pd.concat(frames, ignore_index=True)

    missing_ric = int(events["RIC"].isna().sum())
    missing_date = int(events["EventDate"].isna().sum())
    missing_type = int(events["EventType"].isna().sum())

    exact_duplicate_mask = events.duplicated(
        subset=["RIC", "EventDate", "EventType"],
        keep=False,
    )
    exact_duplicates = events[exact_duplicate_mask].copy()

    audit = {
        "unmapped_change_values": sorted(unmapped_values),
        "missing_ric": missing_ric,
        "missing_date": missing_date,
        "missing_type": missing_type,
        "exact_duplicate_event_rows": int(len(exact_duplicates)),
    }

    if missing_ric or missing_date or missing_type:
        raise ValueError(
            "Hay eventos sin RIC, fecha o tipo normalizado. "
            f"missing_ric={missing_ric}, missing_date={missing_date}, "
            f"missing_type={missing_type}."
        )

    if not exact_duplicates.empty:
        duplicate_path = AUDIT_DIR / "exact_duplicate_membership_events.csv"
        exact_duplicates.to_csv(duplicate_path, index=False)
        raise ValueError(
            "Hay eventos duplicados exactos (mismo RIC, fecha y tipo). "
            f"Revisar {duplicate_path}."
        )

    events = events[events["EventDate"].dt.date <= anchor_date].copy()
    events = events.sort_values(
        ["EventDate", "RawYear", "RawRow"]
    ).reset_index(drop=True)

    return events, audit


# ============================================================================
# 7. RECONSTRUCCION ALGEBRAICA DEL ESTADO INICIAL
# ============================================================================

def build_current_set(current_df: pd.DataFrame) -> set[str]:
    current_df = current_df.copy()
    current_df["RIC"] = normalize_ric_series(current_df["RIC"])
    return set(current_df["RIC"].dropna().astype(str))


def build_membership_balance(
    events_all: pd.DataFrame,
    current_set: set[str],
) -> pd.DataFrame:
    grouped = (
        events_all.groupby("RIC")
        .agg(
            JoinCountAll=(
                "EventType",
                lambda x: int((x == "JOIN").sum()),
            ),
            LeaveCountAll=(
                "EventType",
                lambda x: int((x == "LEAVE").sum()),
            ),
            FirstEventAll=("EventDate", "min"),
            LastEventAll=("EventDate", "max"),
        )
        .reset_index()
    )

    all_rics = sorted(set(grouped["RIC"].dropna().astype(str)) | current_set)
    balance = pd.DataFrame({"RIC": all_rics})
    balance = balance.merge(grouped, on="RIC", how="left")

    for column in ("JoinCountAll", "LeaveCountAll"):
        balance[column] = balance[column].fillna(0).astype(int)

    balance["NetEventsAll"] = (
        balance["JoinCountAll"] - balance["LeaveCountAll"]
    )
    balance["CurrentMembership"] = balance["RIC"].isin(current_set).astype(int)
    balance["InitialMembership"] = (
        balance["CurrentMembership"] - balance["NetEventsAll"]
    )

    return balance


def validate_initial_membership(balance: pd.DataFrame) -> None:
    invalid = balance[~balance["InitialMembership"].isin([0, 1])].copy()

    if not invalid.empty:
        path = AUDIT_DIR / "invalid_initial_membership_states.csv"
        invalid.to_csv(path, index=False)
        raise ValueError(
            f"{len(invalid)} RICs producen InitialMembership fuera de 0/1. "
            f"Revisar {path}."
        )


# ============================================================================
# 8. UNIVERSO DE INVESTIGACION 1995-2025
# ============================================================================

def build_name_map(
    current_df: pd.DataFrame,
    events_all: pd.DataFrame,
) -> dict[str, str]:
    name_map: dict[str, str] = {}

    if "Company Common Name" in current_df.columns:
        for _, row in current_df.iterrows():
            ric = row.get("RIC")
            name = row.get("Company Common Name")
            if pd.notna(ric) and pd.notna(name):
                name_map[str(ric).strip()] = str(name)

    for _, row in events_all.iterrows():
        ric = row.get("RIC")
        name = row.get("Name")
        if pd.notna(ric) and pd.notna(name):
            name_map.setdefault(str(ric).strip(), str(name))

    return name_map


def build_research_universe(
    balance: pd.DataFrame,
    events_all: pd.DataFrame,
    current_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    research_events = events_all[
        (events_all["EventDate"].dt.date >= RESEARCH_START)
        & (events_all["EventDate"].dt.date <= RESEARCH_END)
    ].copy()

    bridge_events = events_all[
        events_all["EventDate"].dt.date > RESEARCH_END
    ].copy()

    initial_members = set(
        balance.loc[
            balance["InitialMembership"] == 1,
            "RIC",
        ].astype(str)
    )

    joins_research = research_events[
        research_events["EventType"] == "JOIN"
    ].copy()

    first_join_research = (
        joins_research.groupby("RIC")["EventDate"].min().to_dict()
    )

    research_universe_rics = sorted(initial_members | set(first_join_research.keys()))
    name_map = build_name_map(current_df, events_all)

    rows = []

    for ric in research_universe_rics:
        was_member_at_start = ric in initial_members
        first_join = first_join_research.get(ric)

        if was_member_at_start:
            first_effective_entry_in_sample = pd.NaT
            first_eligible_date = pd.Timestamp(RESEARCH_START)
            entry_basis = "MEMBER_AT_START"
        else:
            first_effective_entry_in_sample = first_join
            first_eligible_date = first_join
            entry_basis = "FIRST_JOIN_IN_RESEARCH"

        ric_events_research = research_events[research_events["RIC"] == ric]

        join_count_research = int(
            (ric_events_research["EventType"] == "JOIN").sum()
        )
        leave_count_research = int(
            (ric_events_research["EventType"] == "LEAVE").sum()
        )

        initial_state = int(was_member_at_start)
        in_index_at_research_end = (
            initial_state + join_count_research - leave_count_research
        )

        rows.append(
            {
                "RIC": ric,
                "Name": name_map.get(ric),
                "WasMemberAtResearchStart": was_member_at_start,
                "FirstEffectiveSP500EntryInSample": (
                    first_effective_entry_in_sample.date().isoformat()
                    if pd.notna(first_effective_entry_in_sample)
                    else None
                ),
                "FirstEligibleDate": (
                    first_eligible_date.date().isoformat()
                    if pd.notna(first_eligible_date)
                    else None
                ),
                "EligibilityBasis": entry_basis,
                "JoinCountResearch": join_count_research,
                "LeaveCountResearch": leave_count_research,
                "InIndexAtResearchEnd": in_index_at_research_end,
                "EverLeftIndexDuringResearch": leave_count_research > 0,
            }
        )

    universe = pd.DataFrame(rows)

    invalid_end_state = universe[
        ~universe["InIndexAtResearchEnd"].isin([0, 1])
    ].copy()

    if not invalid_end_state.empty:
        path = AUDIT_DIR / "invalid_research_end_membership_states.csv"
        invalid_end_state.to_csv(path, index=False)
        log.warning(
            "%d RICs tienen estado 2025 fuera de 0/1. Revisar %s.",
            len(invalid_end_state),
            path,
        )

    return universe, research_events, bridge_events


# ============================================================================
# 9. AUDITORIAS
# ============================================================================

def build_same_day_join_leave(events: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        events.groupby(["RIC", "EventDate"])["EventType"]
        .agg(list)
        .reset_index()
    )

    mask = grouped["EventType"].apply(
        lambda values: "JOIN" in values and "LEAVE" in values
    )
    return grouped[mask].copy()


def validate_anchor_reconciliation(
    balance: pd.DataFrame,
    current_set: set[str],
) -> tuple[set[str], set[str]]:
    reconstructed_current_set = set(
        balance.loc[
            (balance["InitialMembership"] + balance["NetEventsAll"]) == 1,
            "RIC",
        ].astype(str)
    )

    return (
        reconstructed_current_set - current_set,
        current_set - reconstructed_current_set,
    )


# ============================================================================
# 10. OUTPUTS
# ============================================================================

def write_outputs(
    current_df: pd.DataFrame,
    anchor_date: date,
    events_all: pd.DataFrame,
    research_events: pd.DataFrame,
    bridge_events: pd.DataFrame,
    balance: pd.DataFrame,
    universe: pd.DataFrame,
    normalization_audit: dict,
) -> None:
    current_set = build_current_set(current_df)

    initial_constituents = balance[
        balance["InitialMembership"] == 1
    ].copy()

    name_map = build_name_map(current_df, events_all)
    initial_constituents["Name"] = initial_constituents["RIC"].map(name_map)
    initial_constituents["BaselineDate"] = BASELINE_DATE.isoformat()

    research_end_constituents = universe[
        universe["InIndexAtResearchEnd"] == 1
    ].copy()

    same_day = build_same_day_join_leave(research_events)

    only_reconstructed, only_current = validate_anchor_reconciliation(
        balance,
        current_set,
    )

    events_all.to_csv(
        PROCESSED_DIR / "membership_events_all_to_anchor.csv",
        index=False,
    )
    research_events.to_csv(
        PROCESSED_DIR / "membership_events_research_1995_2025.csv",
        index=False,
    )
    bridge_events.to_csv(
        PROCESSED_DIR / "membership_events_bridge_after_2025.csv",
        index=False,
    )
    balance.to_csv(
        PROCESSED_DIR / "membership_balance_to_anchor.csv",
        index=False,
    )
    initial_constituents.to_csv(
        PROCESSED_DIR / "baseline_constituents_1994_12_31.csv",
        index=False,
    )
    universe.to_csv(
        PROCESSED_DIR / "research_universe_1995_2025.csv",
        index=False,
    )
    research_end_constituents.to_csv(
        PROCESSED_DIR / "sp500_constituents_2025_12_31_reconstructed.csv",
        index=False,
    )
    same_day.to_csv(
        AUDIT_DIR / "same_day_join_leave_research.csv",
        index=False,
    )

    audit_report = {
        "generated_at": datetime.now().isoformat(),
        "methodology": {
            "research_start": RESEARCH_START.isoformat(),
            "research_end": RESEARCH_END.isoformat(),
            "baseline_date": BASELINE_DATE.isoformat(),
            "anchor_date": anchor_date.isoformat(),
            "post_2025_events_are_bridge_only": True,
            "initial_state_formula": (
                "CurrentMembership - (JoinCountAll - LeaveCountAll)"
            ),
        },
        "counts": {
            "current_anchor_rics": len(current_set),
            "all_events_to_anchor": int(len(events_all)),
            "research_events_1995_2025": int(len(research_events)),
            "bridge_events_after_2025": int(len(bridge_events)),
            "baseline_constituents": int(len(initial_constituents)),
            "research_universe_rics": int(len(universe)),
            "reconstructed_sp500_rics_at_2025_12_31": int(
                len(research_end_constituents)
            ),
            "same_day_join_leave_cases_research": int(len(same_day)),
        },
        "normalization": normalization_audit,
        "anchor_reconciliation": {
            "only_reconstructed_not_current": sorted(only_reconstructed),
            "only_current_not_reconstructed": sorted(only_current),
            "exact_match": (
                len(only_reconstructed) == 0 and len(only_current) == 0
            ),
        },
        "research_end_invalid_state_count": int(
            (~universe["InIndexAtResearchEnd"].isin([0, 1])).sum()
        ),
    }

    audit_path = AUDIT_DIR / "membership_audit_report.json"
    audit_path.write_text(
        json.dumps(audit_report, indent=2, default=str),
        encoding="utf-8",
    )

    log.info("----- RESUMEN -----")
    log.info("Anchor date: %s", anchor_date)
    log.info("Current anchor RICs: %d", len(current_set))
    log.info("Eventos totales hasta anchor: %d", len(events_all))
    log.info("Eventos research 1995-2025: %d", len(research_events))
    log.info("Eventos bridge post-2025: %d", len(bridge_events))
    log.info(
        "Constituyentes baseline 1994-12-31: %d",
        len(initial_constituents),
    )
    log.info("RICs universo research: %d", len(universe))
    log.info(
        "S&P 500 reconstruido al 2025-12-31: %d",
        len(research_end_constituents),
    )
    log.info(
        "Reconciliacion exacta contra anchor: %s",
        audit_report["anchor_reconciliation"]["exact_match"],
    )

    if only_reconstructed or only_current:
        log.warning(
            "La reconciliacion contra el anchor NO es exacta. "
            "Revisar membership_audit_report.json."
        )


# ============================================================================
# 11. MAIN
# ============================================================================

def main() -> None:
    log.info("=== Etapa 1: Membership History S&P 500 ===")
    log.info("PROJECT_ROOT: %s", PROJECT_ROOT)
    log.info("Research: %s -> %s", RESEARCH_START, RESEARCH_END)

    ld = with_retries(
        open_lseg_session,
        description="apertura de sesion LSEG",
    )

    try:
        current_df, anchor_date = load_or_download_current_snapshot(ld)
        log.info("Anchor actual fijado en %s.", anchor_date)

        ensure_event_chunks(ld, anchor_date)

        events_all, normalization_audit = load_and_normalize_events(anchor_date)
        current_set = build_current_set(current_df)

        balance = build_membership_balance(events_all, current_set)
        validate_initial_membership(balance)

        universe, research_events, bridge_events = build_research_universe(
            balance,
            events_all,
            current_df,
        )

        write_outputs(
            current_df=current_df,
            anchor_date=anchor_date,
            events_all=events_all,
            research_events=research_events,
            bridge_events=bridge_events,
            balance=balance,
            universe=universe,
            normalization_audit=normalization_audit,
        )

        log.info(
            "=== Etapa 1 completa. Revisar Audit/Membership antes de Etapa 2. ==="
        )

    finally:
        try:
            ld.close_session()
        except Exception:
            pass


if __name__ == "__main__":
    main()