"""
06k_build_final_point_in_time_availability.py

Etapa 06k — Construcción FINAL de disponibilidad point-in-time de fundamentals
por fecha común de rebalanceo.

DECISIÓN METODOLÓGICA
---------------------
Fecha común de rebalanceo:
    Calendar quarter-end + 60 días calendario,
    ajustada al primer trading day observado >= fecha objetivo.

Para cada RIC, StatementType y RebalanceDate:
    seleccionar el período contable MÁS RECIENTE cuyo
    OriginalAnnouncementDate ya era público en esa fecha.

Regla de validez temporal de AnnouncementDate:
    0 <= AnnouncementDate - PeriodEndDate <= 365 días.

Justificación operacional:
- Los lags negativos son temporalmente imposibles.
- Los lags de 181-365 días se conservan: pueden corresponder a publicaciones
  realmente tardías y, si ya eran públicas, deben poder entrar en un
  rebalanceo posterior.
- Los lags >365 días se tratan como metadata extrema / no confiable para
  representar la publicación original. No se usan automáticamente.
- Si no hay nuevo fundamental válido en un rebalanceo, se mantiene el último
  período válido ya disponible (CARRY_FORWARD).
- Cada rebalanceo se resuelve independientemente: una empresa puede estar
  atrasada en un rebalanceo y actualizarse normalmente en el siguiente.

MUY IMPORTANTE
--------------
El lag de 60 días define SOLO la fecha común de rebalanceo.
NO filtra fundamentals por "lag <= 60".

NO calcula TTM.
NO calcula ratios.
NO requiere LSEG/Refinitiv abierto.

INPUTS
------
Data/SP500/Processed/Fundamentals/
    value_fundamentals_quarterly_raw.csv
    rebalance_schedule_60d.csv

Data/SP500/Processed/Membership/
    research_universe_1995_2025.csv

OUTPUTS
-------
Data/SP500/Processed/Fundamentals/
    fundamental_availability_by_rebalance_FINAL.csv

Data/SP500/Audit/Fundamentals/
    06k_final_availability_summary.csv
    06k_final_no_available_by_ric.csv
    06k_excluded_temporal_metadata.csv
    06k_final_availability_audit.json
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd


# =============================================================================
# 0. PATHS / CONFIG
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]   # carpeta del repositorio
import sys  # noqa: E402
sys.path.append(str(PROJECT_ROOT))
from config import DATA_ROOT  # noqa: E402  ruta de datos centralizada (ver config.py)

FUND_PATH = (
    DATA_ROOT
    / "Processed"
    / "Fundamentals"
    / "value_fundamentals_quarterly_raw.csv"
)

SCHEDULE_PATH = (
    DATA_ROOT
    / "Processed"
    / "Fundamentals"
    / "rebalance_schedule_60d.csv"
)

UNIVERSE_PATH = (
    DATA_ROOT
    / "Processed"
    / "Membership"
    / "research_universe_1995_2025.csv"
)

PROCESSED_DIR = DATA_ROOT / "Processed" / "Fundamentals"
AUDIT_DIR = DATA_ROOT / "Audit" / "Fundamentals"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FINAL = (
    PROCESSED_DIR
    / "fundamental_availability_by_rebalance_FINAL.csv"
)

OUT_SUMMARY = (
    AUDIT_DIR
    / "06k_final_availability_summary.csv"
)

OUT_NO_AVAILABLE = (
    AUDIT_DIR
    / "06k_final_no_available_by_ric.csv"
)

OUT_EXCLUDED = (
    AUDIT_DIR
    / "06k_excluded_temporal_metadata.csv"
)

OUT_JSON = (
    AUDIT_DIR
    / "06k_final_availability_audit.json"
)

VALID_LAG_MIN = 0
VALID_LAG_MAX = 365


# =============================================================================
# 1. HELPERS
# =============================================================================

def first_existing(columns, candidates) -> Optional[str]:
    cols = list(columns)

    for c in candidates:
        if c in cols:
            return c

    upper_map = {str(c).upper(): c for c in cols}

    for c in candidates:
        key = str(c).upper()

        if key in upper_map:
            return upper_map[key]

    return None


def contains_col(columns, *tokens) -> Optional[str]:
    for c in columns:
        u = str(c).upper()

        if all(
            token.upper() in u
            for token in tokens
        ):
            return c

    return None


def parse_datetime_naive(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(
        series,
        errors="coerce",
        utc=True,
    )

    return parsed.dt.tz_convert(None)


# =============================================================================
# 2. LOAD
# =============================================================================

for path in [
    FUND_PATH,
    SCHEDULE_PATH,
    UNIVERSE_PATH,
]:
    if not path.exists():
        raise FileNotFoundError(
            f"No se encuentra:\n{path}"
        )


fund = pd.read_csv(
    FUND_PATH,
    low_memory=False,
)

schedule = pd.read_csv(
    SCHEDULE_PATH,
    low_memory=False,
)

univ = pd.read_csv(
    UNIVERSE_PATH,
    low_memory=False,
)


print(
    "=== 06K — FINAL POINT-IN-TIME AVAILABILITY ==="
)

print(
    "Fundamental rows:",
    len(
        fund
    ),
)

print(
    "Rebalances:",
    len(
        schedule
    ),
)


# =============================================================================
# 3. RESOLVE COLUMNS
# =============================================================================

ric_col = first_existing(
    fund.columns,
    [
        "_UniverseRIC",
        "RIC",
        "Instrument",
    ],
)

period_end_col = (
    first_existing(
        fund.columns,
        [
            "TR.F.PERIODENDDATE",
            "TR.F.PeriodEndDate",
        ],
    )
    or contains_col(
        fund.columns,
        "PERIODENDDATE",
    )
)

fperiod_col = (
    first_existing(
        fund.columns,
        [
            "TR.F.PERIODENDDATE.FPERIOD",
            "TR.F.PeriodEndDate.fperiod",
        ],
    )
    or contains_col(
        fund.columns,
        "FPERIOD",
    )
)

ann_cols = {
    "INC": contains_col(
        fund.columns,
        "ORIGINALANNOUNCEMENTDATE",
        "INC",
    ),
    "BAL": contains_col(
        fund.columns,
        "ORIGINALANNOUNCEMENTDATE",
        "BAL",
    ),
    "CAS": contains_col(
        fund.columns,
        "ORIGINALANNOUNCEMENTDATE",
        "CAS",
    ),
}

if ric_col is None:
    raise KeyError(
        "No encuentro RIC."
    )

if period_end_col is None:
    raise KeyError(
        "No encuentro PeriodEndDate."
    )

for st, col in ann_cols.items():
    if col is None:
        raise KeyError(
            f"No encuentro AnnouncementDate para {st}."
        )


univ_ric_col = first_existing(
    univ.columns,
    [
        "RIC",
        "Instrument",
    ],
)

if univ_ric_col is None:
    raise KeyError(
        "No encuentro RIC en research_universe."
    )

if "FirstEligibleDate" not in univ.columns:
    raise KeyError(
        "No encuentro FirstEligibleDate."
    )


# =============================================================================
# 4. NORMALIZE DATES
# =============================================================================

fund["_RIC"] = (
    fund[ric_col]
    .astype(str)
    .str.strip()
)

fund["_PeriodEnd"] = parse_datetime_naive(
    fund[period_end_col]
)

for st, col in ann_cols.items():

    fund[f"_Ann_{st}"] = parse_datetime_naive(
        fund[col]
    )

    fund[f"_Lag_{st}"] = (
        fund[f"_Ann_{st}"]
        - fund["_PeriodEnd"]
    ).dt.days


schedule["RebalanceDate"] = parse_datetime_naive(
    schedule["RebalanceDate"]
)

schedule = (
    schedule
    .dropna(
        subset=[
            "RebalanceDate",
        ]
    )
    .sort_values(
        "RebalanceDate"
    )
    .drop_duplicates(
        "RebalanceDate"
    )
)


elig = univ[
    [
        univ_ric_col,
        "FirstEligibleDate",
    ]
].copy()

elig.columns = [
    "RIC",
    "FirstEligibleDate",
]

elig["RIC"] = (
    elig["RIC"]
    .astype(str)
    .str.strip()
)

elig["FirstEligibleDate"] = parse_datetime_naive(
    elig["FirstEligibleDate"]
)

elig = elig.drop_duplicates(
    "RIC"
)

eligibility_map = (
    elig
    .set_index(
        "RIC"
    )[
        "FirstEligibleDate"
    ]
    .to_dict()
)


# =============================================================================
# 5. AUDIT EXCLUDED TEMPORAL METADATA
# =============================================================================

excluded_parts = []


for st in [
    "INC",
    "BAL",
    "CAS",
]:

    ann_col = f"_Ann_{st}"
    lag_col = f"_Lag_{st}"

    reason = pd.Series(
        pd.NA,
        index=fund.index,
        dtype="object",
    )

    reason.loc[
        fund["_PeriodEnd"].isna()
    ] = "MISSING_PERIOD_END"

    reason.loc[
        fund["_PeriodEnd"].notna()
        & fund[ann_col].isna()
    ] = "MISSING_ANNOUNCEMENT_DATE"

    reason.loc[
        fund["_PeriodEnd"].notna()
        & fund[ann_col].notna()
        & (
            fund[lag_col]
            < VALID_LAG_MIN
        )
    ] = "NEGATIVE_ANNOUNCEMENT_LAG"

    reason.loc[
        fund["_PeriodEnd"].notna()
        & fund[ann_col].notna()
        & (
            fund[lag_col]
            > VALID_LAG_MAX
        )
    ] = "ANNOUNCEMENT_LAG_GT_365"

    mask = reason.notna()

    if mask.any():

        cols = [
            "_RIC",
            "_PeriodEnd",
            ann_col,
            lag_col,
        ]

        if (
            fperiod_col is not None
            and fperiod_col in fund.columns
        ):
            cols.append(
                fperiod_col
            )

        tmp = fund.loc[
            mask,
            cols,
        ].copy()

        tmp = tmp.rename(
            columns={
                "_RIC": "RIC",
                "_PeriodEnd": "PeriodEndDate",
                ann_col: "AnnouncementDate",
                lag_col: "AnnouncementLagDays",
            }
        )

        tmp["StatementType"] = st
        tmp["ExclusionReason"] = reason.loc[
            mask
        ].values

        excluded_parts.append(
            tmp
        )


if excluded_parts:

    excluded = pd.concat(
        excluded_parts,
        ignore_index=True,
        sort=False,
    )

else:

    excluded = pd.DataFrame()


excluded.to_csv(
    OUT_EXCLUDED,
    index=False,
)


# =============================================================================
# 6. BUILD VALID HISTORIES
# =============================================================================

histories = {}
multiple_valid_ann = {}


for st in [
    "INC",
    "BAL",
    "CAS",
]:

    ann_col = f"_Ann_{st}"
    lag_col = f"_Lag_{st}"

    mask = (
        fund["_PeriodEnd"].notna()
        & fund[ann_col].notna()
        & fund[lag_col].between(
            VALID_LAG_MIN,
            VALID_LAG_MAX,
            inclusive="both",
        )
    )

    cols = [
        "_RIC",
        "_PeriodEnd",
        ann_col,
        lag_col,
    ]

    if (
        fperiod_col is not None
        and fperiod_col in fund.columns
    ):
        cols.append(
            fperiod_col
        )

    h = fund.loc[
        mask,
        cols,
    ].copy()

    h = h.drop_duplicates()

    ann_counts = (
        h
        .groupby(
            [
                "_RIC",
                "_PeriodEnd",
            ]
        )[
            ann_col
        ]
        .nunique()
    )

    multiple_valid_ann[st] = int(
        (
            ann_counts
            > 1
        ).sum()
    )

    # If multiple valid rows survive for the same RIC/PeriodEnd,
    # use earliest plausible original announcement.
    h = (
        h
        .sort_values(
            [
                "_RIC",
                "_PeriodEnd",
                ann_col,
            ]
        )
        .drop_duplicates(
            subset=[
                "_RIC",
                "_PeriodEnd",
            ],
            keep="first",
        )
    )

    histories[st] = h


# =============================================================================
# 7. FINAL POINT-IN-TIME SELECTION
# =============================================================================

rebalance_dates = (
    schedule[
        "RebalanceDate"
    ]
    .sort_values()
    .tolist()
)

all_rics = sorted(
    fund[
        "_RIC"
    ]
    .dropna()
    .unique()
)

selection_rows = []


for st in [
    "INC",
    "BAL",
    "CAS",
]:

    print()
    print(
        f"Selecting {st}..."
    )

    ann_col = f"_Ann_{st}"
    lag_col = f"_Lag_{st}"

    h = histories[st]

    grouped = {
        ric: g.sort_values(
            [
                "_PeriodEnd",
                ann_col,
            ]
        ).reset_index(
            drop=True
        )
        for ric, g in h.groupby(
            "_RIC"
        )
    }

    for ric in all_rics:

        first_eligible = eligibility_map.get(
            ric
        )

        if (
            first_eligible is None
            or pd.isna(
                first_eligible
            )
        ):
            continue

        ric_rebalances = [
            d
            for d in rebalance_dates
            if d >= first_eligible
        ]

        if not ric_rebalances:
            continue

        rh = grouped.get(
            ric
        )

        previous_selected_period = pd.NaT

        for rebalance_date in ric_rebalances:

            selected_period = pd.NaT
            selected_ann = pd.NaT
            selected_lag = pd.NA
            selected_fperiod = pd.NA

            if (
                rh is not None
                and not rh.empty
            ):

                available = rh.loc[
                    rh[ann_col]
                    <= rebalance_date
                ]

                if not available.empty:

                    # Most recent accounting PERIOD that was already public.
                    selected = (
                        available
                        .sort_values(
                            [
                                "_PeriodEnd",
                                ann_col,
                            ]
                        )
                        .iloc[
                            -1
                        ]
                    )

                    selected_period = selected[
                        "_PeriodEnd"
                    ]

                    selected_ann = selected[
                        ann_col
                    ]

                    selected_lag = selected[
                        lag_col
                    ]

                    if (
                        fperiod_col is not None
                        and fperiod_col in selected.index
                    ):
                        selected_fperiod = selected[
                            fperiod_col
                        ]

            if pd.isna(
                selected_period
            ):
                status = "NO_AVAILABLE_FUNDAMENTAL"

            elif pd.isna(
                previous_selected_period
            ):
                status = "FIRST_AVAILABLE"

            elif (
                selected_period
                > previous_selected_period
            ):
                status = "UPDATED"

            elif (
                selected_period
                == previous_selected_period
            ):
                status = "CARRY_FORWARD"

            else:
                status = "SELECTED_PERIOD_MOVED_BACKWARD"

            selection_rows.append(
                {
                    "RIC": ric,
                    "StatementType": st,
                    "FirstEligibleDate": first_eligible,
                    "RebalanceDate": rebalance_date,
                    "SelectedFiscalPeriod": selected_fperiod,
                    "SelectedPeriodEnd": selected_period,
                    "SelectedAnnouncementDate": selected_ann,
                    "SelectedAnnouncementLagDays": selected_lag,
                    "AccountingAgeDaysAtRebalance": (
                        (
                            rebalance_date
                            - selected_period
                        ).days
                        if pd.notna(
                            selected_period
                        )
                        else pd.NA
                    ),
                    "DaysSinceAnnouncement": (
                        (
                            rebalance_date
                            - selected_ann
                        ).days
                        if pd.notna(
                            selected_ann
                        )
                        else pd.NA
                    ),
                    "SelectionStatus": status,
                    "AvailabilityRule": (
                        "0<=AnnouncementLag<=365_AND_AnnDate<=RebalanceDate"
                    ),
                }
            )

            if pd.notna(
                selected_period
            ):
                previous_selected_period = selected_period


final = pd.DataFrame(
    selection_rows
)

final.to_csv(
    OUT_FINAL,
    index=False,
)


# =============================================================================
# 8. SUMMARY BY REBALANCE
# =============================================================================

summary = (
    final
    .groupby(
        [
            "RebalanceDate",
            "StatementType",
            "SelectionStatus",
        ],
        dropna=False,
    )
    .size()
    .reset_index(
        name="Rows"
    )
)

totals = (
    final
    .groupby(
        [
            "RebalanceDate",
            "StatementType",
        ]
    )
    .size()
    .reset_index(
        name="EligibleRows"
    )
)

summary = summary.merge(
    totals,
    on=[
        "RebalanceDate",
        "StatementType",
    ],
    how="left",
)

summary["Pct"] = (
    summary["Rows"]
    / summary["EligibleRows"]
    * 100
)

summary.to_csv(
    OUT_SUMMARY,
    index=False,
)


# =============================================================================
# 9. NO AVAILABLE BY RIC
# =============================================================================

no_available = final.loc[
    final["SelectionStatus"]
    == "NO_AVAILABLE_FUNDAMENTAL"
].copy()

if not no_available.empty:

    no_avail_ric = (
        no_available
        .groupby(
            [
                "RIC",
                "StatementType",
            ]
        )
        .agg(
            Rows=(
                "RebalanceDate",
                "size",
            ),
            FirstNoAvailable=(
                "RebalanceDate",
                "min",
            ),
            LastNoAvailable=(
                "RebalanceDate",
                "max",
            ),
        )
        .reset_index()
        .sort_values(
            [
                "Rows",
                "RIC",
            ],
            ascending=[
                False,
                True,
            ],
        )
    )

else:

    no_avail_ric = pd.DataFrame()

no_avail_ric.to_csv(
    OUT_NO_AVAILABLE,
    index=False,
)


# =============================================================================
# 10. AUDIT JSON
# =============================================================================

status_counts = (
    final[
        "SelectionStatus"
    ]
    .value_counts(
        dropna=False
    )
    .to_dict()
)

statement_status = {}

for st in [
    "INC",
    "BAL",
    "CAS",
]:

    sub = final.loc[
        final[
            "StatementType"
        ]
        == st
    ]

    statement_status[st] = {
        str(k): int(v)
        for k, v in (
            sub[
                "SelectionStatus"
            ]
            .value_counts(
                dropna=False
            )
            .to_dict()
            .items()
        )
    }


report = {
    "generated_at": datetime.now().isoformat(),

    "methodology": {
        "rebalance_schedule": (
            "Calendar quarter-end + 60 calendar days, adjusted to first "
            "observed trading day >= target."
        ),
        "selection_rule": (
            "For each RIC, statement type and rebalance independently, select "
            "the most recent PeriodEnd whose OriginalAnnouncementDate was "
            "already public by RebalanceDate."
        ),
        "valid_announcement_lag": {
            "min_days": VALID_LAG_MIN,
            "max_days": VALID_LAG_MAX,
        },
        "carry_forward": True,
        "persistent_one_quarter_lag": False,
        "ttm_calculated": False,
        "ratios_calculated": False,
    },

    "output": {
        "rows": int(
            len(
                final
            )
        ),
        "rics": int(
            final[
                "RIC"
            ].nunique()
        ),
        "status_counts": {
            str(k): int(v)
            for k, v in status_counts.items()
        },
        "status_counts_by_statement": statement_status,
    },

    "excluded_metadata": {
        "rows_statement_level": int(
            len(
                excluded
            )
        ),
        "reason_counts": (
            {
                str(k): int(v)
                for k, v in (
                    excluded[
                        "ExclusionReason"
                    ]
                    .value_counts(
                        dropna=False
                    )
                    .to_dict()
                    .items()
                )
            }
            if not excluded.empty
            else {}
        ),
    },

    "multiple_valid_announcement_dates_same_ric_period": (
        multiple_valid_ann
    ),

    "known_pending_reviews": [
        "19 RICs that failed main fundamental acquisition.",
        "Rows with missing PeriodEnd but non-null fundamentals.",
        "Metadata with AnnouncementLag >365 days.",
    ],
}


OUT_JSON.write_text(
    json.dumps(
        report,
        indent=2,
        default=str,
    ),
    encoding="utf-8",
)


# =============================================================================
# 11. TERMINAL SUMMARY
# =============================================================================

print()
print(
    "=== FINAL SELECTION STATUS ==="
)

for st in [
    "INC",
    "BAL",
    "CAS",
]:

    print()
    print(st)

    print(
        final.loc[
            final[
                "StatementType"
            ]
            == st,
            "SelectionStatus",
        ]
        .value_counts(
            dropna=False
        )
        .to_string()
    )


print()
print(
    "=== EXCLUDED TEMPORAL METADATA ==="
)

if not excluded.empty:

    print(
        excluded[
            "ExclusionReason"
        ]
        .value_counts(
            dropna=False
        )
        .to_string()
    )

else:

    print(
        "None"
    )


print()
print(
    "Final point-in-time availability:"
)

print(
    OUT_FINAL
)

print()
print(
    "Audit:"
)

print(
    OUT_JSON
)

print()
print(
    "NO se calculó TTM ni ratios."
)