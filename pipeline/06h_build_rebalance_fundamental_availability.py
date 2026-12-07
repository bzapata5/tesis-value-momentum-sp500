"""
06h_build_rebalance_fundamental_availability.py

Etapa 06h — Calendario común de rebalanceo + selección point-in-time
de fundamentals disponibles.

METODOLOGIA
-----------
1) Todos los portfolios rebalancean en una fecha común trimestral.
2) Fecha objetivo = calendar quarter-end + 60 días calendario.
3) Fecha efectiva = primer trading day observado >= fecha objetivo.
4) Para cada RIC y cada fecha de rebalanceo se selecciona, INDEPENDIENTEMENTE,
   el último fundamental cuyo OriginalAnnouncementDate ya era público.
5) Si no hubo un nuevo reporte desde el rebalanceo anterior, se mantiene
   el último fundamental disponible (CARRY_FORWARD).
6) Si en el rebalanceo siguiente aparece nueva información, se actualiza
   normalmente. NO existe una regla persistente de "quedarse un quarter atrás".
7) La selección se hace por statement:
      INC -> Revenue / EBITDA / Net Income
      BAL -> Equity / Debt / Cash / Shares
      CAS -> CFO / FCF (y luego CapEx cuando esté disponible)
8) AnnouncementDate se considera utilizable para esta auditoría si:
      0 <= AnnouncementDate - PeriodEndDate <= 180 días
   Los casos fuera de ese rango quedan EXCLUIDOS de la selección automática
   y permanecen como excepciones para review.
9) NO se calcula TTM todavía.
10) NO se calculan ratios todavía.

IMPORTANTE
----------
El lag de 60 días define la FECHA COMÚN DE REBALANCEO.
NO significa "usar solo fundamentals con lag <= 60".
En cada rebalanceo usamos cualquier fundamental que ya hubiera sido anunciado
en esa fecha, aunque su lag original haya sido >60 días.

Ejemplo:
- Q1 anunciado 66 días después -> no entra en rebalanceo Q1+60.
- En el rebalanceo siguiente, si ya fue publicado y sigue siendo el último
  disponible, sí puede utilizarse.
- Si además ya se publicó un quarter aún más reciente antes de ese siguiente
  rebalanceo, se usa el más reciente. Cada fecha se resuelve desde cero.

NO requiere LSEG/Refinitiv abierto.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd


# =============================================================================
# 0. CONFIG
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

UNIVERSE_PATH = (
    DATA_ROOT
    / "Processed"
    / "Membership"
    / "research_universe_1995_2025.csv"
)

MARKET_PATH = (
    DATA_ROOT
    / "Processed"
    / "MarketData"
    / "daily_prices_observed.csv"
)

AUDIT_DIR = (
    DATA_ROOT
    / "Audit"
    / "Fundamentals"
)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

PROCESSED_DIR = (
    DATA_ROOT
    / "Processed"
    / "Fundamentals"
)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OUT_SCHEDULE = (
    PROCESSED_DIR
    / "rebalance_schedule_60d.csv"
)

OUT_SELECTION = (
    PROCESSED_DIR
    / "fundamental_availability_by_rebalance_long.csv"
)

OUT_REBALANCE_SUMMARY = (
    AUDIT_DIR
    / "06h_rebalance_availability_summary.csv"
)

OUT_RIC_SUMMARY = (
    AUDIT_DIR
    / "06h_rebalance_availability_by_ric.csv"
)

OUT_INVALID_ANN = (
    AUDIT_DIR
    / "06h_invalid_announcement_metadata.csv"
)

OUT_JSON = (
    AUDIT_DIR
    / "06h_rebalance_availability_audit.json"
)

RESEARCH_START = pd.Timestamp("1995-01-01")
RESEARCH_END = pd.Timestamp("2025-12-31")

REBALANCE_LAG_DAYS = 60

# Para esta etapa solo usamos AnnouncementDate temporalmente plausible.
VALID_ANN_MIN_LAG = 0
VALID_ANN_MAX_LAG = 180


# =============================================================================
# 1. HELPERS
# =============================================================================

def first_existing(columns, candidates) -> Optional[str]:
    cols = list(columns)

    for c in candidates:
        if c in cols:
            return c

    upper_map = {
        str(c).upper(): c
        for c in cols
    }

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


def build_rebalance_schedule(
    market_dates: pd.DatetimeIndex,
) -> pd.DataFrame:

    quarter_periods = pd.period_range(
        start="1995Q1",
        end="2025Q4",
        freq="Q-DEC",
    )

    rows = []

    for qp in quarter_periods:

        quarter_end = qp.end_time.normalize()

        target_date = (
            quarter_end
            + pd.Timedelta(
                days=REBALANCE_LAG_DAYS
            )
        )

        # Si el target ya cae fuera del período de investigación,
        # no existe un rebalanceo que podamos evaluar dentro de la muestra.
        if target_date > RESEARCH_END:
            continue

        candidates = market_dates[
            market_dates
            >= target_date
        ]

        candidates = candidates[
            candidates
            <= RESEARCH_END
        ]

        if len(candidates) == 0:
            continue

        rebalance_date = candidates[
            0
        ]

        rows.append(
            {
                "CalendarQuarter": str(
                    qp
                ),
                "QuarterEnd": quarter_end,
                "TargetDatePlus60": target_date,
                "RebalanceDate": rebalance_date,
                "TradingDayAdjustmentDays": int(
                    (
                        rebalance_date
                        - target_date
                    ).days
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# 2. LOAD INPUTS
# =============================================================================

for path in [
    FUND_PATH,
    UNIVERSE_PATH,
    MARKET_PATH,
]:
    if not path.exists():
        raise FileNotFoundError(
            f"No se encuentra:\n{path}"
        )


print(
    "=== 06H — REBALANCE AVAILABILITY ==="
)

print(
    "Cargando fundamentals..."
)

fund = pd.read_csv(
    FUND_PATH,
    low_memory=False,
)

print(
    "Fundamental rows:",
    len(
        fund
    ),
)


print(
    "Cargando research universe..."
)

univ = pd.read_csv(
    UNIVERSE_PATH,
    low_memory=False,
)


# Load only market-data date column.
market_header = pd.read_csv(
    MARKET_PATH,
    nrows=0,
)

market_date_col = first_existing(
    market_header.columns,
    [
        "Date",
        "DATE",
        "date",
    ],
)

if market_date_col is None:
    raise KeyError(
        "No encuentro columna Date en daily_prices_observed.csv."
    )

print(
    "Cargando calendario de trading desde market data..."
)

market_dates_raw = pd.read_csv(
    MARKET_PATH,
    usecols=[
        market_date_col,
    ],
    low_memory=False,
)

market_dates = parse_datetime_naive(
    market_dates_raw[
        market_date_col
    ]
).dropna()

market_dates = pd.DatetimeIndex(
    sorted(
        market_dates.unique()
    )
)

market_dates = market_dates[
    (
        market_dates
        >= RESEARCH_START
    )
    & (
        market_dates
        <= RESEARCH_END
    )
]


# =============================================================================
# 3. RESOLVE FUNDAMENTAL COLUMNS
# =============================================================================

ric_col = first_existing(
    fund.columns,
    [
        "_UniverseRIC",
        "RIC",
        "Instrument",
    ],
)

if ric_col is None:
    raise KeyError(
        "No encuentro _UniverseRIC / RIC / Instrument."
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


if period_end_col is None:
    raise KeyError(
        "No encuentro PeriodEndDate."
    )


for statement_type, col in ann_cols.items():
    if col is None:
        raise KeyError(
            f"No encuentro OriginalAnnouncementDate para {statement_type}."
        )


# =============================================================================
# 4. ELIGIBILITY
# =============================================================================

univ_ric_col = first_existing(
    univ.columns,
    [
        "RIC",
        "Instrument",
    ],
)

if univ_ric_col is None:
    raise KeyError(
        "No encuentro RIC/Instrument en research_universe."
    )


if "FirstEligibleDate" not in univ.columns:
    raise KeyError(
        "No encuentro FirstEligibleDate."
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

elig[
    "RIC"
] = (
    elig[
        "RIC"
    ]
    .astype(str)
    .str.strip()
)

elig[
    "FirstEligibleDate"
] = parse_datetime_naive(
    elig[
        "FirstEligibleDate"
    ]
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
# 5. NORMALIZE FUNDAMENTALS
# =============================================================================

fund[
    "_RIC"
] = (
    fund[
        ric_col
    ]
    .astype(str)
    .str.strip()
)


fund[
    "_PeriodEnd"
] = parse_datetime_naive(
    fund[
        period_end_col
    ]
)


for statement_type, col in ann_cols.items():

    fund[
        f"_Ann_{statement_type}"
    ] = parse_datetime_naive(
        fund[
            col
        ]
    )

    fund[
        f"_Lag_{statement_type}"
    ] = (
        fund[
            f"_Ann_{statement_type}"
        ]
        - fund[
            "_PeriodEnd"
        ]
    ).dt.days


# =============================================================================
# 6. BUILD COMMON REBALANCE SCHEDULE
# =============================================================================

schedule = build_rebalance_schedule(
    market_dates
)

schedule.to_csv(
    OUT_SCHEDULE,
    index=False,
)


print()
print(
    "Rebalance dates:",
    len(
        schedule
    ),
)

print(
    "First rebalance:",
    schedule[
        "RebalanceDate"
    ].min(),
)

print(
    "Last rebalance:",
    schedule[
        "RebalanceDate"
    ].max(),
)


# =============================================================================
# 7. INVALID ANNOUNCEMENT METADATA
# =============================================================================

invalid_parts = []


for statement_type in [
    "INC",
    "BAL",
    "CAS",
]:

    ann_col = (
        f"_Ann_{statement_type}"
    )

    lag_col = (
        f"_Lag_{statement_type}"
    )

    mask_missing_period = fund[
        "_PeriodEnd"
    ].isna()

    mask_missing_ann = fund[
        ann_col
    ].isna()

    mask_negative = fund[
        lag_col
    ] < VALID_ANN_MIN_LAG

    mask_too_long = fund[
        lag_col
    ] > VALID_ANN_MAX_LAG


    reason = pd.Series(
        pd.NA,
        index=fund.index,
        dtype="object",
    )

    reason.loc[
        mask_missing_period
    ] = "MISSING_PERIOD_END"

    reason.loc[
        (~mask_missing_period)
        & mask_missing_ann
    ] = "MISSING_ANNOUNCEMENT_DATE"

    reason.loc[
        (~mask_missing_period)
        & (~mask_missing_ann)
        & mask_negative
    ] = "NEGATIVE_ANNOUNCEMENT_LAG"

    reason.loc[
        (~mask_missing_period)
        & (~mask_missing_ann)
        & mask_too_long
    ] = "ANNOUNCEMENT_LAG_GT_180"


    mask_invalid = reason.notna()

    if mask_invalid.any():

        tmp_cols = [
            "_RIC",
            "_PeriodEnd",
            ann_col,
            lag_col,
        ]

        if fperiod_col is not None:
            tmp_cols.append(
                fperiod_col
            )

        tmp = fund.loc[
            mask_invalid,
            tmp_cols,
        ].copy()

        tmp = tmp.rename(
            columns={
                "_RIC": "RIC",
                "_PeriodEnd": "PeriodEndDate",
                ann_col: "AnnouncementDate",
                lag_col: "LagDays",
            }
        )

        tmp[
            "StatementType"
        ] = statement_type

        tmp[
            "InvalidReason"
        ] = reason.loc[
            mask_invalid
        ].values

        invalid_parts.append(
            tmp
        )


if invalid_parts:

    invalid_ann = pd.concat(
        invalid_parts,
        ignore_index=True,
        sort=False,
    )

else:

    invalid_ann = pd.DataFrame()


invalid_ann.to_csv(
    OUT_INVALID_ANN,
    index=False,
)


# =============================================================================
# 8. BUILD VALID STATEMENT HISTORIES
# =============================================================================
#
# One row per:
#     RIC + PeriodEndDate + StatementType
#
# If duplicate identical records exist, collapse them.
# If multiple plausible announcement dates exist for same RIC/PeriodEnd,
# choose the earliest plausible ORIGINAL announcement date for this audit.
# We record how often this occurs in the JSON.
# =============================================================================

histories = {}
multiple_valid_ann_groups = {}


for statement_type in [
    "INC",
    "BAL",
    "CAS",
]:

    ann_col = (
        f"_Ann_{statement_type}"
    )

    lag_col = (
        f"_Lag_{statement_type}"
    )

    valid_mask = (
        fund[
            "_PeriodEnd"
        ].notna()
        & fund[
            ann_col
        ].notna()
        & fund[
            lag_col
        ].between(
            VALID_ANN_MIN_LAG,
            VALID_ANN_MAX_LAG,
            inclusive="both",
        )
    )


    cols = [
        "_RIC",
        "_PeriodEnd",
        ann_col,
        lag_col,
    ]

    if fperiod_col is not None:
        cols.append(
            fperiod_col
        )


    h = fund.loc[
        valid_mask,
        cols,
    ].copy()


    h = h.drop_duplicates()


    ann_count = (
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


    multiple_valid_ann_groups[
        statement_type
    ] = int(
        (
            ann_count
            > 1
        ).sum()
    )


    # For one RIC + quarter, if multiple valid announcement timestamps remain,
    # use the earliest plausible original announcement.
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


    histories[
        statement_type
    ] = h


# =============================================================================
# 9. POINT-IN-TIME SELECTION AT EACH REBALANCE
# =============================================================================

selection_rows = []


all_rebalance_dates = (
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


for statement_type in [
    "INC",
    "BAL",
    "CAS",
]:

    print()
    print(
        f"Selecting latest available {statement_type}..."
    )

    h = histories[
        statement_type
    ]

    ann_col = (
        f"_Ann_{statement_type}"
    )

    lag_col = (
        f"_Lag_{statement_type}"
    )


    grouped_history = {
        ric: group.sort_values(
            ann_col
        ).reset_index(
            drop=True
        )
        for ric, group in h.groupby(
            "_RIC"
        )
    }


    for ric in all_rics:

        first_eligible = eligibility_map.get(
            ric
        )

        if first_eligible is None or pd.isna(
            first_eligible
        ):
            continue


        ric_rebalances = [
            d
            for d in all_rebalance_dates
            if d >= first_eligible
        ]

        if not ric_rebalances:
            continue


        rh = grouped_history.get(
            ric
        )


        previous_period_end = pd.NaT


        for rebalance_date in ric_rebalances:

            selected_period_end = pd.NaT
            selected_ann_date = pd.NaT
            selected_lag_days = pd.NA
            selected_fperiod = pd.NA


            if rh is not None and not rh.empty:

                available = rh.loc[
                    rh[
                        ann_col
                    ]
                    <= rebalance_date
                ]

                if not available.empty:

                    # Latest PUBLICLY AVAILABLE accounting period:
                    # prioritize most recent PeriodEndDate.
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

                    selected_period_end = selected[
                        "_PeriodEnd"
                    ]

                    selected_ann_date = selected[
                        ann_col
                    ]

                    selected_lag_days = selected[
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
                selected_period_end
            ):

                status = (
                    "NO_AVAILABLE_FUNDAMENTAL"
                )

            elif pd.isna(
                previous_period_end
            ):

                status = (
                    "FIRST_AVAILABLE"
                )

            elif (
                selected_period_end
                > previous_period_end
            ):

                status = (
                    "UPDATED"
                )

            elif (
                selected_period_end
                == previous_period_end
            ):

                status = (
                    "CARRY_FORWARD"
                )

            else:

                # Should not occur because selection is recomputed from all
                # publicly available history each rebalance.
                status = (
                    "SELECTED_PERIOD_MOVED_BACKWARD"
                )


            selection_rows.append(
                {
                    "RIC": ric,
                    "StatementType": statement_type,
                    "FirstEligibleDate": first_eligible,
                    "RebalanceDate": rebalance_date,
                    "SelectedFiscalPeriod": selected_fperiod,
                    "SelectedPeriodEnd": selected_period_end,
                    "SelectedAnnouncementDate": selected_ann_date,
                    "SelectedAnnouncementLagDays": selected_lag_days,
                    "SelectionStatus": status,
                    "AccountingAgeDaysAtRebalance": (
                        (
                            rebalance_date
                            - selected_period_end
                        ).days
                        if pd.notna(
                            selected_period_end
                        )
                        else pd.NA
                    ),
                    "DaysSinceAnnouncement": (
                        (
                            rebalance_date
                            - selected_ann_date
                        ).days
                        if pd.notna(
                            selected_ann_date
                        )
                        else pd.NA
                    ),
                }
            )


            if pd.notna(
                selected_period_end
            ):
                previous_period_end = (
                    selected_period_end
                )


selection = pd.DataFrame(
    selection_rows
)


selection.to_csv(
    OUT_SELECTION,
    index=False,
)


# =============================================================================
# 10. REBALANCE-LEVEL SUMMARY
# =============================================================================

rebalance_summary = (
    selection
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
        name="RICs"
    )
)


totals = (
    selection
    .groupby(
        [
            "RebalanceDate",
            "StatementType",
        ]
    )
    .size()
    .rename(
        "EligibleRICs"
    )
    .reset_index()
)


rebalance_summary = (
    rebalance_summary
    .merge(
        totals,
        on=[
            "RebalanceDate",
            "StatementType",
        ],
        how="left",
    )
)


rebalance_summary[
    "PctOfEligibleRICs"
] = (
    rebalance_summary[
        "RICs"
    ]
    / rebalance_summary[
        "EligibleRICs"
    ]
    * 100
)


rebalance_summary = rebalance_summary.sort_values(
    [
        "RebalanceDate",
        "StatementType",
        "SelectionStatus",
    ]
)


rebalance_summary.to_csv(
    OUT_REBALANCE_SUMMARY,
    index=False,
)


# =============================================================================
# 11. RIC-LEVEL SUMMARY
# =============================================================================

ric_summary = (
    selection
    .groupby(
        [
            "RIC",
            "StatementType",
        ]
    )
    .agg(
        Rebalances=(
            "RebalanceDate",
            "size",
        ),
        FirstRebalance=(
            "RebalanceDate",
            "min",
        ),
        LastRebalance=(
            "RebalanceDate",
            "max",
        ),
        FirstSelectedPeriodEnd=(
            "SelectedPeriodEnd",
            "min",
        ),
        LastSelectedPeriodEnd=(
            "SelectedPeriodEnd",
            "max",
        ),
        MedianAccountingAgeDays=(
            "AccountingAgeDaysAtRebalance",
            "median",
        ),
        MaxAccountingAgeDays=(
            "AccountingAgeDaysAtRebalance",
            "max",
        ),
    )
    .reset_index()
)


status_counts = (
    selection
    .groupby(
        [
            "RIC",
            "StatementType",
            "SelectionStatus",
        ]
    )
    .size()
    .unstack(
        fill_value=0
    )
    .reset_index()
)


ric_summary = ric_summary.merge(
    status_counts,
    on=[
        "RIC",
        "StatementType",
    ],
    how="left",
)


ric_summary.to_csv(
    OUT_RIC_SUMMARY,
    index=False,
)


# =============================================================================
# 12. AUDIT JSON
# =============================================================================

status_all = (
    selection[
        "SelectionStatus"
    ]
    .value_counts(
        dropna=False
    )
    .to_dict()
)


statement_status = {}

for statement_type in [
    "INC",
    "BAL",
    "CAS",
]:

    sub = selection.loc[
        selection[
            "StatementType"
        ]
        == statement_type
    ]

    statement_status[
        statement_type
    ] = {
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
        "rebalance_frequency": "Quarterly",
        "common_rebalance_target": "Calendar quarter-end + 60 calendar days",
        "trading_day_adjustment": "First observed trading day >= target date",
        "fundamental_selection": (
            "At each rebalance and for each RIC independently, select the "
            "most recent accounting period whose valid OriginalAnnouncementDate "
            "is <= RebalanceDate."
        ),
        "carry_forward_rule": (
            "If no newer accounting period is public at a rebalance, retain "
            "the latest previously available accounting period. At the next "
            "rebalance the selection is recomputed from scratch."
        ),
        "valid_announcement_lag_days": [
            VALID_ANN_MIN_LAG,
            VALID_ANN_MAX_LAG,
        ],
        "invalid_announcement_fallback": None,
        "ttm_calculated": False,
        "ratios_calculated": False,
    },

    "schedule": {
        "n_rebalances": int(
            len(
                schedule
            )
        ),
        "first_rebalance": (
            schedule[
                "RebalanceDate"
            ].min()
            if not schedule.empty
            else None
        ),
        "last_rebalance": (
            schedule[
                "RebalanceDate"
            ].max()
            if not schedule.empty
            else None
        ),
        "max_trading_day_adjustment_days": int(
            schedule[
                "TradingDayAdjustmentDays"
            ].max()
            if not schedule.empty
            else 0
        ),
    },

    "selection": {
        "rows": int(
            len(
                selection
            )
        ),
        "rics": int(
            selection[
                "RIC"
            ].nunique()
            if not selection.empty
            else 0
        ),
        "status_counts_all": {
            str(k): int(v)
            for k, v in status_all.items()
        },
        "status_counts_by_statement": (
            statement_status
        ),
    },

    "invalid_metadata": {
        "rows_statement_level": int(
            len(
                invalid_ann
            )
        ),
        "rics": int(
            invalid_ann[
                "RIC"
            ].nunique()
            if not invalid_ann.empty
            else 0
        ),
        "reason_counts": (
            {
                str(k): int(v)
                for k, v in (
                    invalid_ann[
                        "InvalidReason"
                    ]
                    .value_counts(
                        dropna=False
                    )
                    .to_dict()
                    .items()
                )
            }
            if not invalid_ann.empty
            else {}
        ),
    },

    "multiple_valid_announcement_dates_same_ric_period": (
        multiple_valid_ann_groups
    ),

    "important_note": (
        "A company can be CARRY_FORWARD in one rebalance and UPDATED in the "
        "next. The algorithm does not permanently impose a one-quarter lag."
    ),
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
# 13. TERMINAL SUMMARY
# =============================================================================

print()
print(
    "=== SELECTION STATUS ==="
)

for statement_type in [
    "INC",
    "BAL",
    "CAS",
]:

    sub = selection.loc[
        selection[
            "StatementType"
        ]
        == statement_type
    ]

    print()
    print(
        statement_type
    )

    print(
        sub[
            "SelectionStatus"
        ]
        .value_counts(
            dropna=False
        )
        .to_string()
    )


print()
print(
    "=== INVALID ANNOUNCEMENT METADATA ==="
)

if not invalid_ann.empty:

    print(
        invalid_ann[
            "InvalidReason"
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
    "Multiple valid announcement dates for same RIC-period:"
)

for statement_type, n in multiple_valid_ann_groups.items():
    print(
        f"{statement_type}: {n}"
    )


print()
print(
    "Schedule:"
)

print(
    OUT_SCHEDULE
)

print()
print(
    "Point-in-time selection:"
)

print(
    OUT_SELECTION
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