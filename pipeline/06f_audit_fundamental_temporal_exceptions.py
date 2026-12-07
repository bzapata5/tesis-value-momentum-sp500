"""
06f_audit_fundamental_temporal_exceptions.py

Etapa 06f — Auditoría LOCAL de excepciones temporales en fundamentals.

OBJETIVO
--------
Profundizar la auditoría 06e y responder:

1) ¿Cuántas anomalías hay de cada tipo?
2) ¿Qué RICs explican los PeriodEnd faltantes?
3) ¿Cómo se distribuyen los lags AnnouncementDate - PeriodEndDate?
4) ¿Qué RICs explican los outliers >180 / >365 días?
5) ¿Cambian los lags por década?
6) ¿Los duplicados RIC + FiscalPeriod son idénticos o conflictivos?

NO requiere LSEG/Refinitiv abierto.
NO hace llamadas externas.
NO modifica Raw.
NO modifica el consolidado principal.
NO elimina duplicados.
NO corrige outliers.
NO define lag.
NO calcula TTM.
NO calcula ratios.

INPUT
-----
Data/SP500/Processed/Fundamentals/value_fundamentals_quarterly_raw.csv

OUTPUTS
-------
Data/SP500/Audit/Fundamentals/

06f_anomaly_counts.csv
06f_missing_periodend_by_ric.csv
06f_lag_buckets.csv
06f_lag_buckets_by_statement.csv
06f_lag_by_decade.csv
06f_lag_outliers_detail.csv
06f_lag_outliers_by_ric.csv
06f_duplicate_groups_summary.csv
06f_duplicate_groups_detail.csv
06f_duplicate_conflicts.csv
06f_temporal_exception_report.json
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd


# =============================================================================
# 0. PATHS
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

AUDIT_DIR = (
    DATA_ROOT
    / "Audit"
    / "Fundamentals"
)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

OUT_ANOMALY_COUNTS = AUDIT_DIR / "06f_anomaly_counts.csv"
OUT_MISSING_PERIOD = AUDIT_DIR / "06f_missing_periodend_by_ric.csv"
OUT_LAG_BUCKETS = AUDIT_DIR / "06f_lag_buckets.csv"
OUT_LAG_BUCKETS_ST = AUDIT_DIR / "06f_lag_buckets_by_statement.csv"
OUT_LAG_DECADE = AUDIT_DIR / "06f_lag_by_decade.csv"
OUT_LAG_OUTLIERS_DETAIL = AUDIT_DIR / "06f_lag_outliers_detail.csv"
OUT_LAG_OUTLIERS_RIC = AUDIT_DIR / "06f_lag_outliers_by_ric.csv"
OUT_DUP_SUMMARY = AUDIT_DIR / "06f_duplicate_groups_summary.csv"
OUT_DUP_DETAIL = AUDIT_DIR / "06f_duplicate_groups_detail.csv"
OUT_DUP_CONFLICTS = AUDIT_DIR / "06f_duplicate_conflicts.csv"
OUT_JSON = AUDIT_DIR / "06f_temporal_exception_report.json"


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
        upper = str(c).upper()
        if all(token.upper() in upper for token in tokens):
            return c
    return None


def parse_datetime_naive(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(
        series,
        errors="coerce",
        utc=True,
    )
    return parsed.dt.tz_convert(None)


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series,
        errors="coerce",
    )


def values_equal_with_na(a, b) -> bool:
    """
    True si dos valores son iguales considerando NaN == NaN.
    """
    if pd.isna(a) and pd.isna(b):
        return True
    return a == b


def lag_bucket(x):
    if pd.isna(x):
        return None
    if x < 0:
        return "<0"
    if x <= 30:
        return "0-30"
    if x <= 45:
        return "31-45"
    if x <= 60:
        return "46-60"
    if x <= 90:
        return "61-90"
    if x <= 180:
        return "91-180"
    if x <= 365:
        return "181-365"
    return ">365"


# =============================================================================
# 2. LOAD
# =============================================================================

if not FUND_PATH.exists():
    raise FileNotFoundError(
        f"No se encuentra:\n{FUND_PATH}"
    )

fund = pd.read_csv(
    FUND_PATH,
    low_memory=False,
)

print("=== 06F TEMPORAL EXCEPTIONS AUDIT ===")
print("Rows:", len(fund))
print("Columns:", len(fund.columns))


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

# Fundamental fields useful for duplicate comparison.
candidate_data_cols = {
    "Revenue": (
        first_existing(
            fund.columns,
            [
                "TR.F.TOTREVENUE",
                "TR.F.TotRevenue",
            ],
        )
        or contains_col(
            fund.columns,
            "TOTREVENUE",
        )
    ),
    "EBITDA": (
        first_existing(
            fund.columns,
            [
                "TR.F.EBITDA",
            ],
        )
        or contains_col(
            fund.columns,
            "EBITDA",
        )
    ),
    "NetIncome": (
        first_existing(
            fund.columns,
            [
                "TR.F.INCBEFDISCOPSEXORDITEMS",
                "TR.F.IncBefDiscOpsExordItems",
            ],
        )
        or contains_col(
            fund.columns,
            "INCBEFDISCOPSEXORDITEMS",
        )
    ),
    "CommonEquity": (
        first_existing(
            fund.columns,
            [
                "TR.F.COMEQTOT",
                "TR.F.ComEqTot",
            ],
        )
        or contains_col(
            fund.columns,
            "COMEQTOT",
        )
    ),
    "TotalDebt": (
        first_existing(
            fund.columns,
            [
                "TR.F.DEBTTOT",
                "TR.F.DebtTot",
            ],
        )
        or contains_col(
            fund.columns,
            "DEBTTOT",
        )
    ),
    "CashSTInvestments": (
        first_existing(
            fund.columns,
            [
                "TR.F.CASHSTINVSTTOT",
                "TR.F.CashSTInvstTot",
            ],
        )
        or contains_col(
            fund.columns,
            "CASHSTINVSTTOT",
        )
    ),
    "CFO": (
        first_existing(
            fund.columns,
            [
                "TR.F.NETCASHFLOWOP",
                "TR.F.NetCashFlowOp",
            ],
        )
        or contains_col(
            fund.columns,
            "NETCASHFLOWOP",
        )
    ),
    "VendorFCF": (
        first_existing(
            fund.columns,
            [
                "TR.F.LEVEREDFOCF",
                "TR.F.LeveredFOCF",
            ],
        )
        or contains_col(
            fund.columns,
            "LEVEREDFOCF",
        )
    ),
    "Shares": (
        first_existing(
            fund.columns,
            [
                "TR.F.COMSHROUTSTOT",
                "TR.F.ComShrOutsTot",
            ],
        )
        or contains_col(
            fund.columns,
            "COMSHROUTSTOT",
        )
    ),
}

compare_cols = []

for col in [
    period_end_col,
    fperiod_col,
    ann_cols["INC"],
    ann_cols["BAL"],
    ann_cols["CAS"],
    *candidate_data_cols.values(),
]:
    if col is not None and col not in compare_cols:
        compare_cols.append(col)


print()
print("Resolved:")
print("RIC:", ric_col)
print("PeriodEnd:", period_end_col)
print("FiscalPeriod:", fperiod_col)
print("Announcement INC:", ann_cols["INC"])
print("Announcement BAL:", ann_cols["BAL"])
print("Announcement CAS:", ann_cols["CAS"])


# =============================================================================
# 4. NORMALIZE DATES
# =============================================================================

fund["_RIC"] = (
    fund[ric_col]
    .astype(str)
    .str.strip()
)

if period_end_col is not None:
    fund["_PeriodEnd"] = parse_datetime_naive(
        fund[period_end_col]
    )
else:
    fund["_PeriodEnd"] = pd.NaT

for statement_type, col in ann_cols.items():

    if col is not None:
        fund[f"_Ann_{statement_type}"] = parse_datetime_naive(
            fund[col]
        )
    else:
        fund[f"_Ann_{statement_type}"] = pd.NaT

    fund[f"_Lag_{statement_type}"] = (
        fund[f"_Ann_{statement_type}"]
        - fund["_PeriodEnd"]
    ).dt.days


# =============================================================================
# 5. ANOMALY COUNTS
# =============================================================================

anomaly_counts = []

missing_period_n = int(
    fund["_PeriodEnd"].isna().sum()
)

anomaly_counts.append(
    {
        "Issue": "MISSING_PERIOD_END",
        "Rows": missing_period_n,
        "RICs": int(
            fund.loc[
                fund["_PeriodEnd"].isna(),
                "_RIC",
            ].nunique()
        ),
    }
)

for statement_type in [
    "INC",
    "BAL",
    "CAS",
]:

    mask = (
        fund[f"_Ann_{statement_type}"].notna()
        & fund["_PeriodEnd"].notna()
        & (
            fund[f"_Ann_{statement_type}"]
            < fund["_PeriodEnd"]
        )
    )

    anomaly_counts.append(
        {
            "Issue": f"ANN_{statement_type}_BEFORE_PERIOD_END",
            "Rows": int(
                mask.sum()
            ),
            "RICs": int(
                fund.loc[
                    mask,
                    "_RIC",
                ].nunique()
            ),
        }
    )

anomaly_counts_df = pd.DataFrame(
    anomaly_counts
)

anomaly_counts_df.to_csv(
    OUT_ANOMALY_COUNTS,
    index=False,
)


# =============================================================================
# 6. MISSING PERIOD END BY RIC
# =============================================================================

missing_period = fund.loc[
    fund["_PeriodEnd"].isna()
].copy()

if not missing_period.empty:

    missing_period_by_ric = (
        missing_period
        .groupby("_RIC")
        .size()
        .reset_index(
            name="MissingPeriodEndRows"
        )
        .sort_values(
            [
                "MissingPeriodEndRows",
                "_RIC",
            ],
            ascending=[
                False,
                True,
            ],
        )
    )

else:

    missing_period_by_ric = pd.DataFrame(
        columns=[
            "_RIC",
            "MissingPeriodEndRows",
        ]
    )

missing_period_by_ric.to_csv(
    OUT_MISSING_PERIOD,
    index=False,
)


# =============================================================================
# 7. LAG LONG FORMAT
# =============================================================================

lag_parts = []

for statement_type in [
    "INC",
    "BAL",
    "CAS",
]:

    tmp = fund.loc[
        fund[f"_Lag_{statement_type}"].notna(),
        [
            "_RIC",
            "_PeriodEnd",
            f"_Ann_{statement_type}",
            f"_Lag_{statement_type}",
        ],
    ].copy()

    tmp.columns = [
        "RIC",
        "PeriodEndDate",
        "AnnouncementDate",
        "LagDays",
    ]

    tmp[
        "StatementType"
    ] = statement_type

    tmp[
        "LagBucket"
    ] = tmp[
        "LagDays"
    ].apply(
        lag_bucket
    )

    tmp[
        "PeriodYear"
    ] = pd.to_datetime(
        tmp[
            "PeriodEndDate"
        ],
        errors="coerce",
    ).dt.year

    tmp[
        "Decade"
    ] = (
        (
            tmp[
                "PeriodYear"
            ]
            // 10
        )
        * 10
    ).astype(
        "Int64"
    )

    lag_parts.append(
        tmp
    )


lag_df = pd.concat(
    lag_parts,
    ignore_index=True,
)


# =============================================================================
# 8. LAG BUCKETS
# =============================================================================

bucket_order = [
    "<0",
    "0-30",
    "31-45",
    "46-60",
    "61-90",
    "91-180",
    "181-365",
    ">365",
]

lag_bucket_counts = (
    lag_df
    .groupby(
        "LagBucket",
        dropna=False,
    )
    .size()
    .reindex(
        bucket_order,
        fill_value=0,
    )
    .reset_index(
        name="Rows"
    )
)

lag_bucket_counts[
    "Pct"
] = (
    lag_bucket_counts[
        "Rows"
    ]
    / len(
        lag_df
    )
    * 100
)

lag_bucket_counts.to_csv(
    OUT_LAG_BUCKETS,
    index=False,
)


lag_bucket_by_statement = (
    lag_df
    .groupby(
        [
            "StatementType",
            "LagBucket",
        ],
        dropna=False,
    )
    .size()
    .reset_index(
        name="Rows"
    )
)

statement_totals = (
    lag_df
    .groupby(
        "StatementType"
    )
    .size()
    .rename(
        "StatementTotal"
    )
)

lag_bucket_by_statement = (
    lag_bucket_by_statement
    .merge(
        statement_totals,
        on="StatementType",
        how="left",
    )
)

lag_bucket_by_statement[
    "PctWithinStatement"
] = (
    lag_bucket_by_statement[
        "Rows"
    ]
    / lag_bucket_by_statement[
        "StatementTotal"
    ]
    * 100
)

lag_bucket_by_statement[
    "LagBucket"
] = pd.Categorical(
    lag_bucket_by_statement[
        "LagBucket"
    ],
    categories=bucket_order,
    ordered=True,
)

lag_bucket_by_statement = (
    lag_bucket_by_statement
    .sort_values(
        [
            "StatementType",
            "LagBucket",
        ]
    )
)

lag_bucket_by_statement.to_csv(
    OUT_LAG_BUCKETS_ST,
    index=False,
)


# =============================================================================
# 9. LAG BY DECADE
# =============================================================================

valid_decade = lag_df.dropna(
    subset=[
        "Decade",
        "LagDays",
    ]
).copy()

if not valid_decade.empty:

    lag_by_decade_base = (
        valid_decade
        .groupby(
            [
                "StatementType",
                "Decade",
            ]
        )[
            "LagDays"
        ]
        .agg(
            N="count",
            Mean="mean",
            Median="median",
            Min="min",
            Max="max",
        )
        .reset_index()
    )

    lag_by_decade_q = (
        valid_decade
        .groupby(
            [
                "StatementType",
                "Decade",
            ]
        )[
            "LagDays"
        ]
        .quantile(
            [
                0.75,
                0.90,
                0.95,
                0.99,
            ]
        )
        .unstack()
        .reset_index()
        .rename(
            columns={
                0.75: "P75",
                0.90: "P90",
                0.95: "P95",
                0.99: "P99",
            }
        )
    )

    lag_by_decade = (
        lag_by_decade_base
        .merge(
            lag_by_decade_q,
            on=[
                "StatementType",
                "Decade",
            ],
            how="left",
        )
        .sort_values(
            [
                "StatementType",
                "Decade",
            ]
        )
    )

else:

    lag_by_decade = pd.DataFrame()

lag_by_decade.to_csv(
    OUT_LAG_DECADE,
    index=False,
)


# =============================================================================
# 10. LAG OUTLIERS
# =============================================================================

lag_outliers = lag_df.loc[
    (
        lag_df[
            "LagDays"
        ]
        < 0
    )
    |
    (
        lag_df[
            "LagDays"
        ]
        > 180
    )
].copy()

lag_outliers = lag_outliers.sort_values(
    [
        "LagDays",
        "RIC",
    ],
    ascending=[
        False,
        True,
    ],
)

lag_outliers.to_csv(
    OUT_LAG_OUTLIERS_DETAIL,
    index=False,
)


if not lag_outliers.empty:

    lag_outliers_by_ric = (
        lag_outliers
        .groupby(
            "RIC"
        )
        .agg(
            OutlierRows=(
                "LagDays",
                "size",
            ),
            MinLagDays=(
                "LagDays",
                "min",
            ),
            MaxLagDays=(
                "LagDays",
                "max",
            ),
            MeanLagDays=(
                "LagDays",
                "mean",
            ),
        )
        .reset_index()
        .sort_values(
            [
                "OutlierRows",
                "MaxLagDays",
            ],
            ascending=[
                False,
                False,
            ],
        )
    )

else:

    lag_outliers_by_ric = pd.DataFrame(
        columns=[
            "RIC",
            "OutlierRows",
            "MinLagDays",
            "MaxLagDays",
            "MeanLagDays",
        ]
    )

lag_outliers_by_ric.to_csv(
    OUT_LAG_OUTLIERS_RIC,
    index=False,
)


# =============================================================================
# 11. DUPLICATE GROUPS
# =============================================================================

if fperiod_col is not None:

    duplicate_key = [
        "_RIC",
        fperiod_col,
    ]

else:

    duplicate_key = [
        "_RIC",
        "_PeriodEnd",
    ]


dup_mask = fund.duplicated(
    subset=duplicate_key,
    keep=False,
)

duplicates = fund.loc[
    dup_mask
].copy()

duplicates.to_csv(
    OUT_DUP_DETAIL,
    index=False,
)


dup_summary_rows = []
conflict_rows = []


if not duplicates.empty:

    for key_values, group in duplicates.groupby(
        duplicate_key,
        dropna=False,
        sort=True,
    ):

        if not isinstance(
            key_values,
            tuple,
        ):
            key_values = (
                key_values,
            )

        row = {
            duplicate_key[i]: key_values[i]
            for i in range(
                len(
                    duplicate_key
                )
            )
        }

        row[
            "RowsInGroup"
        ] = int(
            len(
                group
            )
        )

        conflict_columns = []

        for col in compare_cols:

            if col not in group.columns:
                continue

            values = group[
                col
            ]

            # nunique(dropna=False) no funciona igual en todas las
            # combinaciones de dtype, por eso normalizamos con repr.
            normalized = values.apply(
                lambda x: (
                    "<NA>"
                    if pd.isna(
                        x
                    )
                    else repr(
                        x
                    )
                )
            )

            if normalized.nunique(
                dropna=False
            ) > 1:

                conflict_columns.append(
                    col
                )

        row[
            "ConflictColumnCount"
        ] = len(
            conflict_columns
        )

        row[
            "ConflictColumns"
        ] = " | ".join(
            conflict_columns
        )

        row[
            "Classification"
        ] = (
            "IDENTICAL_DUPLICATE"
            if len(
                conflict_columns
            )
            == 0
            else "CONFLICTING_DUPLICATE"
        )

        dup_summary_rows.append(
            row
        )

        if conflict_columns:

            tmp = group[
                [
                    c
                    for c in (
                        duplicate_key
                        + conflict_columns
                    )
                    if c in group.columns
                ]
            ].copy()

            tmp[
                "_ConflictColumns"
            ] = " | ".join(
                conflict_columns
            )

            conflict_rows.append(
                tmp
            )


dup_summary = pd.DataFrame(
    dup_summary_rows
)

dup_summary.to_csv(
    OUT_DUP_SUMMARY,
    index=False,
)


if conflict_rows:

    duplicate_conflicts = pd.concat(
        conflict_rows,
        ignore_index=True,
        sort=False,
    )

else:

    duplicate_conflicts = pd.DataFrame()

duplicate_conflicts.to_csv(
    OUT_DUP_CONFLICTS,
    index=False,
)


# =============================================================================
# 12. JSON REPORT
# =============================================================================

anomaly_dict = {
    row[
        "Issue"
    ]: {
        "rows": int(
            row[
                "Rows"
            ]
        ),
        "rics": int(
            row[
                "RICs"
            ]
        ),
    }
    for _, row in anomaly_counts_df.iterrows()
}


lag_bucket_dict = {
    str(
        row[
            "LagBucket"
        ]
    ): {
        "rows": int(
            row[
                "Rows"
            ]
        ),
        "pct": float(
            row[
                "Pct"
            ]
        ),
    }
    for _, row in lag_bucket_counts.iterrows()
}


duplicate_class_counts = (
    dup_summary[
        "Classification"
    ]
    .value_counts(
        dropna=False
    )
    .to_dict()
    if not dup_summary.empty
    else {}
)


report = {
    "generated_at": datetime.now().isoformat(),

    "input": {
        "path": str(
            FUND_PATH
        ),
        "rows": int(
            len(
                fund
            )
        ),
        "rics": int(
            fund[
                "_RIC"
            ].nunique()
        ),
    },

    "resolved_columns": {
        "ric": ric_col,
        "period_end": period_end_col,
        "fiscal_period": fperiod_col,
        "announcement_inc": ann_cols[
            "INC"
        ],
        "announcement_bal": ann_cols[
            "BAL"
        ],
        "announcement_cas": ann_cols[
            "CAS"
        ],
    },

    "anomalies": anomaly_dict,

    "lag_buckets_all_statements": (
        lag_bucket_dict
    ),

    "lag_outliers": {
        "definition": (
            "LagDays < 0 OR LagDays > 180"
        ),
        "rows": int(
            len(
                lag_outliers
            )
        ),
        "rics": int(
            lag_outliers[
                "RIC"
            ].nunique()
            if not lag_outliers.empty
            else 0
        ),
        "rows_gt_365": int(
            (
                lag_outliers[
                    "LagDays"
                ]
                > 365
            ).sum()
            if not lag_outliers.empty
            else 0
        ),
        "max_lag_days": (
            float(
                lag_outliers[
                    "LagDays"
                ].max()
            )
            if not lag_outliers.empty
            else None
        ),
    },

    "duplicates": {
        "duplicate_rows": int(
            dup_mask.sum()
        ),
        "duplicate_groups": int(
            len(
                dup_summary
            )
        ),
        "classification_counts": {
            str(
                k
            ): int(
                v
            )
            for k, v in duplicate_class_counts.items()
        },
    },

    "methodological_status": {
        "lag_rule_selected": False,
        "outliers_removed": False,
        "duplicates_removed": False,
        "ttm_calculated": False,
        "ratios_calculated": False,
    },

    "notes": [
        (
            "This script is diagnostic only. "
            "No observations are deleted or altered."
        ),
        (
            "Duplicate classification compares the temporal and "
            "fundamental columns available in the current dataset."
        ),
        (
            "A conflicting duplicate is not automatically an error; "
            "it may represent revisions/restatements and requires review."
        ),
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
# 13. TERMINAL SUMMARY
# =============================================================================

print()
print("=== ANOMALY COUNTS ===")

for _, row in anomaly_counts_df.iterrows():
    print(
        f"{row['Issue']}: "
        f"{int(row['Rows'])} rows | "
        f"{int(row['RICs'])} RICs"
    )


print()
print("=== LAG BUCKETS — ALL STATEMENTS ===")

for _, row in lag_bucket_counts.iterrows():
    print(
        f"{row['LagBucket']}: "
        f"{int(row['Rows'])} | "
        f"{row['Pct']:.2f}%"
    )


print()
print("=== LAG OUTLIERS ===")

print(
    "Rows <0 or >180:",
    len(
        lag_outliers
    ),
)

print(
    "RICs involved:",
    (
        lag_outliers[
            "RIC"
        ].nunique()
        if not lag_outliers.empty
        else 0
    ),
)

print(
    "Rows >365:",
    (
        int(
            (
                lag_outliers[
                    "LagDays"
                ]
                > 365
            ).sum()
        )
        if not lag_outliers.empty
        else 0
    ),
)


print()
print("=== DUPLICATES ===")

print(
    "Duplicate rows:",
    int(
        dup_mask.sum()
    ),
)

print(
    "Duplicate groups:",
    len(
        dup_summary
    ),
)

if not dup_summary.empty:

    print(
        dup_summary[
            "Classification"
        ].value_counts(
            dropna=False
        ).to_string()
    )


print()
print("Outputs:")
print(OUT_JSON)

print()
print(
    "NO se modificó ninguna observación."
)