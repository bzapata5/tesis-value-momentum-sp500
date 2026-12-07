from pathlib import Path

import pandas as pd


# ============================================================
# 0. CONFIGURACION
# ============================================================

import sys  # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import DATA_ROOT  # noqa: E402  ruta de datos centralizada (ver config.py)

DATA = DATA_ROOT

PRICES_FILE = (
    DATA
    / "Processed"
    / "MarketData"
    / "daily_prices_raw.csv"
)

MASTER_FILE = (
    DATA
    / "Processed"
    / "SecurityMaster"
    / "security_master.csv"
)

UNIVERSE_FILE = (
    DATA
    / "Processed"
    / "Membership"
    / "research_universe_1995_2025.csv"
)

PROCESSED_MARKET_DIR = (
    DATA
    / "Processed"
    / "MarketData"
)

PROCESSED_MASTER_DIR = (
    DATA
    / "Processed"
    / "SecurityMaster"
)

AUDIT_MARKET_DIR = (
    DATA
    / "Audit"
    / "MarketData"
)


for directory in [
    PROCESSED_MARKET_DIR,
    PROCESSED_MASTER_DIR,
    AUDIT_MARKET_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# 1. CARGAR
# ============================================================

print("Cargando precios...")

prices = pd.read_csv(
    PRICES_FILE,
    parse_dates=["Date"],
)

master = pd.read_csv(
    MASTER_FILE
)

universe = pd.read_csv(
    UNIVERSE_FILE
)


# ============================================================
# 2. LIMPIAR SOLAMENTE FILAS OHLCV COMPLETAMENTE VACIAS
# ============================================================

MARKET_FIELDS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]

all_empty = (
    prices[MARKET_FIELDS]
    .isna()
    .all(axis=1)
)

prices_clean = (
    prices.loc[~all_empty]
    .copy()
)

prices_clean = (
    prices_clean
    .sort_values(
        [
            "RIC",
            "Date",
        ]
    )
    .reset_index(drop=True)
)


print()
print("=== LIMPIEZA ===")

print(
    "Filas originales:",
    len(prices),
)

print(
    "Filas totalmente vacias eliminadas:",
    int(all_empty.sum()),
)

print(
    "Filas conservadas:",
    len(prices_clean),
)


# ============================================================
# 3. GUARDAR PROCESSED REAL
# ============================================================

clean_path = (
    PROCESSED_MARKET_DIR
    / "daily_prices_observed.csv"
)

prices_clean.to_csv(
    clean_path,
    index=False,
)

print(
    "Guardado:",
    clean_path,
)


# ============================================================
# 4. COBERTURA REAL
# ============================================================

valid_close = prices_clean[
    prices_clean["Close"].notna()
].copy()

coverage = (
    valid_close
    .groupby("RIC")
    .agg(
        FirstValidClose=("Date", "min"),
        LastValidClose=("Date", "max"),
        NumValidClose=("Close", "count"),
    )
    .reset_index()
)


all_rics = set(
    master["RIC"]
    .dropna()
    .astype(str)
)

rics_with_close = set(
    valid_close["RIC"]
    .dropna()
    .astype(str)
)

rics_without_close = sorted(
    all_rics
    - rics_with_close
)


# ============================================================
# 5. ALIAS CANDIDATOS POR MISMO ISIN
# ============================================================

alias_rows = []

for ric in rics_without_close:

    source_row = master[
        master["RIC"] == ric
    ]

    if source_row.empty:
        continue

    source_row = source_row.iloc[0]

    isin = source_row.get("ISIN")

    if pd.isna(isin):
        continue

    alternatives = master[
        (master["ISIN"] == isin)
        &
        (master["RIC"] != ric)
    ]

    for _, alt in alternatives.iterrows():

        alt_ric = alt["RIC"]

        alt_coverage = coverage[
            coverage["RIC"] == alt_ric
        ]

        if alt_coverage.empty:

            first_close = None
            last_close = None
            n_close = 0

        else:

            alt_cov_row = (
                alt_coverage.iloc[0]
            )

            first_close = alt_cov_row[
                "FirstValidClose"
            ]

            last_close = alt_cov_row[
                "LastValidClose"
            ]

            n_close = int(
                alt_cov_row[
                    "NumValidClose"
                ]
            )

        alias_rows.append(
            {
                "MissingPriceRIC": ric,
                "Name": source_row.get("Name"),
                "ISIN": isin,
                "AlternativeRIC": alt_ric,
                "AlternativeName": alt.get("Name"),
                "FirstValidClose": first_close,
                "LastValidClose": last_close,
                "NumValidClose": n_close,
                "MappingReason": "SAME_ISIN",
                "MappingStatus": "CANDIDATE_NOT_YET_APPLIED",
            }
        )


aliases = pd.DataFrame(
    alias_rows
)

alias_path = (
    PROCESSED_MASTER_DIR
    / "price_ric_alias_candidates.csv"
)

aliases.to_csv(
    alias_path,
    index=False,
)


# ============================================================
# 6. UNRESOLVED SIN ALTERNATIVA POR ISIN
# ============================================================

resolved_candidate_rics = set(
    aliases[
        "MissingPriceRIC"
    ]
) if not aliases.empty else set()


unresolved_rics = [
    ric
    for ric in rics_without_close
    if ric not in resolved_candidate_rics
]


unresolved = master[
    master["RIC"].isin(
        unresolved_rics
    )
].copy()


membership_cols = [
    "RIC",
    "WasMemberAtResearchStart",
    "FirstEffectiveSP500EntryInSample",
    "FirstEligibleDate",
    "JoinCountResearch",
    "LeaveCountResearch",
]

unresolved = unresolved.merge(
    universe[
        membership_cols
    ],
    on="RIC",
    how="left",
)


unresolved[
    "PriceResolutionStatus"
] = "UNRESOLVED_NO_CLOSE_NO_SAME_ISIN_ALIAS"


unresolved_path = (
    AUDIT_MARKET_DIR
    / "unresolved_price_rics.csv"
)

unresolved.to_csv(
    unresolved_path,
    index=False,
)


# ============================================================
# 7. SERIE SOSPECHOSA CYR
# ============================================================

CYR = "CYR.N^G96"

cyr = (
    valid_close[
        valid_close["RIC"] == CYR
    ]
    .sort_values("Date")
    .copy()
)

if not cyr.empty:

    cyr["PreviousDate"] = (
        cyr["Date"]
        .shift(1)
    )

    cyr["GapDays"] = (
        cyr["Date"]
        - cyr["PreviousDate"]
    ).dt.days

    cyr_suspicious = cyr[
        cyr["GapDays"] > 365
    ].copy()

else:

    cyr_suspicious = (
        pd.DataFrame()
    )


cyr_path = (
    AUDIT_MARKET_DIR
    / "suspicious_price_series_CYR.csv"
)

cyr_suspicious.to_csv(
    cyr_path,
    index=False,
)


# ============================================================
# 8. RESUMEN
# ============================================================

print()
print("=== PRICE COVERAGE FINAL ===")

print(
    "RICs Security Master:",
    len(all_rics),
)

print(
    "RICs con Close valido:",
    len(rics_with_close),
)

print(
    "RICs sin Close:",
    len(rics_without_close),
)

print(
    "RICs con candidato alternativo SAME_ISIN:",
    len(resolved_candidate_rics),
)

print(
    "RICs unresolved:",
    len(unresolved_rics),
)

print()

print(
    "Alias candidates:",
    alias_path,
)

print(
    "Unresolved:",
    unresolved_path,
)

print(
    "CYR audit:",
    cyr_path,
)

print()
print("=== ALIAS CANDIDATES ===")

if not aliases.empty:
    print(
        aliases.to_string(
            index=False
        )
    )

print()
print("=== UNRESOLVED ===")

if not unresolved.empty:

    cols = [
        "RIC",
        "Name",
        "ISIN",
        "CUSIP",
        "OrganizationPermID",
        "FirstEligibleDate",
        "LeaveCountResearch",
        "PriceResolutionStatus",
    ]

    cols = [
        c
        for c in cols
        if c in unresolved.columns
    ]

    print(
        unresolved[
            cols
        ].to_string(
            index=False
        )
    )