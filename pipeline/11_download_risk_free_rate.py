"""
11_download_risk_free_rate.py

Descarga la serie DGS3MO (Market Yield on U.S. Treasury Securities at
3-Month Constant Maturity) directamente de FRED (Federal Reserve
Economic Data). Es un dato PUBLICO -- no requiere LSEG ni ninguna
autenticacion.

Esta es la tasa que se usa para:
    1. Reinvertir los dividendos en efectivo hasta el proximo rebalanceo.
    2. Como risk-free rate para el calculo de Sharpe/Sortino al final.

La serie viene en TASA ANUAL (%), no diaria. El motor de portfolio la
va a convertir a la tasa correspondiente al periodo de tenencia real
entre rebalanceos.

Uso:
    python 11_download_risk_free_rate.py
"""

from pathlib import Path
import pandas as pd

import sys  # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import DATA_ROOT  # noqa: E402  ruta de datos centralizada (ver config.py)
OUTPUT_DIR = DATA_ROOT / "Processed" / "RiskFree"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO&cosd=1994-01-01&coed=2025-12-31"

print(f"Descargando desde FRED: {FRED_URL}")
df = pd.read_csv(FRED_URL, na_values=".")
df.columns = ["Date", "TBill3M_AnnualPct"]
df["Date"] = pd.to_datetime(df["Date"])

n_missing = df["TBill3M_AnnualPct"].isna().sum()
print(f"Filas descargadas: {len(df)}")
print(f"Filas sin dato (feriados/no publicado): {n_missing}")
print(f"Rango de fechas: {df['Date'].min().date()} a {df['Date'].max().date()}")

out_path = OUTPUT_DIR / "tbill_3m_daily.csv"
df.to_csv(out_path, index=False)
print(f"\nGuardado en: {out_path}")
print(df.head(10).to_string())
