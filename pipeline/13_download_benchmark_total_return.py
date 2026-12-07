"""
13_download_benchmark_total_return.py

Descarga el historico diario de .SPXTR (S&P 500 TOTAL RETURN, confirmado
manualmente en LSEG Workspace: Index Provider = Standard & Poor's Corp).

Es una sola serie, una sola consulta -- deberia ser rapido y liviano
para la cuenta compartida.

Uso:
    python 13_download_benchmark_total_return.py
"""

from pathlib import Path
from datetime import date
import pandas as pd
import lseg.data as ld

import sys  # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import DATA_ROOT  # noqa: E402  ruta de datos centralizada (ver config.py)
OUTPUT_DIR = DATA_ROOT / "Processed" / "Benchmark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RIC = ".SPXTR"
START = date(1994, 1, 1)
END = date(2025, 12, 31)

print("Abriendo sesion...")
ld.open_session()

print(f"Descargando {RIC} desde {START} hasta {END}...")
df = ld.get_history(
    universe=[RIC],
    fields=["TRDPRC_1"],
    interval="daily",
    start=START.isoformat(),
    end=END.isoformat(),
)

ld.close_session()

df = df.reset_index()
df.columns = ["Date", "SPXTR_Level"]
df["Date"] = pd.to_datetime(df["Date"])
df = df.dropna(subset=["SPXTR_Level"]).sort_values("Date")

print(f"\nFilas descargadas: {len(df)}")
print(f"Rango: {df['Date'].min().date()} a {df['Date'].max().date()}")
print(df.head(5).to_string(index=False))
print("...")
print(df.tail(5).to_string(index=False))

out_path = OUTPUT_DIR / "spxtr_daily.csv"
df.to_csv(out_path, index=False)
print(f"\nGuardado en: {out_path}")
