"""
51_download_market_cap.py
=========================
Descarga de LSEG el VALOR DE MERCADO de cada empresa (TR.CompanyMarketCap),
mensual, 1994-2025, para CONTROLAR el valor de mercado que calculo la
Etapa 7 (precio x acciones del balance).

Por que hace falta
------------------
La Etapa 7 calcula ME = precio x acciones del balance (TR.F.ComShrOutsTot).
Eso falla cuando:
  - la empresa tiene varias clases de acciones (Berkshire: las acciones del
    balance vienen en "equivalente clase A" y el precio es el de la clase B,
    1.500 veces menor -> ME 1.500 veces chico, BE/ME ~ 1.000);
  - las acciones del balance vienen en otra unidad o de otra fecha.
TR.CompanyMarketCap es el valor de mercado de la EMPRESA (suma todas las
clases de acciones), calculado por LSEG con sus propias acciones en
circulacion. El motor 41 lo usa para detectar y corregir esos casos.

Point-in-time: el motor usa el dato de fin de mes ANTERIOR (o igual) a la
fecha de decision, y lo actualiza al precio de ese dia. Nunca un dato
posterior.

Salida
------
  Processed/Fundamentals/market_cap_monthly_lseg.csv   (RIC, Date, MarketCapLSEG en USD)
  Raw/Fundamentals/MarketCapLSEG/batch_###.csv          (lotes; reanudable)

Uso (desde la carpeta del repo, con el entorno activado y LSEG disponible):
  python pipeline\\51_download_market_cap.py
  python pipeline\\51_download_market_cap.py --merge-only
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

FIELDS = ["TR.CompanyMarketCap.date", "TR.CompanyMarketCap"]
PARAMS = {"SDate": "1994-12-01", "EDate": "2025-12-31", "Frq": "M", "Curn": "USD"}
BATCH = 25
RETRIES = 4


def log(m):
    print(m, flush=True)


def download(rics, raw_dir: Path):
    import lseg.data as ld
    ld.open_session()
    log("Sesion LSEG abierta.")
    batches = [rics[i:i + BATCH] for i in range(0, len(rics), BATCH)]
    failed = []
    try:
        for i, b in enumerate(batches):
            f = raw_dir / f"batch_{i:03d}.csv"
            if f.exists():
                continue
            for attempt in range(1, RETRIES + 1):
                try:
                    try:
                        df = ld.get_data(universe=b, fields=FIELDS, parameters=PARAMS,
                                         header_type=ld.HeaderType.NAME)
                    except TypeError:
                        df = ld.get_data(universe=b, fields=FIELDS, parameters=PARAMS)
                    df = df.iloc[:, :3].copy()
                    df.columns = ["RIC", "Date", "MarketCapLSEG"]
                    df.to_csv(f, index=False)
                    log(f"  lote {i + 1}/{len(batches)}: {len(df):,} filas")
                    break
                except Exception as exc:  # noqa: BLE001
                    log(f"  lote {i + 1}/{len(batches)}: fallo intento {attempt}/{RETRIES} ({exc})")
                    if attempt == RETRIES:
                        failed.append(i)
                    else:
                        time.sleep(15 * attempt)
            time.sleep(0.5)
    finally:
        ld.close_session()
    if failed:
        log(f"ATENCION: {len(failed)} lotes fallaron; volver a correr (retoma donde quedo).")


def merge(root: Path, raw_dir: Path):
    files = sorted(raw_dir.glob("batch_*.csv"))
    if not files:
        raise SystemExit("No hay lotes descargados.")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    df["MarketCapLSEG"] = pd.to_numeric(df["MarketCapLSEG"], errors="coerce")
    df = df.dropna().query("MarketCapLSEG > 0").drop_duplicates(["RIC", "Date"], keep="last")
    out = root / "Processed" / "Fundamentals" / "market_cap_monthly_lseg.csv"
    df.sort_values(["RIC", "Date"]).to_csv(out, index=False, date_format="%Y-%m-%d")
    log("\n=== RESUMEN ===")
    log(f"  RICs con datos: {df['RIC'].nunique()} | filas: {len(df):,} | "
        f"{df['Date'].min().date()} a {df['Date'].max().date()}")
    log(f"  Mediana del valor de mercado: USD {df['MarketCapLSEG'].median() / 1e9:,.1f} mil millones "
        f"(si da un numero absurdo, revisar unidades)")
    brk = df[df["RIC"].str.startswith("BRK")]
    if len(brk):
        last = brk.sort_values("Date").groupby("RIC").tail(1)
        log("  Control Berkshire (ultimo dato): " + ", ".join(
            f"{r.RIC} {r.Date.date()} USD {r.MarketCapLSEG / 1e9:,.0f} mil millones" for r in last.itertuples()))
    log(f"\nGuardado: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    if args.data_root:
        root = Path(args.data_root)
    else:
        from config import DATA_ROOT
        root = Path(DATA_ROOT)
    raw_dir = root / "Raw" / "Fundamentals" / "MarketCapLSEG"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not args.merge_only:
        r = pd.read_csv(root / "Processed" / "Fundamentals" / "fundamental_ratios_by_rebalance.csv", usecols=["RIC"])
        rics = sorted(r["RIC"].dropna().unique())
        log(f"Empresas a descargar: {len(rics)} (todas las que tienen ratios de Value)")
        download(rics, raw_dir)
    merge(root, raw_dir)


if __name__ == "__main__":
    main()
