"""
47_download_dividend_pay_dates.py
=================================
Descarga de LSEG la FECHA DE PAGO de cada dividendo (el archivo de la
Etapa 4 tiene la fecha ex y el monto, pero no la de pago).

Para que sirve: el derecho a cobrar el dividendo se define en la fecha
ex, pero el efectivo llega en la fecha de pago (en general 2 a 4 semanas
despues). El motor 41 usa esta fecha para acreditar el efectivo en el
momento correcto; si una fecha de pago cae despues del rebalanceo, ese
dividendo queda "a cobrar" (cuenta en el valor de la cartera pero no se
puede invertir hasta que se paga).

Campos: TR.DivExDate, TR.DivPayDate, TR.DivUnadjustedGross (los mismos
nombres de la familia TR.Div* que uso la Etapa 4).

Salida:
  Processed/CorporateActions/dividend_pay_dates.csv   (RIC, ExDate, PayDate, Amount)
  Raw/CorporateActions/DividendPayDates/batch_###.csv (lotes; reanudable)

El motor la toma automaticamente si el archivo existe (y lo informa en
pantalla: cuantos dividendos tienen fecha de pago y la demora mediana).

Uso (desde la carpeta del repo, con el entorno activado y LSEG disponible):
  python pipeline\\47_download_dividend_pay_dates.py
  python pipeline\\47_download_dividend_pay_dates.py --merge-only
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

FIELDS = ["TR.DivExDate", "TR.DivPayDate", "TR.DivUnadjustedGross"]
SDATE, EDATE = "1993-01-01", "2025-12-31"
BATCH = 50
RETRIES = 4


def log(m):
    print(m, flush=True)


def parse_dates(s):
    d = pd.to_datetime(s, errors="coerce")
    try:
        if d.dt.tz is not None:
            d = d.dt.tz_localize(None)
    except AttributeError:
        pass
    return d.dt.normalize()


def download(rics, raw_dir: Path):
    import lseg.data as ld
    ld.open_session()
    log("Sesion LSEG abierta.")
    batches = [rics[i:i + BATCH] for i in range(0, len(rics), BATCH)]
    try:
        for i, b in enumerate(batches):
            f = raw_dir / f"batch_{i:03d}.csv"
            if f.exists():
                log(f"  lote {i + 1}/{len(batches)}: ya descargado")
                continue
            for attempt in range(1, RETRIES + 1):
                try:
                    df = ld.get_data(universe=b, fields=FIELDS, parameters={"SDate": SDATE, "EDate": EDATE})
                    # LSEG devuelve nombres "lindos" de columna; se renombran por posicion
                    df = df.iloc[:, :4].copy()
                    df.columns = ["RIC", "ExDate", "PayDate", "Amount"]
                    df.to_csv(f, index=False)
                    log(f"  lote {i + 1}/{len(batches)}: {len(df)} filas")
                    break
                except Exception as exc:  # noqa: BLE001
                    log(f"  lote {i + 1}/{len(batches)}: fallo intento {attempt}/{RETRIES} ({exc})")
                    if attempt < RETRIES:
                        time.sleep(15 * attempt)
            time.sleep(1)
    finally:
        ld.close_session()


def merge(root: Path, raw_dir: Path):
    files = sorted(raw_dir.glob("batch_*.csv"))
    if not files:
        raise SystemExit("No hay lotes descargados.")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["ExDate"], df["PayDate"] = parse_dates(df["ExDate"]), parse_dates(df["PayDate"])
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    n0 = len(df)
    df = df.dropna(subset=["RIC", "ExDate"]).drop_duplicates(["RIC", "ExDate", "PayDate", "Amount"])
    out = root / "Processed" / "CorporateActions" / "dividend_pay_dates.csv"
    df.sort_values(["RIC", "ExDate"]).to_csv(out, index=False, date_format="%Y-%m-%d")

    lag = (df["PayDate"] - df["ExDate"]).dt.days
    log("\n=== RESUMEN ===")
    log(f"  Filas descargadas: {n0:,} | utiles: {len(df):,} | RICs: {df['RIC'].nunique()}")
    log(f"  Con fecha de pago: {int(df['PayDate'].notna().sum()):,}")
    log(f"  Dias de fecha ex a pago: mediana {lag.median():.0f}, p10 {lag.quantile(0.1):.0f}, p90 {lag.quantile(0.9):.0f}")
    log(f"  Pagos anteriores a la fecha ex (se ignoran en el motor): {int((lag < 0).sum())}")
    log(f"  Pagos a mas de 180 dias (se ignoran en el motor): {int((lag > 180).sum())}")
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
    raw_dir = root / "Raw" / "CorporateActions" / "DividendPayDates"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not args.merge_only:
        div = pd.read_csv(root / "Processed" / "CorporateActions" / "dividends_economic_candidates.csv",
                          usecols=["Instrument"])
        rics = sorted(div["Instrument"].dropna().unique())
        log(f"RICs con dividendos: {len(rics)}")
        download(rics, raw_dir)
    merge(root, raw_dir)


if __name__ == "__main__":
    main()
