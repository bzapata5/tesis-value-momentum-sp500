"""
52_download_sectors.py  (reemplaza a la Etapa 18)
=================================================
Baja el SECTOR ACTUAL de cada empresa del universo para un solo uso: no
aplicar EBITDA/EV a financieras (bancos, aseguradoras, brokers), donde el
EV no tiene sentido porque los depositos funcionan como deuda.

Por que sector ACTUAL y no historico
------------------------------------
LSEG no entrega la clasificacion sectorial historica en esta cuenta. Para
este uso alcanza con la actual: una empresa casi nunca deja de ser (o pasa
a ser) financiera. Se declara como limitacion en la tesis.

Que intenta (en este orden, para cada empresa)
----------------------------------------------
  1. TR.GICSSector              (GICS, el estandar del S&P)
  2. TR.TRBCEconomicSector      (clasificacion propia de LSEG; suele estar
                                 tambien para empresas que ya no cotizan)
Ambas llaman "Financials" al sector financiero.

La Etapa 18 original devolvio todo vacio; este script guarda la respuesta
cruda de cada lote para poder ver que paso si vuelve a fallar.

Salida
------
  Processed/SectorHistory/current_sector_snapshot_full_universe.csv
      RIC, CurrentGICSSector (sector usado), Fuente, GICS, TRBC,
      SectorArmonizado (nombres TRBC llevados a GICS, para describir la cartera)
  Raw/SectorHistory/Sectors52/batch_###.csv   (respuestas crudas; reanudable)

Uso (desde la carpeta del repo, con el entorno activado y LSEG disponible):
  python pipeline\\52_download_sectors.py
  python pipeline\\52_download_sectors.py --merge-only
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

FIELDS = ["TR.GICSSector", "TR.TRBCEconomicSector"]
BATCH = 100
RETRIES = 4


def log(m):
    print(m, flush=True)


def download(rics, raw_dir: Path):
    import lseg.data as ld
    ld.open_session()
    log("Sesion LSEG abierta.")
    batches = [rics[i:i + BATCH] for i in range(0, len(rics), BATCH)]
    try:
        for i, b in enumerate(batches):
            f = raw_dir / f"batch_{i:03d}.csv"
            if f.exists():
                continue
            for attempt in range(1, RETRIES + 1):
                try:
                    df = ld.get_data(universe=b, fields=FIELDS)
                    df.to_csv(f, index=False)
                    if i == 0:
                        log(f"  columnas devueltas por LSEG: {df.columns.tolist()}")
                    log(f"  lote {i + 1}/{len(batches)}: {len(df)} filas")
                    break
                except Exception as exc:  # noqa: BLE001
                    log(f"  lote {i + 1}/{len(batches)}: fallo intento {attempt}/{RETRIES} ({exc})")
                    if attempt < RETRIES:
                        time.sleep(10 * attempt)
            time.sleep(0.5)
    finally:
        ld.close_session()


def merge(root: Path, raw_dir: Path):
    files = sorted(raw_dir.glob("batch_*.csv"))
    if not files:
        raise SystemExit("No hay lotes descargados.")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cols = df.columns.tolist()
    ric_col = "Instrument" if "Instrument" in cols else cols[0]

    def find(*keys):
        for c in cols:
            cu = c.upper().replace(" ", "")
            if all(k in cu for k in keys):
                return c
        return None

    gics = find("GICS", "SECTOR")
    trbc = find("TRBC") or find("ECONOMIC", "SECTOR")
    log(f"Columnas: RIC='{ric_col}', GICS='{gics}', TRBC='{trbc}'")

    def clean(s):
        s = s.astype(str).str.strip()
        return s.where(~s.isin(["", "nan", "None", "<NA>"]))

    out = pd.DataFrame({"RIC": df[ric_col]})
    out["GICS"] = clean(df[gics]) if gics else None
    out["TRBC"] = clean(df[trbc]) if trbc else None
    out["CurrentGICSSector"] = out["GICS"].fillna(out["TRBC"])
    out["Fuente"] = out["GICS"].notna().map({True: "GICS", False: None})
    out.loc[out["Fuente"].isna() & out["TRBC"].notna(), "Fuente"] = "TRBC"
    # nombres TRBC llevados a su equivalente GICS (solo para describir; "Financials" es igual en ambos)
    trbc_to_gics = {"Technology": "Information Technology", "Healthcare": "Health Care",
                    "Consumer Cyclicals": "Consumer Discretionary", "Consumer Non-Cyclicals": "Consumer Staples",
                    "Basic Materials": "Materials", "Academic & Educational Services": "Consumer Discretionary"}
    out["SectorArmonizado"] = out["CurrentGICSSector"].replace(trbc_to_gics)
    out = out.drop_duplicates("RIC", keep="first")
    out["_Nota"] = "Sector ACTUAL, no point-in-time. Uso: excluir EBITDA/EV en financieras."
    dest = root / "Processed" / "SectorHistory"
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / "current_sector_snapshot_full_universe.csv", index=False)

    log("\n=== RESUMEN ===")
    log(f"  Empresas: {len(out)} | con sector: {int(out['CurrentGICSSector'].notna().sum())} "
        f"(GICS {int((out['Fuente'] == 'GICS').sum())}, TRBC {int((out['Fuente'] == 'TRBC').sum())})")
    log(out["SectorArmonizado"].value_counts().to_string())
    fin = out[out["CurrentGICSSector"].str.lower().eq("financials")]
    log(f"\n  Financieras: {len(fin)}. Ejemplos: {', '.join(fin['RIC'].head(12))}")
    log(f"\nGuardado: {dest / 'current_sector_snapshot_full_universe.csv'}")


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
    raw_dir = root / "Raw" / "SectorHistory" / "Sectors52"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not args.merge_only:
        r = pd.read_csv(root / "Processed" / "Fundamentals" / "fundamental_ratios_by_rebalance.csv", usecols=["RIC"])
        rics = sorted(r["RIC"].dropna().unique())
        log(f"Empresas: {len(rics)}")
        download(rics, raw_dir)
    merge(root, raw_dir)


if __name__ == "__main__":
    main()
