"""
44_extend_prices_1994.py  (reemplaza al script 31)
==================================================
Extiende la base de precios hacia atras (nov-1993 a dic-1994) para que
Momentum 12-1 y la volatilidad de 252 dias se puedan calcular desde el
PRIMER rebalanceo (1995-05-30), igual que ya pasa con los fundamentals.

Hace dos cosas, en este orden:

1) DESCARGA (necesita la sesion de LSEG)
   - Empresas: las del universo con FirstEligibleDate <= 1995-06-01.
   - Campos: los mismos que la Etapa 3 (TRDPRC_1 = Close, ACVOL_UNS = Volume).
   - Rango: 1993-11-01 a 1995-03-31. Los primeros meses de 1995 se bajan
     A PROPOSITO, superpuestos con la base actual: sirven para controlar
     que la descarga nueva sea coherente con la vieja (ver paso 2).
   - Reanudable: cada lote se guarda en Raw/MarketData/PriceHistory1994/;
     si se corta, al volver a correr saltea los lotes ya bajados.

2) FUSION (no necesita LSEG; se puede repetir con --merge-only)
   El precio de LSEG viene ajustado por splits HASTA EL DIA DE LA
   DESCARGA. Si una empresa hizo un split entre la descarga original y
   la de hoy, las dos series estarian en escalas distintas y se veria un
   salto falso en la union (que contaminaria el Momentum). Por eso, para
   cada empresa se comparan los dias superpuestos de 1995:
     - cociente base_actual / descarga_nueva ~ 1        -> se usa tal cual
     - cociente estable pero distinto de 1 (p.ej. 0.5)  -> se reescala la
       descarga nueva por ese cociente (queda registrado)
     - cociente inestable o sin dias superpuestos       -> NO se usa esa
       empresa (queda registrado; Momentum arranca cuando tenga 12 meses)
   Solo se agregan filas ANTERIORES a la primera fecha de la base actual de
   cada empresa: la base actual no se modifica.

Salidas
-------
  Processed/MarketData/daily_prices_extended.csv   base actual + 1993-1994
  Audit/MarketData/price_extension_1994_audit.csv  una fila por empresa
  (daily_prices_observed.csv queda intacto)

Los scripts 41, 42 y 43 usan automaticamente daily_prices_extended.csv si
existe (y lo avisan en pantalla).

Uso (desde la carpeta del repo, con el entorno activado):
  python pipeline\\44_extend_prices_1994.py
  python pipeline\\44_extend_prices_1994.py --merge-only
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

START = "1993-11-01"
END = "1995-03-31"
OVERLAP_FROM = "1995-01-01"
ELIGIBILITY_CUTOFF = "1995-06-01"
FIELDS = {"TRDPRC_1": "Close", "ACVOL_UNS": "Volume"}
BATCH = 50
RETRIES = 4
WAIT = 20
RATIO_TOL = 0.002      # |cociente - 1| < 0.2% -> coherente
STABLE_TOL = 0.005     # desvio relativo del cociente < 0.5% -> escala estable


def log(m):
    print(m, flush=True)


def reshape_to_long(raw: pd.DataFrame, rics: list) -> pd.DataFrame:
    raw = raw.copy()
    raw.index.name = "Date"
    if isinstance(raw.columns, pd.MultiIndex):
        frames = []
        lv0 = set(raw.columns.get_level_values(0))
        for r in rics:
            if r not in lv0:
                continue
            sub = raw[r].rename(columns=FIELDS).copy()
            sub["RIC"] = r
            frames.append(sub.reset_index())
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["Date", "RIC", "Close", "Volume"])
    else:
        df = raw.rename(columns=FIELDS).copy()
        df["RIC"] = rics[0]
        df = df.reset_index()
    for c in ("Close", "Volume"):
        if c not in df.columns:
            df[c] = np.nan
    return df[["Date", "RIC", "Close", "Volume"]]


def download(rics: list, raw_dir: Path):
    import lseg.data as ld
    ld.open_session()
    log("Sesion LSEG abierta.")
    batches = [rics[i:i + BATCH] for i in range(0, len(rics), BATCH)]
    failed = []
    try:
        for i, b in enumerate(batches):
            f = raw_dir / f"batch_{i:03d}.csv"
            if f.exists():
                log(f"  lote {i + 1}/{len(batches)}: ya descargado, se saltea")
                continue
            for attempt in range(1, RETRIES + 1):
                try:
                    raw = ld.get_history(universe=b, fields=list(FIELDS), interval="daily", start=START, end=END)
                    reshape_to_long(raw, b).to_csv(f, index=False)
                    log(f"  lote {i + 1}/{len(batches)}: ok")
                    break
                except Exception as exc:  # noqa: BLE001
                    log(f"  lote {i + 1}/{len(batches)}: fallo intento {attempt}/{RETRIES} ({exc})")
                    if attempt == RETRIES:
                        failed.append(i)
                    else:
                        time.sleep(WAIT * attempt)
            time.sleep(1)
    finally:
        ld.close_session()
    if failed:
        log(f"ATENCION: {len(failed)} lotes fallaron. Volver a correr el script (retoma donde quedo).")


def parse_dates(s):
    d = pd.to_datetime(s, errors="coerce")
    try:
        if d.dt.tz is not None:
            d = d.dt.tz_localize(None)
    except AttributeError:
        pass
    return d.dt.normalize()


def merge(root: Path, raw_dir: Path):
    p = root / "Processed" / "MarketData"
    files = sorted(raw_dir.glob("batch_*.csv"))
    if not files:
        raise SystemExit(f"No hay lotes descargados en {raw_dir}. Correr primero sin --merge-only.")
    new = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    new["Date"] = parse_dates(new["Date"])
    new["Close"] = pd.to_numeric(new["Close"], errors="coerce")
    new["Volume"] = pd.to_numeric(new["Volume"], errors="coerce")
    new = new.dropna(subset=["Date", "Close"]).query("Close > 0").drop_duplicates(["RIC", "Date"], keep="last")
    log(f"Descarga nueva: {new['RIC'].nunique()} RICs, {len(new):,} filas, "
        f"{new['Date'].min().date()} a {new['Date'].max().date()}")

    log("Cargando base actual (daily_prices_observed.csv)...")
    base = pd.read_csv(p / "daily_prices_observed.csv")
    base["Date"] = parse_dates(base["Date"])
    first_base = base.dropna(subset=["Close"]).groupby("RIC")["Date"].min()

    ov_from = pd.Timestamp(OVERLAP_FROM)
    audit, keep = [], []
    base_ov = base[(base["Date"] >= ov_from) & (base["Date"] <= pd.Timestamp(END)) & base["RIC"].isin(new["RIC"].unique())]
    base_ov = base_ov.set_index(["RIC", "Date"])["Close"]
    for ric, g in new.groupby("RIC"):
        g = g.sort_values("Date")
        fb = first_base.get(ric, pd.NaT)
        ov = g[g["Date"] >= ov_from].set_index("Date")["Close"]
        try:
            b = base_ov.loc[ric]
        except KeyError:
            b = pd.Series(dtype=float)
        common = ov.index.intersection(b.index)
        row = {"RIC": ric, "PrimerDiaBaseActual": fb.date() if pd.notna(fb) else None,
               "DiasSuperpuestos": int(len(common)), "CocienteMediano": np.nan, "DesvioRelativo": np.nan,
               "Escala": np.nan, "Decision": "", "FilasAgregadas": 0,
               "PrimerDiaAgregado": None}
        if len(common) < 10:
            row["Decision"] = "DESCARTADA_SIN_SUPERPOSICION"
        else:
            ratio = b.loc[common] / ov.loc[common]
            med = float(ratio.median())
            dev = float((ratio / med - 1).abs().median())
            row["CocienteMediano"], row["DesvioRelativo"] = med, dev
            if dev > STABLE_TOL:
                row["Decision"] = "DESCARTADA_ESCALA_INESTABLE"
            else:
                scale = 1.0 if abs(med - 1) < RATIO_TOL else med
                row["Escala"] = scale
                row["Decision"] = "OK" if scale == 1.0 else "REESCALADA"
                add = g[g["Date"] < fb].copy() if pd.notna(fb) else g.copy()
                add["Close"] = add["Close"] * scale
                if scale != 1.0:
                    add["Volume"] = add["Volume"] / scale
                row["FilasAgregadas"] = int(len(add))
                row["PrimerDiaAgregado"] = add["Date"].min().date() if len(add) else None
                keep.append(add)
        audit.append(row)

    audit = pd.DataFrame(audit)
    aud_dir = root / "Audit" / "MarketData"
    aud_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(aud_dir / "price_extension_1994_audit.csv", index=False)

    add = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame(columns=["Date", "RIC", "Close", "Volume"])
    for c in base.columns:
        if c not in add.columns:
            add[c] = np.nan
    ext = pd.concat([add[base.columns], base], ignore_index=True).sort_values(["RIC", "Date"], kind="mergesort")
    out = p / "daily_prices_extended.csv"
    ext.to_csv(out, index=False, date_format="%Y-%m-%d")

    log("\n=== RESUMEN DE LA FUSION ===")
    log(audit["Decision"].value_counts().to_string())
    log(f"Filas agregadas: {int(audit['FilasAgregadas'].sum()):,}")
    log(f"Base extendida: {ext['RIC'].nunique()} RICs, {len(ext):,} filas, desde {ext['Date'].min().date()}")
    resc = audit[audit["Decision"] == "REESCALADA"]
    if len(resc):
        log("\nEmpresas reescaladas (split entre la descarga original y la de hoy):")
        log(resc[["RIC", "CocienteMediano", "DesvioRelativo", "FilasAgregadas"]].to_string(index=False))
    bad = audit[audit["Decision"].str.startswith("DESCARTADA")]
    if len(bad):
        log(f"\nEmpresas descartadas: {len(bad)} (detalle en el archivo de auditoria)")
    log(f"\nGuardado: {out}")
    log(f"Auditoria: {aud_dir / 'price_extension_1994_audit.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge-only", action="store_true", help="no descargar; solo fusionar lo ya bajado")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    if args.data_root:
        root = Path(args.data_root)
    else:
        from config import DATA_ROOT
        root = Path(DATA_ROOT)
    raw_dir = root / "Raw" / "MarketData" / "PriceHistory1994"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not args.merge_only:
        uni = pd.read_csv(root / "Processed" / "Membership" / "research_universe_1995_2025.csv",
                          usecols=["RIC", "FirstEligibleDate"])
        uni["FirstEligibleDate"] = parse_dates(uni["FirstEligibleDate"])
        rics = sorted(uni.loc[uni["FirstEligibleDate"] <= pd.Timestamp(ELIGIBILITY_CUTOFF), "RIC"].dropna().unique())
        log(f"Empresas a extender (elegibles antes de {ELIGIBILITY_CUTOFF}): {len(rics)}")
        log(f"Rango: {START} a {END} (ene-mar 1995 superpuesto para control)")
        download(rics, raw_dir)
    merge(root, raw_dir)


if __name__ == "__main__":
    main()
