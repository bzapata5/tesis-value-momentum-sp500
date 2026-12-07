"""
54_download_distribution_checks.py
==================================
Detecta SPIN-OFFS y otras distribuciones que el proveedor NO ajusto en el
precio: el precio cae fuerte un dia (3Com -80% el 28-jul-2000 al repartir
Palm; AMR -50% el 16-mar-2000 al repartir Sabre), pero el accionista no
pierde: recibe acciones de la empresa separada.

Como
----
1. Con los mismos precios que el motor (precio crudo reconstruido), busca
   todos los dias con retorno economico <= -25% que NO tienen un split
   registrado cerca. Son candidatos: la mayoria seran caidas reales
   (quiebras, resultados), algunos seran distribuciones.
2. Para cada candidato pide a LSEG el RETORNO TOTAL de ese dia
   (TR.TotalReturn1D, que incluye dividendos y distribuciones). Si el retorno
   total es mucho mejor que el de precio, hubo una distribucion.
3. Guarda Processed/CorporateActions/distribution_checks.csv. El motor 41 lo
   lee solo y registra cada distribucion como un ajuste (la tenencia sigue al
   retorno total: el valor recibido se reinvierte en la misma accion).

Si LSEG no tiene el retorno total de una empresa deslistada, ese candidato
queda sin dato y el motor no lo toca (se declara como limitacion).

Salidas
-------
  Processed/CorporateActions/distribution_checks.csv
      RIC, Date, PriceReturn (nuestro), TotalReturnLSEG, Fuente
  Raw/CorporateActions/TotalReturn54/ric_###.csv   (respuestas crudas; reanudable)

Uso (desde la carpeta del repo, con el entorno activado y LSEG disponible):
  python pipeline\\54_download_distribution_checks.py
  python pipeline\\54_download_distribution_checks.py --merge-only
  python pipeline\\54_download_distribution_checks.py --threshold -0.20
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent))
RETRIES = 3


def log(m):
    print(m, flush=True)


def load_engine():
    spec = importlib.util.spec_from_file_location("engine41", HERE / "41_walk_forward_engine.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["engine41"] = mod
    spec.loader.exec_module(mod)
    return mod


def candidates(inp, threshold: float) -> pd.DataFrame:
    ret = inp.adj_ret
    rows = []
    for ric in ret.columns:
        s = ret[ric]
        hit = s[s <= threshold].dropna()
        for d, x in hit.items():
            if any(abs((pd.Timestamp(e) - d).days) <= 3 for e, _ in inp.splits.get(ric, [])):
                continue
            rows.append({"RIC": ric, "Date": d, "PriceReturn": float(x)})
    return pd.DataFrame(rows)


def _parse(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza la respuesta de LSEG a (Date, TotalReturn en fraccion)."""
    cols = list(df.columns)
    dcol = next((c for c in cols if "DATE" in str(c).upper()), None)
    vcol = next((c for c in cols if "RETURN" in str(c).upper() and c != dcol), None)
    if dcol is None or vcol is None:
        return pd.DataFrame(columns=["Date", "TotalReturn"])
    out = pd.DataFrame({"Date": pd.to_datetime(df[dcol], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize(),
                        "TotalReturn": pd.to_numeric(df[vcol], errors="coerce") / 100.0})
    return out.dropna()


def download(cand: pd.DataFrame, raw_dir: Path):
    import lseg.data as ld
    ld.open_session()
    log("Sesion LSEG abierta.")
    rics = sorted(cand["RIC"].unique())
    first = True
    try:
        for i, ric in enumerate(rics):
            f = raw_dir / f"ric_{i:04d}.csv"
            if f.exists():
                continue
            ds = cand.loc[cand["RIC"] == ric, "Date"]
            parts = []
            for d in sorted(ds):
                params = {"SDate": (d - pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
                          "EDate": (d + pd.Timedelta(days=2)).strftime("%Y-%m-%d"), "Frq": "D"}
                for attempt in range(1, RETRIES + 1):
                    try:
                        df = ld.get_data(universe=[ric], fields=["TR.TotalReturn1D.date", "TR.TotalReturn1D"],
                                         parameters=params)
                        if first:
                            log(f"  columnas devueltas por LSEG: {df.columns.tolist()}")
                            first = False
                        p = _parse(df)
                        p["RIC"], p["Fuente"] = ric, "TR.TotalReturn1D"
                        parts.append(p)
                        break
                    except Exception as exc:  # noqa: BLE001
                        if attempt == RETRIES:
                            log(f"  {ric} {d.date()}: fallo ({exc})")
                        else:
                            time.sleep(5 * attempt)
                time.sleep(0.2)
            out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["Date", "TotalReturn", "RIC", "Fuente"])
            out.to_csv(f, index=False)
            if (i + 1) % 25 == 0:
                log(f"  {i + 1}/{len(rics)} empresas")
    finally:
        ld.close_session()


def merge(root: Path, raw_dir: Path, cand: pd.DataFrame):
    files = sorted(raw_dir.glob("ric_*.csv"))
    if not files:
        raise SystemExit("No hay respuestas descargadas.")
    tr = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    tr["Date"] = pd.to_datetime(tr["Date"], errors="coerce")
    tr = tr.dropna(subset=["Date"]).drop_duplicates(["RIC", "Date"], keep="last")
    m = cand.merge(tr[["RIC", "Date", "TotalReturn", "Fuente"]], on=["RIC", "Date"], how="left")
    m = m.rename(columns={"TotalReturn": "TotalReturnLSEG"})
    out = root / "Processed" / "CorporateActions" / "distribution_checks.csv"
    m.sort_values(["RIC", "Date"]).to_csv(out, index=False, date_format="%Y-%m-%d")
    have = m["TotalReturnLSEG"].notna()
    gap = m["TotalReturnLSEG"] - m["PriceReturn"]
    dist = m[have & (gap > 0.10)]
    log("\n=== RESUMEN ===")
    log(f"  Candidatos (caidas <= umbral sin split registrado): {len(m)} | con retorno total LSEG: {int(have.sum())}")
    log(f"  Distribuciones detectadas (retorno total > retorno de precio + 10 pp): {len(dist)}")
    if len(dist):
        with pd.option_context("display.width", 200):
            log(dist.sort_values("Date").head(40).to_string(index=False))
    log(f"\nGuardado: {out}")
    log("Ahora correr el motor 41: lee este archivo solo.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--threshold", type=float, default=-0.25)
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    if args.data_root:
        root = Path(args.data_root)
    else:
        from config import DATA_ROOT
        root = Path(DATA_ROOT)
    eng = load_engine()
    log("Cargando precios (igual que el motor)...")
    inp = eng.Inputs(root, distributions=False)   # sin las distribuciones ya detectadas
    cand = candidates(inp, args.threshold)
    log(f"Candidatos: {len(cand)} dias en {cand['RIC'].nunique() if len(cand) else 0} empresas")
    raw_dir = root / "Raw" / "CorporateActions" / "TotalReturn54"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not args.merge_only:
        download(cand, raw_dir)
    merge(root, raw_dir, cand)


if __name__ == "__main__":
    main()
