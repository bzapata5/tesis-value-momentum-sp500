"""
57_prueba_membership.py
=======================
Prueba de impacto: vuelve a correr el CASO BASE con tres versiones de la
lista de altas y bajas del S&P 500 y compara los resultados. NO modifica
ningun archivo de la tesis: todo lo que escribe va a
Processed/WalkForward/_prueba_membership/.

Versiones
  A  Processed/Membership/membership_events.csv tal como esta. Para la
     prueba tiene que ser el archivo de la tesis (datos/membership_events_tesis.csv):
     sirve de control y da los mismos resultados que la tesis (11,26 % anual).
  B  la lista reconstruida a partir de las salidas del 01, sin compensar las
     altas y bajas del mismo dia (corrige solo la composicion al 31/12/1994).
  C  la lista que genera el script 01b: B, y ademas las altas y bajas de una
     misma empresa en el MISMO dia se compensan.

Resultado obtenido (7/12/2026): A 11,26 %, B 11,19 %, C 11,25 % anual.

Requiere haber corrido antes el 01 (y tener membership_events.csv).
Tarda aproximadamente lo que tardan tres corridas del motor 41.

Uso (desde la carpeta del repo, con el entorno activado):
  python pipeline\\57_prueba_membership.py
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def set_events(inp, ev: pd.DataFrame):
    """Reemplaza la lista de altas y bajas del motor (mismo codigo que usa Inputs del 41)."""
    ev = ev[["RIC", "EventDate", "EventType"]].copy()
    ev["EventDate"] = pd.to_datetime(ev["EventDate"], errors="coerce")
    ev["EventType"] = ev["EventType"].astype(str).str.upper()
    inp.events = ev.dropna(subset=["EventDate"])
    e = inp.events.sort_values(["RIC", "EventDate"], kind="mergesort")
    inp.event_lists = {
        ric: (g["EventDate"].to_numpy(dtype="datetime64[ns]"), g["EventType"].str.startswith("J").to_numpy())
        for ric, g in e.groupby("RIC")
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    if args.data_root:
        root = Path(args.data_root)
    else:
        from config import DATA_ROOT
        root = Path(DATA_ROOT)

    eng = load("engine41", "41_walk_forward_engine.py")
    ana = load("analysis45", "45_daily_nav_analysis.py")
    mem = load("membership01b", "01b_build_membership_events.py")

    out = root / "Processed" / "WalkForward" / "_prueba_membership"
    out.mkdir(parents=True, exist_ok=True)

    mem_dir = root / "Processed" / "Membership"
    ev_a = pd.read_csv(mem_dir / "membership_events.csv")
    ev_b = mem.build(mem_dir)
    ev_c, pares = mem.neutralize_same_day(ev_b)
    print(f"Altas y bajas el mismo dia que se compensan en la version C: {len(pares)}")
    for p_ in pares:
        print(f"   {p_}")

    cfg = eng.Config(weight_value=0.5, top_pct=0.20, weighting="equal", universe_rule="member_at_date",
                     execution_lag=1, cost_bps=10.0, rebalance_every=1)
    print("\nCargando datos (una sola vez)...")
    inp = eng.Inputs(root)

    rows, members, selected = [], {}, {}
    for key, desc, ev in (("A", "Archivo usado en la tesis", ev_a),
                          ("B", "Reconstruido (01b)", ev_b),
                          ("C", "Reconstruido + mismo dia compensado", ev_c)):
        t0 = time.time()
        print(f"\n[{key}] {desc}")
        set_events(inp, ev)
        res = eng.run_engine(inp, cfg, verbose=False)
        d = out / key
        d.mkdir(exist_ok=True)
        res["selection"].to_csv(d / "selection_audit.csv", index=False)
        res["holdings"].to_csv(d / "holdings_after_trades.csv", index=False)
        a = ana.analyze(inp, res["nav"], res["holdings"], out_dir=d, verbose=False)
        full = a["PeriodoCompleto"]
        rg = full["RegresionMensual_CAPM"]
        v = a["_daily"]
        rows.append({"Version": key, "Descripcion": desc,
                     "CAGR_%": round(full["Cartera"]["CAGR"] * 100, 2),
                     "CAGR_SP_%": round(full["SP500TR"]["CAGR"] * 100, 2),
                     "Sharpe": round(full["Cartera"]["Sharpe"], 3),
                     "PeorCaida_%": round(full["Cartera"]["MaxDrawdown"] * 100, 1),
                     "AlfaCAPM_%": round(rg["alfa_anual"] * 100, 2), "t_alfa": round(rg["t_alfa"], 2),
                     "ValorFinalUSD1": round(float(v.iloc[-1] / v.iloc[0]), 2)})
        sel = res["selection"]
        members[key] = sel.groupby("RIC")["RebalanceDate"].nunique()
        selected[key] = sel[sel["Selected"]].groupby("RIC")["RebalanceDate"].nunique()
        r = rows[-1]
        print(f"   CAGR {r['CAGR_%']:.2f}% | Sharpe {r['Sharpe']:.3f} | alfa {r['AlfaCAPM_%']:.2f}% "
              f"(t={r['t_alfa']:.2f}) | {time.time() - t0:.0f}s")

    tab = pd.DataFrame(rows)
    tab.to_csv(out / "resumen.csv", index=False)
    print("\n=== RESULTADOS DEL CASO BASE CON CADA VERSION ===")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tab.to_string(index=False))

    # empresas cuya pertenencia al universo cambia entre versiones
    m = pd.DataFrame(members).fillna(0).astype(int)
    s = pd.DataFrame(selected).reindex(m.index).fillna(0).astype(int)
    dif = m[(m["A"] != m["B"]) | (m["A"] != m["C"])]
    det = dif.join(s, rsuffix="_seleccionada")
    det.columns = [f"fechas_en_universo_{c}" if "_" not in c else f"fechas_{c}" for c in det.columns]
    det.to_csv(out / "empresas_que_cambian.csv")
    print("\n=== EMPRESAS CUYA PERTENENCIA AL INDICE CAMBIA (cantidad de fechas de rebalanceo) ===")
    print("   (en_universo = integraba el indice y tenia precio; seleccionada = la estrategia la compro)")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(det.to_string())
    print(f"\nGuardado en {out}")


if __name__ == "__main__":
    main()
