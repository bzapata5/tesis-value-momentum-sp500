"""
46_sensitivity_grid.py
======================
Prueba de SENSIBILIDAD: corre el motor 41 con una lista de configuraciones
FIJADA DE ANTEMANO y reporta TODAS (no solo la mejor), con metricas
diarias del script 45.

Objetivo: mostrar que la conclusion no depende de un parametro elegido a
mano. Se parte de un CASO BASE y se cambia UNA cosa por vez:

  Caso base: 50% Value / 50% Momentum, top 20%, pesos iguales, tope de 40% de las
             acciones por sector, universo =
             miembros del indice en cada fecha, ejecucion al dia siguiente,
             costo 10 pb por operacion, rebalanceo trimestral.

  Variantes: mezcla Value/Momentum (0, 25, 75, 100% Value), Value solo con
             BE/ME o solo con EBITDA/EV, top 10% y 30%, pesos por inversa
             de volatilidad, pesos por posicion en el ranking o por score, universo "desde la primera entrada" (regla
             original), ejecucion el mismo dia, costo 0 y 25 pb, rebalanceo
             semestral, anual y mensual (con fundamentals trimestrales), y una
             cartera de TODO el universo liquido con pesos iguales (sin seleccion
             por factores) para separar el efecto de los factores del efecto de
             ponderar por igual.

Los precios y fundamentals se cargan UNA vez y se reusan en todas las
corridas. Cada corrida deja sus archivos en Processed/WalkForward/<config>/
igual que el motor.

Salidas (Processed/WalkForward/)
--------------------------------
  sensitivity_grid.csv          una fila por configuracion
  sensitivity_daily_nav.csv     valor diario de cada configuracion (base 100) + S&P

Uso (desde la carpeta del repo, con el entorno activado). Tarda: ~1-3
minutos por configuracion.
  python pipeline\\46_sensitivity_grid.py
  python pipeline\\46_sensitivity_grid.py --only base,wv0,wv100
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from dataclasses import asdict, replace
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


def grid(Config):
    base = Config(weight_value=0.5, top_pct=0.20, weighting="equal", universe_rule="member_at_date",
                  execution_lag=1, cost_bps=10.0, rebalance_every=1)
    g = [
        ("base", "Caso base", base),
        ("wv0", "Solo Momentum", replace(base, weight_value=0.0)),
        ("wv25", "25% Value / 75% Momentum", replace(base, weight_value=0.25)),
        ("wv75", "75% Value / 25% Momentum", replace(base, weight_value=0.75)),
        ("wv100", "Solo Value", replace(base, weight_value=1.0)),
        ("bm_only", "Value solo con BE/ME", replace(base, use_ebitda_ev=False)),
        ("ev_only", "Value solo con EBITDA/EV", replace(base, use_be_me=False)),
        ("top10", "Top 10%", replace(base, top_pct=0.10)),
        ("top30", "Top 30%", replace(base, top_pct=0.30)),
        ("invvol", "Pesos por inversa de volatilidad", replace(base, weighting="inverse_vol")),
        ("since_first", "Universo desde la primera entrada", replace(base, universe_rule="since_first_entry")),
        ("lag0", "Ejecucion el mismo dia", replace(base, execution_lag=0)),
        ("cost0", "Sin costos", replace(base, cost_bps=0.0)),
        ("cost25", "Costo 25 pb", replace(base, cost_bps=25.0)),
        ("semi", "Rebalanceo semestral", replace(base, rebalance_every=2)),
        ("annual", "Rebalanceo anual", replace(base, rebalance_every=4)),
        ("monthly", "Mensual: fundamentals trimestrales, precio de Value actualizado", replace(base, monthly=True)),
        ("monthly_frozen", "Mensual: Value totalmente congelado entre trimestres", replace(base, monthly=True, value_reprice=False)),
        ("rank", "Pesos por posicion en el ranking", replace(base, weighting="rank")),
        ("score", "Pesos por score sobre el corte", replace(base, weighting="score")),
        ("universe_ew", "Todo el universo liquido, pesos iguales (sin seleccion)", replace(base, top_pct=1.0)),
        ("no_sector_cap", "Sin tope por sector", replace(base, sector_cap=0.0)),
        ("fin_ex", "Financieras SIN EBITDA/EV (solo BE/ME)", base, {"exclude_fin_ev": True, "suffix": "_finEXCL"}),
    ]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="claves separadas por coma (ver lista en grid())")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()

    eng = load("engine41", "41_walk_forward_engine.py")
    ana = load("analysis45", "45_daily_nav_analysis.py")
    if args.data_root:
        root = Path(args.data_root)
    else:
        from config import DATA_ROOT
        root = Path(DATA_ROOT)

    configs = grid(eng.Config)
    if args.only:
        keep = set(args.only.split(","))
        configs = [c for c in configs if c[0] in keep]
    print(f"Configuraciones a correr: {len(configs)}")

    inputs_cache = {}

    def get_inputs(opts):
        key_ = tuple(sorted((k, v) for k, v in opts.items() if k != "suffix"))
        if key_ not in inputs_cache:
            if inputs_cache:
                print(f"\nCargando datos con otras opciones: {dict(key_)}")
            inputs_cache[key_] = eng.Inputs(root, **dict(key_))
        return inputs_cache[key_]

    configs = [c if len(c) == 4 else (*c, {}) for c in configs]
    inp = get_inputs({})
    rows, daily, crisis_rows = [], {}, []
    wf = root / "Processed" / "WalkForward"
    for i, (key, desc, cfg, opts) in enumerate(configs, 1):
        inp_i = get_inputs(opts)
        t0 = time.time()
        folder = cfg.label() + opts.get("suffix", "")
        print(f"\n[{i}/{len(configs)}] {desc}  ({folder})")
        res = eng.run_engine(inp_i, cfg, verbose=False)
        out_dir = wf / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        for k, fname in (("nav", "nav_by_rebalance.csv"), ("ledger", "trades_ledger.csv"),
                         ("holdings", "holdings_after_trades.csv"), ("selection", "selection_audit.csv"),
                         ("corporate_actions", "corporate_actions_applied.csv"), ("risk", "risk_by_rebalance.csv")):
            res[k].to_csv(out_dir / fname, index=False)
        a = ana.analyze(inp_i, res["nav"], res["holdings"], out_dir=out_dir, verbose=False)
        m = a.get("DesdePrimeraInversion", a["PeriodoCompleto"])
        full = a["PeriodoCompleto"]
        rg = full["RegresionMensual_CAPM"]
        ann = a["_annual"]
        rows.append({
            "Clave": key, "Descripcion": desc, "Carpeta": folder,
            "CAGR": full["Cartera"]["CAGR"], "CAGR_SP": full["SP500TR"]["CAGR"],
            "Exceso_CAGR": full["ExcesoAnualSobreSP"],
            "Volatilidad": full["Cartera"]["Volatilidad"], "Sharpe": full["Cartera"]["Sharpe"],
            "Sharpe_SP": full["SP500TR"]["Sharpe"], "Sortino": full["Cartera"]["Sortino"],
            "MaxDD": full["Cartera"]["MaxDrawdown"], "MaxDD_SP": full["SP500TR"]["MaxDrawdown"],
            "Beta": full["Beta_diaria"], "TrackingError": full["TrackingError"],
            "InformationRatio": full["InformationRatio"],
            "Alfa_CAPM_anual": rg["alfa_anual"], "t_Alfa": rg["t_alfa"],
            "TurnoverPorRebalanceo": float(res["nav"]["Turnover"].iloc[1:].mean()),
            "CostosTotales": float(res["nav"]["Costs"].sum()),
            "AnosGanadosAlSP": f"{int((ann['Diferencia'] > 0).sum())}/{len(ann)}",
            "CAGR_desde_1ra_inversion": m["Cartera"]["CAGR"], "CAGR_SP_desde_1ra_inversion": m["SP500TR"]["CAGR"],
            "ErrorConciliacionMax": a["Conciliacion"]["error_maximo_absoluto"],
        })
        for c in a["_crises"].to_dict(orient="records"):
            crisis_rows.append({"Clave": key, "Descripcion": desc, **c})
        v = a["_daily"]
        daily[key] = 100 * v / v.iloc[0]
        r = rows[-1]
        print(f"   CAGR {r['CAGR']:.2%} (S&P {r['CAGR_SP']:.2%}) | Sharpe {r['Sharpe']:.3f} (S&P {r['Sharpe_SP']:.3f}) | "
              f"MaxDD {r['MaxDD']:.1%} | alfa {r['Alfa_CAPM_anual']:.2%} t={r['t_Alfa']:.2f} | {time.time() - t0:.0f}s")

    table = pd.DataFrame(rows)
    table.to_csv(wf / "sensitivity_grid.csv", index=False)
    crisis_df = pd.DataFrame(crisis_rows)
    crisis_df.to_csv(wf / "sensitivity_crises.csv", index=False)
    dn = pd.DataFrame(daily)
    if len(dn):
        b = inp.benchmark.reindex(dn.index).ffill()
        dn["SP500TR"] = 100 * b / b.iloc[0]
        dn.index.name = "Date"
        dn.to_csv(wf / "sensitivity_daily_nav.csv", date_format="%Y-%m-%d")

    print("\n=== RESUMEN DE SENSIBILIDAD (datos diarios, periodo completo) ===")
    show = table[["Descripcion", "CAGR", "Exceso_CAGR", "Sharpe", "MaxDD", "InformationRatio",
                  "Alfa_CAPM_anual", "t_Alfa", "TurnoverPorRebalanceo", "AnosGanadosAlSP"]].copy()
    for c in ("CAGR", "Exceso_CAGR", "MaxDD", "Alfa_CAPM_anual", "TurnoverPorRebalanceo"):
        show[c] = show[c].map(lambda x: f"{x:.2%}")
    for c in ("Sharpe", "InformationRatio", "t_Alfa"):
        show[c] = show[c].map(lambda x: f"{x:.2f}")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(show.to_string(index=False))
    if len(table):
        print(f"\nS&P 500 TR en el mismo periodo: CAGR {table['CAGR_SP'].iloc[0]:.2%}, Sharpe {table['Sharpe_SP'].iloc[0]:.3f}")
    if len(crisis_df):
        short = {"Crisis asiatica/LTCM 1998": "LTCM98", "Burbuja puntocom 2000-02": "Puntocom",
                 "Crisis financiera 2007-09": "GFC07-09", "Deuda europea / rebaja EEUU 2011": "2011",
                 "Petroleo / China 2015-16": "2015-16", "Suba de tasas Q4 2018": "Q4-2018",
                 "COVID 2020": "COVID", "Inflacion / tasas 2022": "2022"}
        crisis_df["Ep"] = crisis_df["Episodio"].map(short).fillna(crisis_df["Episodio"])
        piv = crisis_df.pivot_table(index="Descripcion", columns="Ep", values="Diferencia", sort=False)
        piv = piv[[c for c in short.values() if c in piv.columns]]
        print("\n=== DIFERENCIA CONTRA EL S&P EN CADA CRISIS (puntos porcentuales) ===")
        with pd.option_context("display.width", 300, "display.max_columns", 20):
            print((piv * 100).round(1).to_string())
    print(f"\nGuardado: {wf / 'sensitivity_grid.csv'}")
    print(f"          {wf / 'sensitivity_crises.csv'}")
    print(f"          {wf / 'sensitivity_daily_nav.csv'}")


if __name__ == "__main__":
    main()
