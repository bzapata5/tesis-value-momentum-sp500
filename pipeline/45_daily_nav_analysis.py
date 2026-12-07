"""
45_daily_nav_analysis.py
========================
Valor DIARIO de la cartera de una corrida del motor 41 y analisis de
desempeno contra el S&P 500 Total Return.

Por que hace falta
------------------
El motor guarda el valor de la cartera solo en las fechas de rebalanceo
(una vez por trimestre). Con 4 datos por ano, la volatilidad, el maximo
drawdown y la regresion contra el mercado quedan medidos con poca
precision (por ejemplo, el piso de 2008-2009 puede caer entre dos
rebalanceos). Este script reconstruye el valor de CADA DIA:

    valor(d) = efectivo (con interes T-Bill)
             + sum( acciones x precio(d) )       (splits aplicados a la cantidad)
             + dividendos cobrados desde el ultimo rebalanceo (con interes)

usando exactamente las tenencias que el motor compro. Y controla que el
valor diario el dia del rebalanceo siguiente coincida con el valor que
calculo el motor (columna "ErrorConciliacion"): si no coincide, algo del
calculo diario esta mal.

Que calcula
-----------
  - CAGR, volatilidad, Sharpe, Sortino, maximo drawdown (diario) y su duracion
  - Beta, tracking error, information ratio
  - Regresion mensual  (Rp - Rf) = alfa + beta (Rm - Rf), con errores
    Newey-West (robustos a autocorrelacion): alfa anual y su estadistico t
  - Retorno por ano calendario (cartera, S&P, diferencia)
  - Subperiodos: 1995-2004, 2005-2014, 2015-2025

Salidas (en la carpeta de la corrida)
-------------------------------------
  daily_nav.csv            valor diario de cartera y benchmark, drawdowns
  annual_returns.csv       retorno por ano calendario
  daily_analysis.json      todas las metricas
  nav_reconciliation.csv   control: valor diario vs valor del motor en cada rebalanceo

Uso (desde la carpeta del repo, con el entorno activado):
  python pipeline\\45_daily_nav_analysis.py
  python pipeline\\45_daily_nav_analysis.py --run wv0.50_BMEV_member_at_date_equal_cost10bps_lag1
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent))


def load_engine():
    spec = importlib.util.spec_from_file_location("engine41", HERE / "41_walk_forward_engine.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["engine41"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# VALOR DIARIO
# ---------------------------------------------------------------------------

def _split_prod(splits, ric, a, b, strict_end=False):
    """Producto de factores de splits con a < fecha <= b (o < b si strict_end)."""
    f = 1.0
    for d, x in splits.get(ric, []):
        if a < d and (d < b if strict_end else d <= b):
            f *= x
    return f


def daily_nav(inp, nav: pd.DataFrame, hold: pd.DataFrame):
    """Devuelve (serie diaria de valor, tabla de conciliacion).
    Dividendos: el derecho nace en la fecha ex (cuenta en el valor desde ese
    dia, como "a cobrar") y el efectivo llega en la fecha de pago (desde ahi
    gana interes). Igual que en el motor."""
    cal = inp.calendar
    nav = nav.sort_values("ExecutionDate").reset_index(drop=True)
    exec_dates = list(pd.to_datetime(nav["ExecutionDate"]))
    hold = hold.copy()
    hold["ExecutionDate"] = pd.to_datetime(hold["ExecutionDate"])
    by_date = {d: g for d, g in hold.groupby("ExecutionDate")}
    paymap = getattr(inp, "div_paydate", {}) or {}

    # 1) todos los dividendos cobrados: (ex, pago, monto, fecha en que pasan a la caja del motor)
    events = []
    ex_arr = np.array(exec_dates, dtype="datetime64[ns]")
    for k, te in enumerate(exec_dates):
        tn = cal[-1] if k + 1 == len(exec_dates) else exec_dates[k + 1]
        g = by_date.get(te)
        if g is None:
            continue
        for r, s in zip(g["RIC"], g["Shares"]):
            for x, amt in inp.dividends.get(r, []):
                if te < x <= tn:
                    # un split del MISMO dia se aplica antes que el dividendo (igual que el motor)
                    sh_x = s / _split_prod(inp.splits, r, te, x)
                    pay = paymap.get((r, x), x)
                    i = np.searchsorted(ex_arr, np.datetime64(pay), side="left")
                    T = exec_dates[i] if i < len(exec_dates) else pd.Timestamp.max
                    events.append((x, pay, sh_x * amt, T))

    out, recon = [], []
    for k, te in enumerate(exec_dates):
        last = k + 1 == len(exec_dates)
        tn = cal[-1] if last else exec_dates[k + 1]
        days = cal[(cal >= te) & (cal <= tn)]
        if len(days) == 0:
            continue
        dd = np.array([(d - te).days for d in days], dtype=float)
        val = nav.loc[k, "CashAfterTrades"] * (1.0 + inp.rate_on_or_before(te) * dd / 365.0)
        g = by_date.get(te)
        if g is not None:
            for r, s in zip(g["RIC"], g["Shares"]):
                raw = inp.close[r].reindex(days)
                if pd.isna(raw.iloc[0]):
                    continue
                # factor acumulado de splits entre te y cada dia (la cantidad se multiplica por 1/f)
                fac = np.array([_split_prod(inp.splits, r, te, d) for d in days])
                val = val + s * (raw.ffill().to_numpy() / fac)
        # 2) dividendos: a cobrar desde la fecha ex; efectivo con interes desde el pago;
        #    dejan de sumarse aparte cuando el motor los pasa a su caja (fecha T)
        for x, pay, A, T in events:
            if x > tn or T < tn:
                continue
            contrib = np.zeros(len(days))
            for j, d in enumerate(days):
                if d < x or (d == te and T == te):
                    continue
                contrib[j] = A if d < pay else A * (1.0 + inp.rate_on_or_before(pay) * (d - pay).days / 365.0)
            val = val + contrib
        s_val = pd.Series(val, index=days)
        if not last:
            v_motor = float(nav.loc[k + 1, "ValueBeforeTrades"])
            recon.append({"Desde": te.date(), "Hasta": tn.date(), "ValorDiarioAlLlegar": float(s_val.iloc[-1]),
                          "ValorMotor": v_motor, "ErrorConciliacion": float(s_val.iloc[-1] / v_motor - 1.0)})
            s_val = s_val.iloc[:-1]
        out.append(s_val)
    series = pd.concat(out)
    return series[~series.index.duplicated(keep="first")], pd.DataFrame(recon)


# ---------------------------------------------------------------------------
# METRICAS
# ---------------------------------------------------------------------------

def newey_west_ols(y: np.ndarray, x: np.ndarray, lags: int):
    X = np.column_stack([np.ones(len(x)), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    r2 = 1.0 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return b, se, r2


def rf_daily(inp, idx) -> pd.Series:
    idx = list(idx)
    return pd.Series([inp.rate_on_or_before(a) * (b - a).days / 365.0 for a, b in zip(idx[:-1], idx[1:])],
                     index=idx[1:])


def metrics(inp, v: pd.Series, b: pd.Series) -> dict:
    v, b = v.dropna(), b.reindex(v.index).ffill()
    years = (v.index[-1] - v.index[0]).days / 365.25
    r, rb = v.pct_change().dropna(), b.pct_change().dropna()
    rf = rf_daily(inp, v.index)
    ex, exb = r - rf, rb - rf
    n = len(r) / years

    def dd_stats(s):
        dd = s / s.cummax() - 1.0
        trough = dd.idxmin()
        peak = s.loc[:trough].idxmax()
        rec = s.loc[trough:][s.loc[trough:] >= s.loc[peak]]
        rec_d = rec.index[0] if len(rec) else None
        return float(dd.min()), peak, trough, rec_d

    def one(s, e):
        down = e[e < 0]
        mdd, pk, tr, rc = dd_stats(s)
        return {"CAGR": float((s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1),
                "Volatilidad": float(s.pct_change().std() * math.sqrt(n)),
                "Sharpe": float(e.mean() / e.std() * math.sqrt(n)),
                "Sortino": float(e.mean() * n / (math.sqrt((down ** 2).sum() / len(e)) * math.sqrt(n))),
                "MaxDrawdown": mdd, "PicoAntesDelDrawdown": str(pk.date()), "Piso": str(tr.date()),
                "Recuperacion": str(rc.date()) if rc is not None else "no recuperado",
                "DiasPicoARecuperacion": int((rc - pk).days) if rc is not None else None}

    res = {"Desde": str(v.index[0].date()), "Hasta": str(v.index[-1].date()),
           "Cartera": one(v, ex), "SP500TR": one(b, exb)}
    act = r - rb
    res["Beta_diaria"] = float(np.cov(r, rb)[0, 1] / rb.var())
    res["Correlacion"] = float(np.corrcoef(r, rb)[0, 1])
    res["TrackingError"] = float(act.std() * math.sqrt(n))
    res["ExcesoAnualSobreSP"] = res["Cartera"]["CAGR"] - res["SP500TR"]["CAGR"]
    res["InformationRatio"] = float(act.mean() * n / res["TrackingError"])

    # regresion mensual con Newey-West
    vm, bm = v.resample("ME").last(), b.resample("ME").last()
    rm_p, rm_b = vm.pct_change().dropna(), bm.pct_change().dropna()
    rf_m = rf_daily(inp, vm.index).reindex(rm_p.index)
    y, x = (rm_p - rf_m).to_numpy(), (rm_b - rf_m).to_numpy()
    ok = ~(np.isnan(y) | np.isnan(x))
    coef, se, r2 = newey_west_ols(y[ok], x[ok], lags=3)
    res["RegresionMensual_CAPM"] = {
        "meses": int(ok.sum()),
        "alfa_anual": float(coef[0] * 12), "t_alfa": float(coef[0] / se[0]),
        "beta": float(coef[1]), "t_beta_vs_1": float((coef[1] - 1) / se[1]), "R2": float(r2),
        "nota": "t de alfa > 2 (aprox.) indicaria un exceso de retorno estadisticamente significativo",
    }
    ir_t = res["InformationRatio"] * math.sqrt(years)
    res["t_aprox_del_IR"] = float(ir_t)
    return res


# Episodios de crisis definidos DE ANTEMANO con las fechas de pico y piso
# del S&P 500 (no se eligen mirando la cartera).
CRISES = [
    ("Crisis asiatica/LTCM 1998", "1998-07-17", "1998-10-08"),
    ("Burbuja puntocom 2000-02", "2000-03-24", "2002-10-09"),
    ("Crisis financiera 2007-09", "2007-10-09", "2009-03-09"),
    ("Deuda europea / rebaja EEUU 2011", "2011-04-29", "2011-10-03"),
    ("Petroleo / China 2015-16", "2015-05-21", "2016-02-11"),
    ("Suba de tasas Q4 2018", "2018-09-20", "2018-12-24"),
    ("COVID 2020", "2020-02-19", "2020-03-23"),
    ("Inflacion / tasas 2022", "2022-01-03", "2022-10-12"),
]


def crisis_table(v: pd.Series, b: pd.Series) -> pd.DataFrame:
    rows = []
    for name, a, z in CRISES:
        a, z = pd.Timestamp(a), pd.Timestamp(z)
        if a < v.index[0] or z > v.index[-1]:
            continue
        va, vz = v.asof(a), v.asof(z)
        ba, bz = b.asof(a), b.asof(z)
        seg = v[(v.index >= a) & (v.index <= z)]
        rows.append({"Episodio": name, "Desde": a.date(), "Hasta": z.date(),
                     "Cartera": vz / va - 1, "SP500TR": bz / ba - 1,
                     "Diferencia": (vz / va) - (bz / ba),
                     "MaxDD_cartera_en_el_episodio": float((seg / seg.cummax() - 1).min())})
    return pd.DataFrame(rows)


def annual_table(v: pd.Series, b: pd.Series) -> pd.DataFrame:
    vy, by = v.resample("YE").last(), b.reindex(v.index).ffill().resample("YE").last()
    first_v, first_b = v.iloc[0], b.reindex(v.index).ffill().iloc[0]
    rv = vy.pct_change()
    rb = by.pct_change()
    rv.iloc[0] = vy.iloc[0] / first_v - 1
    rb.iloc[0] = by.iloc[0] / first_b - 1
    t = pd.DataFrame({"Ano": vy.index.year, "Cartera": rv.to_numpy(), "SP500TR": rb.to_numpy()})
    t["Diferencia"] = t["Cartera"] - t["SP500TR"]
    t["Parcial"] = ""
    t.loc[0, "Parcial"] = f"desde {v.index[0].date()}"
    return t


def analyze(inp, nav, hold, out_dir: Path | None = None, verbose=True) -> dict:
    v, recon = daily_nav(inp, nav, hold)
    b = inp.benchmark.reindex(v.index).ffill()
    res = {"Conciliacion": {
        "rebalanceos": int(len(recon)),
        "error_maximo_absoluto": float(recon["ErrorConciliacion"].abs().max()) if len(recon) else None,
        "error_medio": float(recon["ErrorConciliacion"].mean()) if len(recon) else None,
        "nota": ("diferencias de ~1e-4 son esperables: fracciones de accion vendidas en splits e interes de "
                 "liquidaciones forzosas, que el valor diario no replica al centavo")}}
    res["PeriodoCompleto"] = metrics(inp, v, b)
    first_inv = nav.loc[nav["NumHoldings"] > 0, "ExecutionDate"]
    if len(first_inv) and pd.Timestamp(first_inv.iloc[0]) > v.index[0]:
        d0 = pd.Timestamp(first_inv.iloc[0])
        res["DesdePrimeraInversion"] = metrics(inp, v[v.index >= d0], b[b.index >= d0])
    subs = {}
    for a, z in (("1995-01-01", "2004-12-31"), ("2005-01-01", "2014-12-31"), ("2015-01-01", "2025-12-31")):
        m = (v.index >= a) & (v.index <= z)
        if m.sum() > 250:
            mm = metrics(inp, v[m], b[m])
            subs[f"{a[:4]}-{z[:4]}"] = {"CAGR_cartera": mm["Cartera"]["CAGR"], "CAGR_SP": mm["SP500TR"]["CAGR"],
                                        "Sharpe_cartera": mm["Cartera"]["Sharpe"], "Sharpe_SP": mm["SP500TR"]["Sharpe"],
                                        "MaxDD_cartera": mm["Cartera"]["MaxDrawdown"], "MaxDD_SP": mm["SP500TR"]["MaxDrawdown"],
                                        "alfa_anual": mm["RegresionMensual_CAPM"]["alfa_anual"],
                                        "t_alfa": mm["RegresionMensual_CAPM"]["t_alfa"]}
    res["Subperiodos"] = subs
    annual = annual_table(v, b)
    crises = crisis_table(v, b)
    res["Crisis"] = crises.to_dict(orient="records")

    if out_dir is not None:
        dfo = pd.DataFrame({"Date": v.index, "Cartera": v.to_numpy(), "SP500TR": b.to_numpy()})
        dfo["Cartera_Indice100"] = 100 * dfo["Cartera"] / dfo["Cartera"].iloc[0]
        dfo["SP500TR_Indice100"] = 100 * dfo["SP500TR"] / dfo["SP500TR"].iloc[0]
        dfo["Drawdown_Cartera"] = dfo["Cartera"] / dfo["Cartera"].cummax() - 1
        dfo["Drawdown_SP500TR"] = dfo["SP500TR"] / dfo["SP500TR"].cummax() - 1
        dfo.to_csv(out_dir / "daily_nav.csv", index=False, date_format="%Y-%m-%d")
        annual.to_csv(out_dir / "annual_returns.csv", index=False)
        crises.to_csv(out_dir / "crisis_returns.csv", index=False)
        recon.to_csv(out_dir / "nav_reconciliation.csv", index=False)
        with open(out_dir / "daily_analysis.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False, default=str)

    if verbose:
        print_report(res, annual)
    res["_annual"] = annual
    res["_crises"] = crises
    res["_daily"] = v
    return res


def print_report(res, annual):
    c = res["Conciliacion"]
    print("\n=== CONTROL: valor diario vs valor del motor en cada rebalanceo ===")
    print(f"  {c['rebalanceos']} rebalanceos | error maximo {c['error_maximo_absoluto']:.2e} | error medio {c['error_medio']:.2e}")
    for key, title in (("PeriodoCompleto", "PERIODO COMPLETO"), ("DesdePrimeraInversion", "DESDE LA PRIMERA INVERSION")):
        if key not in res:
            continue
        m = res[key]
        print(f"\n=== {title} ({m['Desde']} a {m['Hasta']}), con datos DIARIOS ===")
        print(f"  {'':24s}{'Cartera':>10s}{'S&P500 TR':>11s}")
        for lab, k2, pct in (("CAGR", "CAGR", True), ("Volatilidad anual", "Volatilidad", True),
                             ("Sharpe", "Sharpe", False), ("Sortino", "Sortino", False),
                             ("Max drawdown", "MaxDrawdown", True)):
            a, bb = m["Cartera"][k2], m["SP500TR"][k2]
            print(f"  {lab:24s}{(f'{a:.2%}' if pct else f'{a:.3f}'):>10s}{(f'{bb:.2%}' if pct else f'{bb:.3f}'):>11s}")
        print(f"  {'Peor caida':24s}{m['Cartera']['PicoAntesDelDrawdown']} -> {m['Cartera']['Piso']}, "
              f"recuperada {m['Cartera']['Recuperacion']}")
        print(f"  Beta {m['Beta_diaria']:.3f} | Correlacion {m['Correlacion']:.3f} | Tracking error {m['TrackingError']:.2%} | "
              f"Information ratio {m['InformationRatio']:.3f}")
        rg = m["RegresionMensual_CAPM"]
        print(f"  Regresion mensual (Newey-West): alfa {rg['alfa_anual']:.2%} anual, t = {rg['t_alfa']:.2f} | "
              f"beta {rg['beta']:.3f} | R2 {rg['R2']:.3f} | {rg['meses']} meses")
    if res.get("Subperiodos"):
        print("\n=== SUBPERIODOS ===")
        print(f"  {'Periodo':12s}{'CAGR cart.':>11s}{'CAGR S&P':>10s}{'Sharpe c.':>10s}{'Sharpe S&P':>11s}{'alfa':>8s}{'t':>7s}")
        for k, s in res["Subperiodos"].items():
            print(f"  {k:12s}{s['CAGR_cartera']:>11.2%}{s['CAGR_SP']:>10.2%}{s['Sharpe_cartera']:>10.3f}"
                  f"{s['Sharpe_SP']:>11.3f}{s['alfa_anual']:>8.2%}{s['t_alfa']:>7.2f}")
    if res.get("Crisis"):
        print("\n=== CRISIS (fechas de pico y piso del S&P, fijadas de antemano) ===")
        for c in res["Crisis"]:
            print(f"  {c['Episodio']:34s} {c['Desde']} a {c['Hasta']}  cartera {c['Cartera']:>8.2%}  "
                  f"S&P {c['SP500TR']:>8.2%}  dif {c['Diferencia']:>+8.2%}")
    print("\n=== RETORNO POR ANO ===")
    a = annual.copy()
    print(f"  Anos en que la cartera le gano al S&P: {int((a['Diferencia'] > 0).sum())} de {len(a)}")
    for row in a.itertuples():
        print(f"  {row.Ano}  cartera {row.Cartera:>8.2%}   S&P {row.SP500TR:>8.2%}   dif {row.Diferencia:>+8.2%}  {row.Parcial}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="wv0.50_BMEV_member_at_date_equal_cost0bps_lag1")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    eng = load_engine()
    if args.data_root:
        root = Path(args.data_root)
    else:
        from config import DATA_ROOT
        root = Path(DATA_ROOT)
    run = root / "Processed" / "WalkForward" / args.run
    if not run.exists():
        raise SystemExit(f"No existe {run}. Corre antes el motor 41 con esa configuracion.")
    nav = pd.read_csv(run / "nav_by_rebalance.csv", parse_dates=["RebalanceDate", "ExecutionDate"])
    hold = pd.read_csv(run / "holdings_after_trades.csv", parse_dates=["RebalanceDate", "ExecutionDate"])
    print(f"Corrida: {args.run}")
    inp = eng.Inputs(root)   # mismos precios, splits y dividendos que uso el motor
    analyze(inp, nav, hold, out_dir=run)
    print(f"\nArchivos en: {run}")


if __name__ == "__main__":
    main()
