"""
pipeline/41_walk_forward_engine.py

MOTOR WALK-FORWARD: recorre las fechas de rebalanceo UNA POR UNA, en
orden, y en cada fecha decide usando SOLO informacion disponible hasta
ese dia. Ningun paso usa datos de una fecha posterior.

En cada fecha de rebalanceo t, en este orden:

  0. ARRASTRE desde la fecha anterior hasta t: cobra dividendos, aplica
     splits (con efectivo por las fracciones, porque solo se tienen
     acciones enteras), liquida posiciones que dejaron de cotizar al
     ultimo precio conocido, y capitaliza todo el efectivo a la tasa
     T-Bill. Los eventos de cada empresa se procesan en orden
     cronologico (un dividendo anterior a un split se cobra con la
     cantidad de acciones previa al split).
  1. UNIVERSO de t: empresas que son miembro del S&P 500 en t (segun los
     eventos de entrada/salida con fecha <= t) y que cotizan en t.
  2. LIQUIDEZ de t: volumen operado promedio (precio x volumen) de los
     63 dias habiles ESTRICTAMENTE anteriores a t. Se queda con el 70%
     mas liquido de ESE dia, sin mirar la liquidez de fechas futuras.
  3. FACTORES de t, solo para el universo liquido de t:
       - Value: BE/ME y EBITDA/EV (ratios point-in-time de la Etapa 7,
         armados con fundamentals publicados hasta t).
       - Momentum 12-1: recalculado aca con precios hasta t - 1 mes,
         ajustado por splits.
     Percentiles calculados SOLO entre las empresas de t.
  4. RANKING de t y seleccion del top 20% (desempate determinista por
     RIC, para que el resultado no dependa del orden de las filas).
  5. PESOS objetivo de t: iguales, o inversa de volatilidad (con la
     volatilidad de los 252 dias habiles anteriores a t).
  6. OPERACIONES: compara la cartera actual contra la cartera objetivo y
     opera SOLO la diferencia, en acciones ENTERAS. Por defecto se ejecuta
     al cierre del dia habil SIGUIENTE a la decision (--execution-lag 1):
     con el cierre de t todavia no se puede operar a ese mismo cierre.
       COMPRA        -> entra al ranking y no se tenia
       VENTA_TOTAL   -> se tenia y salio del ranking
       AUMENTA       -> sigue, compra acciones para volver a su peso
       REDUCE        -> sigue, vende acciones para volver a su peso
       MANTIENE      -> sigue y ya estaba en su peso
     Las acciones enteras se asignan con el metodo del mayor resto
     (nunca excede el efectivo disponible).
  7. RIESGO de t, calculado con informacion hasta t: drawdown a la fecha,
     volatilidad ex-ante de la cartera nueva, VaR 95%, beta contra el
     benchmark, concentracion.

Despues avanza a la fecha siguiente y repite.

PRUEBA DE NO-LOOKAHEAD (--lookahead-test): corre el motor dos veces. En
la segunda ALTERA todos los datos posteriores a una fecha de corte
(precios, volumenes, ratios de Value, eventos de indice, splits,
dividendos). Si el motor no mira el futuro, todas las decisiones y
valores hasta la fecha de corte tienen que ser IDENTICOS en las dos
corridas.

BASE DE PRECIOS (--price-basis auto): antes de empezar, el motor detecta
split por split si los precios del archivo vienen crudos o ya ajustados
por splits futuros. Si vienen ajustados, reconstruye el precio crudo de
cada dia (ver price_basis.py) para que acciones enteras, splits y
dividendos sin ajustar sean coherentes entre si. Ademas chequea si las
acciones del balance (SharesOut) vienen crudas o tambien ajustadas: solo
si vienen crudas el MarketCap de la Etapa 7 (precio ajustado x acciones)
esta mal, y en ese caso corrige BE/ME y EBITDA/EV. Deja
el detalle en price_basis_split_checks.csv y en summary.json.

LIMITACION A DECLARAR: los ratios de Value se toman de la Etapa 7 (no se
recalculan aca desde los estados contables). Su caracter point-in-time
se verifica por separado: el script chequea que cada trimestre usado
haya sido publicado antes de su fecha de rebalanceo.

Salidas en Data/SP500/Processed/WalkForward/<configuracion>/:
    nav_by_rebalance.csv          valor de cartera y resumen de cada fecha
    trades_ledger.csv             cada operacion (compra/venta/ajuste)
    holdings_after_trades.csv     composicion de la cartera tras operar
    selection_audit.csv           universo, liquidez, factores y ranking
    corporate_actions_applied.csv dividendos cobrados y splits aplicados
    risk_by_rebalance.csv         metricas de riesgo point-in-time
    summary.json                  metricas finales y chequeos

Uso:
    python pipeline/41_walk_forward_engine.py
    python pipeline/41_walk_forward_engine.py --weight-value 1.0
    python pipeline/41_walk_forward_engine.py --weighting inverse_vol --cost-bps 25
    python pipeline/41_walk_forward_engine.py --universe-rule since_first_entry
    python pipeline/41_walk_forward_engine.py --lookahead-test --cutoff 2010-01-01
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from price_basis import (after_factor, detect_and_reconstruct, detect_shares_basis, dividend_yield_check,  # noqa: E402
                         find_price_only_events, prices_path)


# ---------------------------------------------------------------------------
# CONFIGURACION
# ---------------------------------------------------------------------------

@dataclass
class Config:
    initial_capital: float = 1_000_000.0
    weight_value: float = 0.5          # 1.0 = Value puro, 0.0 = Momentum puro
    use_be_me: bool = True
    use_ebitda_ev: bool = True
    top_pct: float = 0.20
    liquidity_top_pct: float = 0.70
    liquidity_window: int = 63
    liquidity_min_obs: int = 38
    momentum_max_gap_days: int = 30
    universe_rule: str = "member_at_date"   # o "since_first_entry" (regla original)
    weighting: str = "equal"                # o "inverse_vol"
    vol_window: int = 252
    vol_min_obs: int = 126
    cost_bps: float = 0.0
    execution_lag: int = 1                  # dias habiles entre la decision y la ejecucion
    rebalance_every: int = 1                # 1 = cada trimestre, 2 = semestral, 4 = anual
    monthly: bool = False                   # rebalanceo mensual; los fundamentals igual solo cambian cada trimestre
    value_reprice: bool = True              # en fechas intermedias: fundamentals fijos, precio (ME, EV) actualizado
    max_weight: float = 0.0                 # tope por accion (0 = sin tope); util con pesos por score/rank
    sector_cap: float = 0.40                # tope por sector en la seleccion (0.40 = max 40% de las acciones; 0 = sin tope)

    def label(self) -> str:
        legs = ("BM" if self.use_be_me else "") + ("EV" if self.use_ebitda_ev else "")
        return (f"wv{self.weight_value:.2f}_{legs}_{self.universe_rule}_"
                f"{self.weighting}_cost{self.cost_bps:g}bps_lag{self.execution_lag}"
                + (f"_reb{self.rebalance_every}" if self.rebalance_every > 1 else "")
                + ("_monthly" if self.monthly else "")
                + ("_vfrozen" if (self.monthly and not self.value_reprice) else "")
                + (f"_cap{self.max_weight:g}" if self.max_weight > 0 else "")
                + ("" if abs(self.sector_cap - 0.40) < 1e-9 else
                   ("_sinTopeSector" if self.sector_cap <= 0 else f"_sector{self.sector_cap * 100:g}"))
                + (f"_top{self.top_pct * 100:g}" if abs(self.top_pct - 0.20) > 1e-9 else "")
                + (f"_liq{self.liquidity_top_pct * 100:g}" if abs(self.liquidity_top_pct - 0.70) > 1e-9 else "")
                + (f"_capital{self.initial_capital:.0f}" if abs(self.initial_capital - 1_000_000) > 1e-6 else ""))


def log(msg: str) -> None:
    print(msg, flush=True)


def parse_dates(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, errors="coerce")
    try:
        if d.dt.tz is not None:
            d = d.dt.tz_localize(None)
    except AttributeError:
        pass
    return d.dt.normalize()


def is_true(x) -> bool:
    return str(x).strip().lower() in ("true", "1", "yes")


# ---------------------------------------------------------------------------
# CARGA DE INSUMOS
# ---------------------------------------------------------------------------

def load_prices(path: Path):
    cols = pd.read_csv(path, nrows=0).columns.tolist()
    vol_col = next((c for c in ["Volume", "ACVOL_UNS", "ACVOL_1"] if c in cols), None)
    if vol_col is None:
        vol_col = next((c for c in cols if "vol" in c.lower()), None)
    if vol_col is None:
        raise SystemExit(f"No se encontro columna de volumen en {path}. Columnas: {cols}")
    df = pd.read_csv(path, usecols=["Date", "RIC", "Close", vol_col])
    df = df.rename(columns={vol_col: "Volume"})
    df["Date"] = parse_dates(df["Date"])
    df = df.dropna(subset=["Date", "Close"])
    df = df[df["Close"] > 0]
    df = df.drop_duplicates(["Date", "RIC"], keep="last")
    close = df.pivot(index="Date", columns="RIC", values="Close").sort_index()
    volume = df.pivot(index="Date", columns="RIC", values="Volume").reindex(index=close.index, columns=close.columns)
    return close, volume, vol_col


def load_splits(path: Path) -> dict:
    df = pd.read_csv(path, usecols=["Instrument", "TR.CAEFFECTIVEDATE", "TR.CAADJUSTMENTFACTOR", "TR.CAISRESCINDED"])
    df.columns = ["RIC", "EffectiveDate", "Factor", "IsRescinded"]
    df = df[~df["IsRescinded"].map(is_true)]
    df["EffectiveDate"] = parse_dates(df["EffectiveDate"])
    df["Factor"] = pd.to_numeric(df["Factor"], errors="coerce")
    df = df.dropna(subset=["EffectiveDate", "Factor"])
    df = df[(df["Factor"] > 0) & (df["Factor"] != 1.0)]
    df = df.drop_duplicates(["RIC", "EffectiveDate", "Factor"]).sort_values(["RIC", "EffectiveDate"])
    return {ric: list(zip(g["EffectiveDate"], g["Factor"].astype(float))) for ric, g in df.groupby("RIC")}


def load_dividends(path: Path, with_adjusted: bool = False):
    """Dividendos por accion. Con with_adjusted=True devuelve ademas, por RIC,
    (fecha ex, monto sin ajustar, monto AJUSTADO de LSEG) para poder llevar el
    dividendo a la misma base que el precio (ver rebase_dividends)."""
    cols = pd.read_csv(path, nrows=0).columns
    has_adj = "TR.DIVADJUSTEDGROSS" in cols
    use = ["Instrument", "TR.DIVEXDATE", "TR.DIVUNADJUSTEDGROSS", "TR.DIVORIGINALCURR", "TR.CAISRESCINDED"] + \
          (["TR.DIVADJUSTEDGROSS"] if has_adj else [])
    df = pd.read_csv(path, usecols=use)
    df = df.rename(columns={"Instrument": "RIC", "TR.DIVEXDATE": "ExDate", "TR.DIVUNADJUSTEDGROSS": "Amount",
                            "TR.DIVORIGINALCURR": "Currency", "TR.CAISRESCINDED": "IsRescinded",
                            "TR.DIVADJUSTEDGROSS": "AmountAdj"})
    if "AmountAdj" not in df.columns:
        df["AmountAdj"] = np.nan
    df = df[~df["IsRescinded"].map(is_true)]
    df = df[df["Currency"] == "USD"]
    df["ExDate"] = parse_dates(df["ExDate"])
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df["AmountAdj"] = pd.to_numeric(df["AmountAdj"], errors="coerce")
    df = df.dropna(subset=["ExDate", "Amount"])
    df = df[df["Amount"] > 0]
    df = df.drop_duplicates(["RIC", "ExDate", "Amount"]).sort_values(["RIC", "ExDate"])
    simple = {ric: list(zip(g["ExDate"], g["Amount"].astype(float))) for ric, g in df.groupby("RIC")}
    if not with_adjusted:
        return simple
    full = {ric: list(zip(g["ExDate"], g["Amount"].astype(float), g["AmountAdj"].astype(float)))
            for ric, g in df.groupby("RIC")}
    return simple, full


def rebase_dividends(full: dict, splits_price: dict, basis: dict, close: pd.DataFrame, volume: pd.DataFrame,
                     tol: float = 0.03):
    """Lleva cada dividendo a la MISMA base que el precio crudo reconstruido.

    El archivo de precios y el dividendo AJUSTADO de LSEG estan en la misma
    base (ajustados por TODOS los eventos que LSEG conoce al bajar los datos).
    Nuestro precio crudo = archivo / F(d), con F = splits de NUESTRA lista. Por
    eso el dividendo coherente con nuestro precio es  ajustado / F(fecha ex).
    Si coincide con el sin ajustar (cociente m ~ 1), todo bien. Si no, LSEG
    aplico un ajuste que no esta en nuestra lista:
      - m constante en TODA la historia y ultimo dividendo cerca del final de
        los datos (KLAC x10, BKNG x25: splits de 2026, posteriores a la
        descarga de eventos): falta un split FUTURO; se corrige el NIVEL del
        precio (x m, volumen / m) y se usa el dividendo sin ajustar. Los
        retornos no cambian.
      - m variable (un ajuste en el medio, p.ej. un spin-off que LSEG ajusto en
        el precio): se usa ajustado / F, coherente con nuestro precio.
    Devuelve (dividendos {ric: [(ex, monto)]}, resumen, detalle por RIC)."""
    from price_basis import after_factor
    out, rows = {}, []
    last_price_date = close.index[-1]
    n_rescaled = n_mixed = 0
    for ric, lst in full.items():
        ex = np.array([e for e, _, _ in lst], dtype="datetime64[ns]")
        un = np.array([u for _, u, _ in lst], dtype=float)
        ad = np.array([a for _, _, a in lst], dtype=float)
        if basis.get(ric) != "AJUSTADO" or not np.isfinite(ad).any():
            out[ric] = [(e, u) for e, u, _ in lst]
            continue
        F = after_factor(ex, splits_price.get(ric, []))
        cons = ad / F
        m = un / cons
        ok = np.isfinite(m) & (m > 0)
        if not ok.any():
            out[ric] = [(e, u) for e, u, _ in lst]
            continue
        lm = np.log(m[ok])
        med = float(np.median(lm))
        if abs(med) < np.log(1 + tol) and np.all(np.abs(lm) < np.log(1 + tol)):
            out[ric] = [(e, u) for e, u, _ in lst]          # coherente: dividendo sin ajustar
            continue
        last_div = pd.Timestamp(ex[ok][-1])
        constant = np.all(np.abs(lm - med) < np.log(1 + tol))
        if constant and abs(med) >= np.log(1 + tol) and (last_price_date - last_div).days <= 130 \
                and ric in close.columns:
            k = float(np.exp(med))
            close[ric] = close[ric] * k
            volume[ric] = volume[ric] / k
            out[ric] = [(e, u) for e, u, _ in lst]
            n_rescaled += 1
            rows.append({"RIC": ric, "Tratamiento": "precio x m (split posterior no registrado)", "m": k,
                         "Dividendos": int(ok.sum())})
        else:
            amt = np.where(np.isfinite(cons) & (cons > 0), cons, un)
            out[ric] = [(e, float(a)) for (e, _, _), a in zip(lst, amt)]
            n_mixed += 1
            rows.append({"RIC": ric, "Tratamiento": "dividendo ajustado / F (ajuste intermedio de LSEG)",
                         "m": float(np.exp(med)), "m_min": float(np.exp(lm.min())), "m_max": float(np.exp(lm.max())),
                         "Dividendos": int(ok.sum())})
    detail = pd.DataFrame(rows)
    summ = {"rics_con_dividendos": len(full), "rics_precio_reescalado": n_rescaled,
            "rics_dividendo_ajustado": n_mixed,
            "principales": {r["RIC"]: round(r["m"], 3) for r in sorted(rows, key=lambda r: -abs(np.log(r["m"])))[:12]}}
    return out, summ, detail


def load_pay_dates(ca_dir: Path, dividends: dict):
    """Fecha de PAGO de cada dividendo, por (RIC, fecha ex). El derecho al
    dividendo se define en la fecha ex (quien tiene la accion ese dia lo
    cobra), pero el efectivo llega en la fecha de pago. Se busca:
      1) una columna de fecha de pago en dividends_economic_candidates.csv, o
      2) el archivo dividend_pay_dates.csv (script 47).
    Si no hay fecha de pago para un dividendo, se usa la fecha ex."""
    out = {}
    src = None
    main = ca_dir / "dividends_economic_candidates.csv"
    cols = pd.read_csv(main, nrows=0).columns.tolist()
    pay_col = next((c for c in cols if "PAY" in c.upper() and "DATE" in c.upper()), None)
    if pay_col:
        df = pd.read_csv(main, usecols=["Instrument", "TR.DIVEXDATE", pay_col])
        df.columns = ["RIC", "ExDate", "PayDate"]
        src = f"columna {pay_col}"
    elif (ca_dir / "dividend_pay_dates.csv").exists():
        df = pd.read_csv(ca_dir / "dividend_pay_dates.csv", usecols=["RIC", "ExDate", "PayDate"])
        src = "dividend_pay_dates.csv"
    else:
        df = None
    if df is not None:
        df["ExDate"], df["PayDate"] = parse_dates(df["ExDate"]), parse_dates(df["PayDate"])
        df = df.dropna()
        lag = (df["PayDate"] - df["ExDate"]).dt.days
        df = df[(lag >= 0) & (lag <= 180)]
        out = {(r, e): p for r, e, p in zip(df["RIC"], df["ExDate"], df["PayDate"])}
    n_div = sum(len(v) for v in dividends.values())
    n_hit = sum(1 for r, lst in dividends.items() for e, _ in lst if (r, e) in out)
    lags = [(out[(r, e)] - e).days for r, lst in dividends.items() for e, _ in lst if (r, e) in out]
    return out, {"fuente": src or "no disponible: se usa la fecha ex", "dividendos": n_div,
                 "con_fecha_de_pago": n_hit,
                 "mediana_dias_ex_a_pago": float(np.median(lags)) if lags else None}


def correct_value_ratios(ratios: pd.DataFrame, basis: dict, splits: dict, only_rics=None):
    """La Etapa 7 calculo MarketCap = Precio x Acciones del balance. Si el
    precio venia ajustado por splits FUTUROS, el MarketCap de esa fecha
    queda subestimado (y BE/ME y EBITDA/EV inflados) justo para las
    empresas que despues hicieron splits: eso es informacion del futuro.
    Aca se recalcula con el precio crudo de esa fecha:
        MarketCap_c = MarketCap / F(t)        F(t) = splits con fecha > t
        BE/ME_c     = ComEqTot / MarketCap_c
        EV_c        = EV - MarketCap + MarketCap_c
        EBITDA/EV_c = TTM_EBITDA / EV_c
    Solo para RICs cuyo precio vino ajustado; el resto queda igual."""
    r = ratios.copy()
    F = np.ones(len(r))
    for ric, idx in r.groupby("RIC").groups.items():
        if basis.get(ric) != "AJUSTADO" or not splits.get(ric):
            continue
        if only_rics is not None and ric not in only_rics:
            continue
        F[r.index.get_indexer(idx)] = after_factor(r.loc[idx, "RebalanceDate"].to_numpy(dtype="datetime64[ns]"), splits[ric])
    chg = ~np.isclose(F, 1.0)
    mc_c = r["MarketCap"] / F
    be_me_c = np.where((r["ComEqTot"] > 0) & (mc_c > 0), r["ComEqTot"] / mc_c, np.nan)
    ev_c = r["EV"] - r["MarketCap"] + mc_c
    eb_ev_c = np.where((r["TTM_EBITDA"] > 0) & (ev_c > 0), r["TTM_EBITDA"] / ev_c, np.nan)
    before_be, before_ev = r["BE_ME"].copy(), r["EBITDA_EV"].copy()
    r.loc[chg, "BE_ME"] = be_me_c[chg]
    r.loc[chg, "EBITDA_EV"] = eb_ev_c[chg]
    r.loc[chg, "MarketCap"] = mc_c[chg]
    r.loc[chg, "EV"] = ev_c[chg]
    summ = {
        "aplicada": True,
        "filas_totales": int(len(r)),
        "filas_corregidas": int(chg.sum()),
        "rics_afectados": int(r.loc[chg, "RIC"].nunique()),
        "mediana_factor_de_correccion_BE_ME": float(np.median(F[chg])) if chg.any() else None,
        "BE_ME_medio_antes_en_filas_corregidas": float(before_be[chg].mean()) if chg.any() else None,
        "BE_ME_medio_despues_en_filas_corregidas": float(r.loc[chg, "BE_ME"].mean()) if chg.any() else None,
        "EBITDA_EV_medio_antes_en_filas_corregidas": float(before_ev[chg].mean()) if chg.any() else None,
        "EBITDA_EV_medio_despues_en_filas_corregidas": float(r.loc[chg, "EBITDA_EV"].mean()) if chg.any() else None,
    }
    return r, summ


def check_market_cap(ratios: pd.DataFrame, mc_path: Path, close: pd.DataFrame, splits: dict,
                     lo: float = 0.67, hi: float = 1.5):
    """Contrasta el valor de mercado de la Etapa 7 (precio x acciones del
    balance) contra el de LSEG (TR.CompanyMarketCap, script 51).
    Para cada (RIC, fecha de fundamentals q):
      - toma el dato LSEG del ultimo fin de mes <= dia de decision de q
        (como maximo 45 dias antes; nunca posterior),
      - lo lleva al precio del dia de decision (x variacion de precio, ajustada por splits),
      - si el cociente LSEG / Etapa 7 sale de [0,67 ; 1,5], usa el de LSEG y
        recalcula EV, BE/ME y EBITDA/EV.
    Tambien completa el valor de mercado cuando la Etapa 7 no lo tenia."""
    mc = pd.read_csv(mc_path)
    mc["Date"] = parse_dates(mc["Date"])
    mc = mc.dropna().sort_values(["RIC", "Date"])
    by = {r: (g["Date"].to_numpy(dtype="datetime64[ns]"), g["MarketCapLSEG"].to_numpy(dtype=float))
          for r, g in mc.groupby("RIC")}
    cal = close.index
    r = ratios.copy()
    n = len(r)
    mc_l = np.full(n, np.nan)
    for ric, idx in r.groupby("RIC").groups.items():
        if ric not in by or ric not in close.columns:
            continue
        d_l, v_l = by[ric]
        col = close[ric]
        pos_rows = r.index.get_indexer(idx)
        for j, q in zip(pos_rows, r.loc[idx, "RebalanceDate"]):
            pq = cal.searchsorted(q, side="right") - 1
            if pq < 0:
                continue
            tq = cal[pq]
            k = np.searchsorted(d_l, np.datetime64(tq), side="right") - 1
            if k < 0 or (np.datetime64(tq) - d_l[k]) > np.timedelta64(45, "D"):
                continue
            m = pd.Timestamp(d_l[k])
            pm = cal.searchsorted(m, side="right") - 1
            if pm < 0:
                continue
            p_t, p_m = col.iat[pq], col.iat[pm]
            if not (p_t > 0 and p_m > 0):
                continue
            f = np.prod([fac for dd, fac in splits.get(ric, []) if cal[pm] < dd <= tq]) if splits.get(ric) else 1.0
            mc_l[j] = v_l[k] * (p_t / p_m) / f
    ours = r["MarketCap"].to_numpy(dtype=float, copy=True)
    ratio = mc_l / ours
    have = ~np.isnan(mc_l)
    agree_mask = have & ~np.isnan(ratio)
    med = float(np.nanmedian(ratio[agree_mask])) if agree_mask.any() else np.nan
    summ = {"aplicada": False, "filas": int(n), "filas_con_dato_LSEG": int(have.sum()),
            "mediana_cociente_LSEG_sobre_Etapa7": med}
    if not agree_mask.any() or not (0.8 < med < 1.25):
        summ["motivo"] = ("la mediana del cociente no es ~1: posible diferencia de unidades entre LSEG y la Etapa 7; "
                          "no se aplica la correccion (revisar)")
        return r, summ, pd.DataFrame()
    # LSEG muchisimo MAS CHICO que la Etapa 7 (< 5%) es mas probable que sea un error del dato LSEG:
    # no se sabe cual de los dos esta bien, asi que esa fila queda sin Value
    doubtful = have & ~np.isnan(ratio) & (ratio < 0.05)
    r.loc[doubtful, ["BE_ME", "EBITDA_EV"]] = np.nan
    replace = have & ~doubtful & (np.isnan(ratio) | (ratio < lo) | (ratio > hi))
    fill = replace & np.isnan(ours)
    fix = replace & ~np.isnan(ours)
    old_be, old_ev = r["BE_ME"].copy(), r["EBITDA_EV"].copy()
    new_mc = np.where(replace, mc_l, ours)
    ev_base = r["EV"] - r["MarketCap"]                                   # deuda + interes minoritario - caja
    if {"DebtTot", "CashSTInvstTot"}.issubset(r.columns):
        mi = r["MinIntr"].fillna(0.0) if "MinIntr" in r.columns else 0.0
        ev_base = ev_base.fillna(r["DebtTot"] - r["CashSTInvstTot"] + mi)
    new_ev = np.where(replace, ev_base + new_mc, r["EV"])
    be = np.where((r["ComEqTot"] > 0) & (new_mc > 0), r["ComEqTot"] / new_mc, np.nan)
    eb = np.where((r["TTM_EBITDA"] > 0) & (new_ev > 0), r["TTM_EBITDA"] / new_ev, np.nan)
    r.loc[replace, "BE_ME"] = be[replace]
    r.loc[replace, "EBITDA_EV"] = eb[replace]
    r.loc[replace, "MarketCap"] = new_mc[replace]
    r.loc[replace, "EV"] = new_ev[replace]
    r["_LSEGVerificado"] = have & ~doubtful        # el valor de mercado de esta fila quedo contrastado con LSEG
    detail = pd.DataFrame({"RIC": r["RIC"], "RebalanceDate": r["RebalanceDate"], "MarketCap_Etapa7": ours,
                           "MarketCap_LSEG": mc_l, "Cociente": ratio, "BE_ME_antes": old_be, "BE_ME_despues": r["BE_ME"],
                           "EBITDA_EV_antes": old_ev, "EBITDA_EV_despues": r["EBITDA_EV"]})[replace]
    top = detail.groupby("RIC").agg(filas=("Cociente", "size"), cociente_mediano=("Cociente", "median")) \
                .sort_values("filas", ascending=False).head(10)
    years = r["RebalanceDate"].dt.year
    cov = {}
    for a_, z_ in ((1995, 1999), (2000, 2004), (2005, 2009), (2010, 2014), (2015, 2019), (2020, 2025)):
        m_ = ((years >= a_) & (years <= z_)).to_numpy()
        if m_.any():
            cov[f"{a_}-{z_}"] = {"con_dato_LSEG": round(float(have[m_].mean()), 3),
                                 "corregidas": round(float(replace[m_].mean()), 3)}
    summ.update({"aplicada": True, "filas_corregidas": int(fix.sum()), "filas_completadas_sin_dato_previo": int(fill.sum()),
                 "filas_sin_value_por_dato_LSEG_dudoso": int(doubtful.sum()), "cobertura_por_periodo": cov,
                 "rics_afectados": int(detail["RIC"].nunique()),
                 "principales": {k: {"filas": int(v.filas), "cociente_mediano": float(v.cociente_mediano)}
                                 for k, v in top.iterrows()}})
    return r, summ, detail


def turnover_sanity(ratios: pd.DataFrame, close: pd.DataFrame, volume: pd.DataFrame,
                    hi: float = 6.0, lo: float = 1 / 6.0, window: int = 63, min_obs: int = 38):
    """Control del valor de mercado SIN depender de LSEG (sirve para las
    empresas deslistadas, donde LSEG no tiene el dato historico).

    Rotacion anual = volumen operado promedio en USD (63 dias ESTRICTAMENTE
    anteriores al dia de decision) x 252 / valor de mercado. Se compara con
    la mediana de todas las empresas en esa misma fecha. Si el valor de
    mercado esta 10 veces mal (como AT&T o WorldCom en 1998-99), la rotacion
    relativa da 10 veces lo normal. Filas con rotacion relativa > hi o < lo,
    que NO hayan sido verificadas contra LSEG, quedan sin Value (no se adivina
    el valor correcto). Solo usa informacion disponible a la fecha.
    Nota: precio x volumen no depende de la base de splits (si el precio se
    divide por F, el volumen se multiplica por F)."""
    r = ratios.copy()
    dv = (close * volume).rolling(window, min_periods=min_obs).mean().shift(1)
    cal = close.index
    pos = cal.searchsorted(r["RebalanceDate"].to_numpy(dtype="datetime64[ns]"), side="right") - 1
    col_idx = pd.Index(close.columns).get_indexer(r["RIC"])
    arr = dv.to_numpy()
    addv = np.full(len(r), np.nan)
    okp = (pos >= 0) & (col_idx >= 0)
    addv[okp] = arr[pos[okp], col_idx[okp]]
    to = addv * 252.0 / r["MarketCap"].to_numpy(dtype=float)
    to[~np.isfinite(to) | (to <= 0)] = np.nan
    r["_Rotacion"] = to
    med = r.groupby("RebalanceDate")["_Rotacion"].transform("median")
    rel = r["_Rotacion"] / med
    verified = r["_LSEGVerificado"].fillna(False).astype(bool) if "_LSEGVerificado" in r.columns \
        else pd.Series(False, index=r.index)
    flag = rel.notna() & ((rel > hi) | (rel < lo)) & ~verified & (r["BE_ME"].notna() | r["EBITDA_EV"].notna())
    detail = r.loc[flag, ["RIC", "RebalanceDate", "MarketCap", "BE_ME", "EBITDA_EV", "_Rotacion"]].copy()
    detail["RotacionRelativa"] = rel[flag]
    detail["ADDV63"] = addv[flag.to_numpy()]
    r.loc[flag, ["BE_ME", "EBITDA_EV", "MarketCap", "EV"]] = np.nan
    q = rel.dropna()
    summ = {"umbral_alto": hi, "umbral_bajo": round(lo, 4), "filas_con_rotacion": int(len(q)),
            "percentiles_rotacion_relativa": {k: round(float(q.quantile(v)), 2) for k, v in
                                              (("p1", .01), ("p50", .5), ("p99", .99), ("p99.9", .999))} if len(q) else {},
            "filas_sin_value": int(flag.sum()), "por_rotacion_alta": int((flag & (rel > hi)).sum()),
            "por_rotacion_baja": int((flag & (rel < lo)).sum()), "rics_afectados": int(detail["RIC"].nunique()),
            "principales": detail.groupby("RIC").size().sort_values(ascending=False).head(10).to_dict()}
    return r.drop(columns=["_Rotacion"]), summ, detail.sort_values("RotacionRelativa", ascending=False)


def consistency_check(ratios: pd.DataFrame, close: pd.DataFrame, splits_price: dict, rescale: dict,
                      band: float = 1.5):
    """Control de COHERENCIA interna del valor de mercado de la Etapa 7:
        MarketCap  vs  precio crudo del dia de decision x acciones del balance
    (las acciones pueden venir en base cruda o ajustada por splits
    posteriores; se toma la base que mejor coincide). Si ni asi coinciden
    dentro de [1/band, band], el valor de mercado o las acciones estan mal
    (AT&T 1999: MarketCap 8.000 M cuando precio x acciones da ~150.000 M;
    Eaton 1997; WorldCom 1998-99; Sun 1997). Las filas YA verificadas contra
    LSEG se respetan (Berkshire: el MarketCap esta bien y las acciones del
    balance vienen en "equivalente clase A"). Las demas quedan sin Value."""
    from price_basis import after_factor
    r = ratios.copy()
    if "SharesOut" not in r.columns:
        return r, {"aplicado": False, "motivo": "falta SharesOut"}, pd.DataFrame()
    cal = close.index
    pos = cal.searchsorted(r["RebalanceDate"].to_numpy(dtype="datetime64[ns]"), side="right") - 1
    col_idx = pd.Index(close.columns).get_indexer(r["RIC"])
    arr = close.ffill(limit=5).to_numpy()
    px = np.full(len(r), np.nan)
    okp = (pos >= 0) & (col_idx >= 0)
    px[okp] = arr[pos[okp], col_idx[okp]]
    px = px / r["RIC"].map(rescale).fillna(1.0).to_numpy()     # misma base que la Etapa 7
    F = np.ones(len(r))
    for ric, idx in r.groupby("RIC").groups.items():
        lst = splits_price.get(ric)
        if lst:
            ii = r.index.get_indexer(idx)
            F[ii] = after_factor(r.loc[idx, "RebalanceDate"].to_numpy(dtype="datetime64[ns]"), lst)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = r["MarketCap"].to_numpy(dtype=float) / (px * r["SharesOut"].to_numpy(dtype=float))
        a, b = np.abs(np.log(k)), np.abs(np.log(k / F))
        esc = np.where(a <= b, k, k / F)
        bad = np.isfinite(esc) & (esc > 0) & (np.abs(np.log(np.where(esc > 0, esc, 1.0))) > np.log(band))
    verified = r["_LSEGVerificado"].fillna(False).astype(bool).to_numpy() if "_LSEGVerificado" in r.columns \
        else np.zeros(len(r), bool)
    has_val = (r["BE_ME"].notna() | r["EBITDA_EV"].notna()).to_numpy()
    flag = bad & ~verified & has_val
    detail = r.loc[flag, ["RIC", "RebalanceDate", "MarketCap", "SharesOut", "BE_ME", "EBITDA_EV"]].copy()
    detail["PrecioCrudo"] = px[flag]
    detail["MarketCap_sobre_PrecioPorAcciones"] = esc[flag]
    r.loc[flag, ["BE_ME", "EBITDA_EV", "MarketCap", "EV"]] = np.nan
    summ = {"banda": band, "filas_chequeadas": int(np.isfinite(esc).sum()),
            "incoherentes_pero_verificadas_por_LSEG_(se_respetan)": int((bad & verified).sum()),
            "filas_sin_value": int(flag.sum()), "rics_afectados": int(detail["RIC"].nunique()),
            "principales": detail.groupby("RIC").size().sort_values(ascending=False).head(10).to_dict()}
    return r, summ, detail


def class_groups(rics, names: dict) -> dict:
    """Agrupa las distintas CLASES de acciones de una misma empresa
    (GOOG/GOOGL, CMCSA/CMCSK, DISCA/DISCK, FOX/FOXA, NWS/NWSA, BRKa/BRKb...).
    Dos RICs son clases de la misma empresa si su codigo difiere solo en una
    letra de clase final (A, B, C, K, L) y el nombre empieza con la misma
    palabra. RICs viejos y nuevos con el mismo codigo (T.N y T.N^K05) NO se
    agrupan: son empresas distintas. Devuelve {RIC: clave de empresa}."""
    import re as _re
    cls = set("ABCKLab")

    def root(r):
        return str(r).split("^")[0].split(".")[0]

    stop = {"the", "new", "inc", "corp", "corporation", "co", "company", "ltd", "plc", "llc", "holdings", "holding",
            "group", "class", "cl", "series", "ser", "a", "b", "c", "k", "l", "shares", "common", "stock"}

    def first_word(r):
        # nombre completo normalizado (sin "Inc", "Corp", "Class A"...): Yum Brands y Yum China,
        # o Apollo Global y Apollo Education, NO son la misma empresa
        s = _re.sub(r"[^a-z0-9 ]", " ", str(names.get(r, "")).lower()).split()
        return " ".join(w for w in s if w not in stop)

    by_root = {}
    for r in rics:
        by_root.setdefault(root(r), []).append(r)
    parent = {r: r for r in rics}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    roots = list(by_root)
    for ro in roots:
        cands = set()
        if len(ro) >= 3 and ro[-1] in cls:
            cands.add(ro[:-1])                                        # GOOGL -> GOOG, FOXA -> FOX
            cands.update(ro[:-1] + c for c in cls if c != ro[-1])     # CMCSA -> CMCSK, BRKa -> BRKb
        for c2 in cands:
            if c2 in by_root and len(c2) >= 2:
                for a in by_root[ro]:
                    for b in by_root[c2]:
                        if first_word(a) and first_word(a) == first_word(b):
                            union(a, b)
    groups = {}
    for r in rics:
        groups.setdefault(find(r), []).append(r)
    return {r: k for k, members in groups.items() if len(members) > 1 for r in members}


def plausibility_and_financials(ratios: pd.DataFrame, sector_path: Path, max_be_me: float, max_ebitda_ev: float,
                                exclude_fin_ev: bool):
    """Red de seguridad: ratios economicamente imposibles quedan afuera, y en
    financieras (bancos, aseguradoras) no se usa EBITDA/EV: los depositos
    funcionan como deuda y el EV no tiene sentido. Para ellas Value = solo BE/ME."""
    r = ratios.copy()
    b = r["BE_ME"] > max_be_me
    e = r["EBITDA_EV"] > max_ebitda_ev
    r.loc[b, "BE_ME"] = np.nan
    r.loc[e, "EBITDA_EV"] = np.nan
    summ = {"BE_ME_mayor_a": max_be_me, "BE_ME_excluidos": int(b.sum()),
            "EBITDA_EV_mayor_a": max_ebitda_ev, "EBITDA_EV_excluidos": int(e.sum())}
    if exclude_fin_ev:
        if sector_path.exists():
            sec = pd.read_csv(sector_path)
            col = next((c for c in sec.columns if "SECTOR" in c.upper()), None)
            fin = set(sec.loc[sec[col].astype(str).str.strip().str.lower() == "financials", "RIC"]) if col else set()
            m = r["RIC"].isin(fin) & r["EBITDA_EV"].notna()
            r.loc[r["RIC"].isin(fin), "EBITDA_EV"] = np.nan
            summ.update({"financieras_sin_EBITDA_EV": int(len(fin)), "filas_EBITDA_EV_financieras_excluidas": int(m.sum()),
                         "nota_sector": "sector GICS ACTUAL (no point-in-time)"})
        else:
            summ["financieras"] = "no se encontro el archivo de sectores (script 18); no se excluyen"
    return r, summ


class Inputs:
    def __init__(self, root: Path, price_basis: str = "auto", value_correction: str = "auto",
                 value_quality: bool = True, exclude_fin_ev: bool = False,
                 max_be_me: float = 10.0, max_ebitda_ev: float = 1.0, distributions: bool = True):
        p = root / "Processed"
        self.root = root

        log("Cargando precios diarios (puede tardar)...")
        close_file, volume_file, self.volume_source = load_prices(prices_path(root))
        log(f"  {close_file.shape[1]} RICs, {close_file.shape[0]} dias. Volumen tomado de la columna '{self.volume_source}'.")

        log("Cargando splits, dividendos, tasa libre de riesgo y cronograma...")
        splits_all = load_splits(p / "CorporateActions" / "capital_adjustment_candidates.csv")
        self.dividends, div_full = load_dividends(p / "CorporateActions" / "dividends_economic_candidates.csv",
                                                  with_adjusted=True)
        self.div_paydate, self.paydate_summary = load_pay_dates(p / "CorporateActions", self.dividends)
        log("  Fecha de pago de dividendos: " + json.dumps(self.paydate_summary, ensure_ascii=False))

        # ajustes "solo de precio" (el proveedor ajusto el pasado pero el precio de mercado no cambio):
        # para reconstruir el precio crudo se usan en la fecha del salto del archivo; para la
        # tenencia NO existen (no se multiplican las acciones)
        price_only = find_price_only_events(close_file, splits_all) if price_basis != "raw" else {}
        splits_price, self.splits = {}, {}
        for ric, lst in splits_all.items():
            po = {(pd.Timestamp(e), f): jd for e, f, jd in price_only.get(ric, [])}
            splits_price[ric] = sorted([(po.get((pd.Timestamp(e), f), e), f) for e, f in lst], key=lambda x: x[0])
            self.splits[ric] = [(e, f) for e, f in lst if (pd.Timestamp(e), f) not in po]
        self.splits = {r: v for r, v in self.splits.items() if v}
        self.splits_price = splits_price
        self.price_only_events = pd.DataFrame([{"RIC": r, "FechaEfectiva": e, "Factor": f, "FechaSaltoArchivo": jd}
                                               for r, lst in price_only.items() for e, f, jd in lst])

        log(f"Detectando si los precios vienen crudos o ya ajustados por splits (modo '{price_basis}')...")
        (self.close, self.volume, self.split_checks,
         self.basis_summary, self.basis) = detect_and_reconstruct(close_file, volume_file, splits_price, price_basis)
        self.basis_summary["ajustes_solo_de_precio"] = {
            "eventos": int(len(self.price_only_events)),
            "detalle": [f"{r.RIC} {pd.Timestamp(r.FechaEfectiva).date()} x{r.Factor:g}"
                        for r in self.price_only_events.itertuples()][:15]}
        # dividendos en la MISMA base que el precio crudo (y nivel de precio corregido si falta un split futuro)
        self.dividends, self.dividend_basis_summary, self.dividend_basis_detail = rebase_dividends(
            div_full, splits_price, self.basis, self.close, self.volume)
        self.basis_summary["base_de_dividendos"] = self.dividend_basis_summary
        self.price_rescale = {} if not len(self.dividend_basis_detail) else {
            r.RIC: float(r.m) for r in self.dividend_basis_detail.itertuples() if str(r.Tratamiento).startswith("precio")}
        self.basis_summary["chequeo_dividendos"] = dividend_yield_check(close_file, self.close, self.dividends)
        log(json.dumps(self.basis_summary, indent=2, ensure_ascii=False))
        self._value_correction = value_correction

        tb = pd.read_csv(p / "RiskFree" / "tbill_3m_daily.csv")
        tb["Date"] = parse_dates(tb["Date"])
        tb = tb.dropna(subset=["Date", "TBill3M_AnnualPct"]).sort_values("Date")
        self.tbill_dates = tb["Date"].to_numpy(dtype="datetime64[ns]")
        self.tbill_rates = tb["TBill3M_AnnualPct"].to_numpy(dtype=float) / 100.0

        sch = pd.read_csv(p / "Fundamentals" / "rebalance_schedule_60d.csv", usecols=["RebalanceDate"])
        self.schedule = sorted(parse_dates(sch["RebalanceDate"]).dropna().unique())
        self.schedule = [pd.Timestamp(d) for d in self.schedule]

        log("Cargando ratios de Value point-in-time (Etapa 7)...")
        rpath = p / "Fundamentals" / "fundamental_ratios_by_rebalance.csv"
        extra = ["MarketCap", "EV", "ComEqTot", "TTM_EBITDA", "SharesOut"]
        rcols = pd.read_csv(rpath, nrows=0).columns
        ratios = pd.read_csv(rpath, usecols=lambda c: c in ["RIC", "RebalanceDate", "BE_ME", "EBITDA_EV",
                                                             "DebtTot", "CashSTInvstTot", "MinIntr"] + extra)
        ratios["RebalanceDate"] = parse_dates(ratios["RebalanceDate"])
        ratios = ratios.drop_duplicates(["RIC", "RebalanceDate"], keep="last")
        self.value_correction_summary = {"aplicada": False, "modo": self._value_correction}
        self.shares_checks = pd.DataFrame()
        has_cols = all(c in rcols for c in extra)
        if self._value_correction != "off" and not has_cols:
            self.value_correction_summary["motivo"] = "faltan columnas MarketCap/EV/ComEqTot/TTM_EBITDA/SharesOut en la Etapa 7"
            log("  AVISO: no se pudo evaluar la correccion de Value (" + self.value_correction_summary["motivo"] + ")")
        elif self._value_correction != "off":
            self.shares_checks, sh = detect_shares_basis(ratios, self.splits)
            self.value_correction_summary["base_SharesOut"] = sh
            log("  Base de SharesOut (acciones del balance): " + json.dumps(sh, ensure_ascii=False))
            # decision por empresa: cada RIC sigue lo que muestran SUS splits;
            # los RICs sin evidencia propia siguen la conclusion general
            only = None
            if self._value_correction == "auto":
                per_ric = {}
                if len(self.shares_checks):
                    cnt = self.shares_checks.groupby("RIC")["Basis"].value_counts().unstack(fill_value=0)
                    for ric, row in cnt.iterrows():
                        c, a = int(row.get("CRUDO", 0)), int(row.get("AJUSTADO", 0))
                        if c != a:
                            per_ric[ric] = "CRUDO" if c > a else "AJUSTADO"
                default = sh["conclusion"]
                only = {ric for ric in self.splits if per_ric.get(ric, default) == "CRUDO"}
                sh["rics_con_SharesOut_CRUDO_propio"] = sum(1 for v in per_ric.values() if v == "CRUDO")
                sh["rics_con_SharesOut_AJUSTADO_propio"] = sum(1 for v in per_ric.values() if v == "AJUSTADO")
            apply = self._value_correction == "on" or bool(only)
            if apply:
                ratios, corr = correct_value_ratios(ratios, self.basis, self.splits_price, only)
                self.value_correction_summary.update(corr)
                log("  Correccion de Value APLICADA: " + json.dumps(corr, ensure_ascii=False))
            else:
                self.value_correction_summary["motivo"] = (
                    "SharesOut tambien viene ajustado por splits: precio ajustado x acciones ajustadas = MarketCap correcto, no se corrige"
                    if sh["conclusion"] == "AJUSTADO" else
                    "no hay evidencia suficiente sobre SharesOut; se usan los ratios de la Etapa 7 sin corregir (forzar con --value-correction on)")
                log("  Correccion de Value NO aplicada: " + self.value_correction_summary["motivo"])
        # ---- control de calidad de Value: valor de mercado LSEG + plausibilidad + financieras
        self.value_quality_summary = {"aplicado": bool(value_quality)}
        self.mc_detail = pd.DataFrame()
        self.turnover_detail = pd.DataFrame()
        self.consistency_detail = pd.DataFrame()
        if value_quality and all(c in ratios.columns for c in ["MarketCap", "EV", "ComEqTot", "TTM_EBITDA"]):
            mc_path = p / "Fundamentals" / "market_cap_monthly_lseg.csv"
            if mc_path.exists():
                ratios, mcs, self.mc_detail = check_market_cap(ratios, mc_path, self.close, self.splits)
                self.value_quality_summary["valor_de_mercado_LSEG"] = mcs
                log("  Control del valor de mercado contra LSEG: " + json.dumps(
                    {k: v for k, v in mcs.items() if k != "principales"}, ensure_ascii=False))
                if mcs.get("principales"):
                    log("    principales corregidas: " + ", ".join(
                        f"{k} ({v['filas']} fechas, x{v['cociente_mediano']:.1f})" for k, v in list(mcs["principales"].items())[:6]))
            else:
                self.value_quality_summary["valor_de_mercado_LSEG"] = "no disponible (correr el script 51)"
                log("  AVISO: sin market_cap_monthly_lseg.csv (script 51): no se controla el valor de mercado")
            ratios, tos, self.turnover_detail = turnover_sanity(ratios, self.close, self.volume)
            self.value_quality_summary["rotacion_implausible"] = tos
            log("  Control por rotacion (valor de mercado imposible para el volumen operado): " + json.dumps(
                {k: v for k, v in tos.items() if k != "principales"}, ensure_ascii=False))
            if tos.get("principales"):
                log("    principales: " + ", ".join(f"{k} ({v})" for k, v in list(tos["principales"].items())[:8]))
            ratios, cos, self.consistency_detail = consistency_check(ratios, self.close, self.splits_price,
                                                                     getattr(self, "price_rescale", {}))
            self.value_quality_summary["coherencia_precio_x_acciones"] = cos
            log("  Coherencia valor de mercado vs precio x acciones del balance: " + json.dumps(
                {k: v for k, v in cos.items() if k != "principales"}, ensure_ascii=False))
            if cos.get("principales"):
                log("    principales: " + ", ".join(f"{k} ({v})" for k, v in list(cos["principales"].items())[:8]))
            sec_path = p / "SectorHistory" / "current_sector_snapshot_full_universe.csv"
            if not sec_path.exists():
                alt = list(p.rglob("current_sector_snapshot_full_universe.csv"))
                sec_path = alt[0] if alt else sec_path
            ratios, pls = plausibility_and_financials(ratios, sec_path, max_be_me, max_ebitda_ev, exclude_fin_ev)
            self.value_quality_summary["plausibilidad_y_financieras"] = pls
            log("  Plausibilidad y financieras: " + json.dumps(pls, ensure_ascii=False))
        keep_cols = [c for c in ["BE_ME", "EBITDA_EV", "MarketCap", "EV", "ComEqTot", "TTM_EBITDA", "SharesOut"]
                     if c in ratios.columns]
        self.ratios = {pd.Timestamp(d): g.set_index("RIC")[keep_cols]
                       for d, g in ratios.groupby("RebalanceDate")}

        log("Cargando membership del indice...")
        ev = pd.read_csv(p / "Membership" / "membership_events.csv", usecols=["RIC", "EventDate", "EventType"])
        ev["EventDate"] = parse_dates(ev["EventDate"])
        ev["EventType"] = ev["EventType"].astype(str).str.upper()
        self.events = ev.dropna(subset=["EventDate"])

        uni = pd.read_csv(p / "Membership" / "research_universe_1995_2025.csv", usecols=["RIC", "FirstEligibleDate"])
        uni["FirstEligibleDate"] = parse_dates(uni["FirstEligibleDate"])
        self.universe = uni.dropna(subset=["FirstEligibleDate"])

        sm_path = p / "SecurityMaster" / "security_master.csv"
        # sector ACTUAL de cada empresa (script 52), solo para el tope por sector
        self.sectors = {}
        sec_files = [p / "SectorHistory" / "current_sector_snapshot_full_universe.csv"]
        for sp_ in sec_files:
            if sp_.exists():
                sdf = pd.read_csv(sp_)
                scol = "SectorArmonizado" if "SectorArmonizado" in sdf.columns else \
                    next((c for c in sdf.columns if "SECTOR" in c.upper()), None)
                if scol:
                    sdf = sdf.dropna(subset=[scol])
                    self.sectors = dict(zip(sdf["RIC"], sdf[scol].astype(str)))
        self.names = {}
        if sm_path.exists():
            sm = pd.read_csv(sm_path, usecols=["RIC", "Name"])
            self.names = dict(zip(sm["RIC"], sm["Name"]))
        # clases de acciones de una misma empresa: solo se puede elegir una por fecha
        self.company = class_groups(list(close_file.columns), self.names)
        grp = {}
        for r_, k_ in self.company.items():
            grp.setdefault(k_, []).append(r_)
        self.class_summary = {"empresas_con_varias_clases": len(grp),
                              "grupos": sorted(", ".join(sorted(v)) for v in grp.values())}
        log("Clases de acciones de una misma empresa (se elige solo una por fecha): "
            + "; ".join(self.class_summary["grupos"][:20]))

        self.benchmark = None
        bm_path = p / "Benchmark" / "spxtr_daily.csv"
        if bm_path.exists():
            bm = pd.read_csv(bm_path)
            bm["Date"] = parse_dates(bm["Date"])
            self.benchmark = bm.dropna(subset=["Date", "SPXTR_Level"]).set_index("Date")["SPXTR_Level"].sort_index()

        if distributions:
            self.load_distributions(p / "CorporateActions" / "distribution_checks.csv")
        else:
            self.distributions, self.distribution_summary = pd.DataFrame(), {"archivo": "no usado"}

        self.build_derived()

    def load_distributions(self, path: Path, min_gap: float = 0.10):
        """SPIN-OFFS y otras distribuciones que el proveedor NO ajusto en el
        precio (3Com/Palm 2000, AMR/Sabre 2000...): el precio cae, pero el
        accionista recibe acciones de la empresa separada. El script 54 baja
        de LSEG el RETORNO TOTAL de esos dias. Si el retorno total supera al
        retorno de precio en mas de min_gap, se registra un ajuste
            factor = (1 + retorno de precio) / (1 + retorno total)
        que se trata igual que un split: la cantidad de acciones se divide por
        el factor y el valor de la tenencia sigue al retorno total (el valor
        recibido se reinvierte en la misma accion, como en las series
        ajustadas del proveedor y en CRSP)."""
        self.distributions = pd.DataFrame()
        self.distribution_summary = {"archivo": "no disponible (correr el script 54)"}
        if not path.exists():
            return
        d = pd.read_csv(path)
        need = {"RIC", "Date", "TotalReturnLSEG"}
        if not need.issubset(d.columns):
            self.distribution_summary = {"archivo": f"faltan columnas {need - set(d.columns)}"}
            return
        d["Date"] = parse_dates(d["Date"])
        d["TotalReturnLSEG"] = pd.to_numeric(d["TotalReturnLSEG"], errors="coerce")
        d = d.dropna(subset=["Date", "TotalReturnLSEG"])
        rows = []
        cal = self.close.index
        for r in d.itertuples():
            if r.RIC not in self.close.columns:
                continue
            i = cal.searchsorted(r.Date)
            if i <= 0 or i >= len(cal) or cal[i] != r.Date:
                continue
            p0, p1 = self.close[r.RIC].iat[i - 1], self.close[r.RIC].iat[i]
            if not (p0 > 0 and p1 > 0):
                continue
            if any(abs((pd.Timestamp(e) - r.Date).days) <= 3 for e, _ in self.splits.get(r.RIC, [])):
                continue
            pr = p1 / p0 - 1.0
            tr = float(r.TotalReturnLSEG)
            if tr - pr > min_gap and tr > -0.95:
                f = (1.0 + pr) / (1.0 + tr)
                rows.append({"RIC": r.RIC, "Fecha": r.Date, "RetornoPrecio": pr, "RetornoTotalLSEG": tr, "Factor": f})
                self.splits.setdefault(r.RIC, []).append((r.Date, f))
                self.splits[r.RIC].sort(key=lambda x: x[0])
        self.distributions = pd.DataFrame(rows)
        self.distribution_summary = {"eventos_revisados": int(len(d)), "distribuciones_aplicadas": len(rows),
                                     "ejemplos": [f"{x['RIC']} {x['Fecha'].date()} precio {x['RetornoPrecio']:+.0%} / "
                                                  f"total {x['RetornoTotalLSEG']:+.0%}" for x in rows[:12]]}
        log("Distribuciones (spin-offs) no ajustadas en el precio: " + json.dumps(self.distribution_summary,
                                                                                  ensure_ascii=False))

    def build_derived(self):
        """Estructuras auxiliares derivadas de los insumos (se reconstruyen
        si los insumos se alteran, por ejemplo en la prueba de lookahead)."""
        self.calendar = self.close.index

        self.valid = {}
        for ric in self.close.columns:
            s = self.close[ric].dropna()
            if len(s):
                self.valid[ric] = (s.index.to_numpy(dtype="datetime64[ns]"), s.to_numpy(dtype=float))

        ev = self.events.sort_values(["RIC", "EventDate"], kind="mergesort")
        self.event_lists = {
            ric: (g["EventDate"].to_numpy(dtype="datetime64[ns]"), g["EventType"].str.startswith("J").to_numpy())
            for ric, g in ev.groupby("RIC")
        }

        # retornos diarios ajustados por splits (para volatilidad y riesgo)
        ret = self.close.pct_change(fill_method=None)
        arr = ret.to_numpy(copy=True)
        col_pos = {c: i for i, c in enumerate(self.close.columns)}
        for ric, lst in self.splits.items():
            j = col_pos.get(ric)
            if j is None:
                continue
            for eff, fac in lst:
                i = self.calendar.searchsorted(eff)
                if i < len(self.calendar) and (self.calendar[i] - eff).days <= 5 and not np.isnan(arr[i, j]):
                    arr[i, j] = (1.0 + arr[i, j]) / fac - 1.0
        self.adj_ret = pd.DataFrame(arr, index=self.calendar, columns=self.close.columns)

        self.bench_ret = None
        if self.benchmark is not None:
            self.bench_ret = self.benchmark.pct_change(fill_method=None)

    # ---- consultas point-in-time --------------------------------------
    def rate_on_or_before(self, t) -> float:
        i = np.searchsorted(self.tbill_dates, np.datetime64(pd.Timestamp(t)), side="right") - 1
        return float(self.tbill_rates[max(i, 0)])

    def accrue(self, amount: float, start, end) -> float:
        days = (pd.Timestamp(end) - pd.Timestamp(start)).days
        if days <= 0 or amount == 0:
            return amount
        return amount * (1.0 + self.rate_on_or_before(start) * days / 365.0)

    def last_valid(self, ric, t, max_gap_days=None):
        v = self.valid.get(ric)
        if v is None:
            return None, None
        d, x = v
        t64 = np.datetime64(pd.Timestamp(t))
        i = np.searchsorted(d, t64, side="right") - 1
        if i < 0:
            return None, None
        if max_gap_days is not None and (t64 - d[i]) > np.timedelta64(max_gap_days, "D"):
            return None, None
        return pd.Timestamp(d[i]), float(x[i])

    def first_valid_between(self, ric, start, end):
        v = self.valid.get(ric)
        if v is None:
            return None, None
        d, x = v
        i = np.searchsorted(d, np.datetime64(pd.Timestamp(start)), side="left")
        if i >= len(d) or d[i] > np.datetime64(pd.Timestamp(end)):
            return None, None
        return pd.Timestamp(d[i]), float(x[i])

    def members_at(self, t, rule: str) -> list:
        if rule == "since_first_entry":
            u = self.universe
            return sorted(u.loc[u["FirstEligibleDate"] <= t, "RIC"].unique())
        t64 = np.datetime64(pd.Timestamp(t))
        out = []
        for ric, (dates, is_join) in self.event_lists.items():
            i = np.searchsorted(dates, t64, side="right") - 1
            if i >= 0 and is_join[i]:
                out.append(ric)
        return sorted(out)


# ---------------------------------------------------------------------------
# PIEZAS DEL PROCESO
# ---------------------------------------------------------------------------

def top_n_sector_capped(s: pd.Series, n: int, sectors: dict, cap: float, company: dict | None = None) -> list:
    """Recorre el ranking de mayor a menor y salta una accion si:
      - su sector ya tiene el maximo permitido (cap x n acciones; cap = 0 = sin tope), o
      - ya se eligio otra clase de acciones de la MISMA empresa (GOOG/GOOGL).
    Sigue bajando en el ranking hasta completar n. Las acciones sin sector
    conocido no tienen tope."""
    order = top_n(s, len(s))
    company = company or {}
    limit = max(1, int(math.floor(cap * n + 1e-9))) if cap > 0 else None
    count, out, firms = {}, [], set()
    for r in order:
        sec = sectors.get(r)
        if limit is not None and sec is not None and count.get(sec, 0) >= limit:
            continue
        firm = company.get(r)
        if firm is not None and firm in firms:
            continue
        out.append(r)
        if firm is not None:
            firms.add(firm)
        if sec is not None:
            count[sec] = count.get(sec, 0) + 1
        if len(out) == n:
            break
    return out


def top_n(s: pd.Series, n: int) -> list:
    """Los n mayores valores, con desempate determinista por RIC."""
    s = s.dropna()
    if n <= 0 or s.empty:
        return []
    df = pd.DataFrame({"v": s.to_numpy(dtype=float), "r": s.index.astype(str)}, index=s.index)
    df = df.sort_values(["v", "r"], ascending=[False, True], kind="mergesort")
    return list(df.index[:n])


def momentum_12_1(inp: Inputs, ric, t, max_gap_days: int) -> float:
    t1 = pd.Timestamp(t) - pd.DateOffset(months=1)
    t12 = pd.Timestamp(t) - pd.DateOffset(months=12)
    d1, p1 = inp.last_valid(ric, t1, max_gap_days)
    d12, p12 = inp.last_valid(ric, t12, max_gap_days)
    if p1 is None or p12 is None or d12 >= d1:
        return np.nan
    factor = 1.0
    for eff, fac in inp.splits.get(ric, []):
        if d12 < eff <= d1:
            factor *= fac
    return p1 / (p12 * factor) - 1.0


def cap_weights(w: dict, cap: float) -> dict:
    """Tope por accion: lo que excede el tope se reparte proporcionalmente
    entre las demas (iterativo)."""
    if cap <= 0 or not w or cap * len(w) < 1.0:
        return w
    w = dict(w)
    for _ in range(100):
        over = {r: x for r, x in w.items() if x > cap + 1e-12}
        if not over:
            break
        excess = sum(x - cap for x in over.values())
        free = {r: x for r, x in w.items() if x < cap - 1e-12}
        if not free:
            break
        tot = sum(free.values())
        for r in over:
            w[r] = cap
        for r, x in free.items():
            w[r] = x + excess * (x / tot if tot > 0 else 1.0 / len(free))
    return w


def compute_weights(inp: Inputs, cfg: Config, selected: list, pos: int, scores=None, cutoff=None) -> dict:
    w = _raw_weights(inp, cfg, selected, pos, scores, cutoff)
    return cap_weights(w, cfg.max_weight)


def _raw_weights(inp: Inputs, cfg: Config, selected: list, pos: int, scores=None, cutoff=None) -> dict:
    if not selected:
        return {}
    if cfg.weighting == "equal":
        return {r: 1.0 / len(selected) for r in selected}
    if cfg.weighting == "rank":
        # la mejor del ranking pesa n, la siguiente n-1, ..., la ultima seleccionada 1
        n = len(selected)
        raw = {r: float(n - i) for i, r in enumerate(selected)}   # selected viene ordenada de mayor a menor score
        tot = sum(raw.values())
        return {r: x / tot for r, x in raw.items()}
    if cfg.weighting == "score":
        # proporcional a cuanto supera el score de la primera accion NO seleccionada
        base = cutoff if cutoff is not None else min(scores[r] for r in selected)
        raw = {r: max(float(scores[r]) - base, 0.0) for r in selected}
        tot = sum(raw.values())
        if tot <= 0:
            return {r: 1.0 / len(selected) for r in selected}
        return {r: x / tot for r, x in raw.items()}
    if cfg.weighting == "inverse_vol":
        start = max(0, pos - cfg.vol_window)
        R = inp.adj_ret.iloc[start:pos][selected]
        vol = R.std()
        vol[R.notna().sum() < cfg.vol_min_obs] = np.nan
        vol[vol <= 0] = np.nan
        if vol.notna().sum() == 0:
            return {r: 1.0 / len(selected) for r in selected}
        vol = vol.fillna(vol.median())
        inv = 1.0 / vol
        w = inv / inv.sum()
        return {r: float(w[r]) for r in selected}
    raise SystemExit(f"Esquema de pesos desconocido: {cfg.weighting}")


def integer_targets(weights: dict, prices: dict, budget: float) -> dict:
    """Acciones ENTERAS por posicion, metodo del mayor resto: primero la
    parte entera de cada objetivo en dolares, y el sobrante se reparte de
    a una accion a la posicion mas lejos de su objetivo que entre en el
    efectivo restante. Nunca gasta mas que el presupuesto."""
    shares, rem, spent = {}, {}, 0.0
    for r, w in weights.items():
        dollars = budget * w
        s = math.floor(dollars / prices[r])
        shares[r] = s
        rem[r] = dollars - s * prices[r]
        spent += s * prices[r]
    leftover = budget - spent
    while True:
        cands = [r for r in weights if prices[r] <= leftover + 1e-9]
        if not cands:
            break
        r = min(cands, key=lambda x: (-rem[x], str(x)))
        shares[r] += 1
        leftover -= prices[r]
        rem[r] -= prices[r]
    return shares


def classify(before: int, after: int) -> str:
    if before == 0 and after > 0:
        return "COMPRA"
    if before > 0 and after == 0:
        return "VENTA_TOTAL"
    if after > before:
        return "AUMENTA"
    if after < before:
        return "REDUCE"
    return "MANTIENE"


def _ret_12m(value_hist) -> float:
    """Retorno de los ultimos 12 meses con el valor de la fecha mas cercana
    (anterior) a un ano atras; sirve para cualquier frecuencia de rebalanceo."""
    if len(value_hist) < 2:
        return np.nan
    t_last, v_last = value_hist[-1]
    limit = pd.Timestamp(t_last).to_datetime64() - np.timedelta64(360, "D")
    past = [(d, v) for d, v in value_hist if pd.Timestamp(d).to_datetime64() <= limit]
    return float(v_last / past[-1][1] - 1.0) if past else np.nan


def risk_snapshot(inp: Inputs, cfg: Config, t, pos, holdings, prices, V, cash, value_hist) -> dict:
    mv = pd.Series({r: holdings[r] * prices[r] for r in holdings}, dtype=float)
    invested = float(mv.sum()) if len(mv) else 0.0
    vals = pd.Series([v for _, v in value_hist], dtype=float)
    snap = {
        "ExecutionDate": t,
        "PortfolioValue": V,
        "DrawdownToDate": float(vals.iloc[-1] / vals.max() - 1.0),
        "Return12M": _ret_12m(value_hist),
        "CashPct": cash / V if V > 0 else np.nan,
        "NumHoldings": int((mv > 0).sum()),
        "MaxWeight": float(mv.max() / V) if len(mv) and V > 0 else np.nan,
        "HHI": np.nan, "EffectiveN": np.nan,
        "ExAnteVolAnnual": np.nan, "ExAnteVaR95Daily": np.nan, "ExAnteBeta": np.nan,
    }
    if invested > 0:
        wi = mv / invested
        snap["HHI"] = float((wi ** 2).sum())
        snap["EffectiveN"] = 1.0 / snap["HHI"]
        w = mv / V
        start = max(0, pos - cfg.vol_window)
        R = inp.adj_ret.iloc[start:pos][list(w.index)]
        keep = R.columns[R.notna().sum() >= cfg.vol_min_obs]
        if len(keep):
            port = pd.Series(R[keep].fillna(0.0).to_numpy() @ w[keep].to_numpy(), index=R.index)
            snap["ExAnteVolAnnual"] = float(port.std() * math.sqrt(252))
            snap["ExAnteVaR95Daily"] = float(-port.quantile(0.05))
            if inp.bench_ret is not None:
                b = inp.bench_ret.reindex(R.index)
                ok = b.notna() & port.notna()
                if ok.sum() > 20 and b[ok].var() > 0:
                    snap["ExAnteBeta"] = float(np.cov(port[ok], b[ok])[0, 1] / b[ok].var())
    return snap


# ---------------------------------------------------------------------------
# MOTOR
# ---------------------------------------------------------------------------

def reprice_value(inp: Inputs, cfg: Config, fac: pd.DataFrame, q_date, pos: int) -> pd.DataFrame:
    """En una fecha intermedia (rebalanceo mensual) los FUNDAMENTALS quedan
    fijos (patrimonio, EBITDA, deuda, caja, acciones: los del ultimo
    trimestre), pero el PRECIO se actualiza:
        g           = precio(t) / precio(fecha de fundamentals), ajustado por splits
        ME_t        = ME_q x g
        BE/ME_t     = ComEqTot / ME_t
        EV_t        = EV_q - ME_q + ME_t          (deuda y caja fijas)
        EBITDA/EV_t = TTM_EBITDA / EV_t
    En las fechas trimestrales g = 1 y no cambia nada."""
    need = {"MarketCap", "EV", "ComEqTot", "TTM_EBITDA"}
    fac = fac.copy()
    fac["PrecioRelativoAFundamentals"] = 1.0
    if not cfg.value_reprice or not need.issubset(fac.columns) or len(fac) == 0:
        return fac
    pos_q = inp.calendar.searchsorted(pd.Timestamp(q_date), side="right") - 1
    if pos_q < 0 or pos_q == pos:
        return fac
    tq, t = inp.calendar[pos_q], inp.calendar[pos]
    p_t = inp.close.iloc[pos].reindex(fac.index)
    p_q = inp.close.iloc[pos_q].reindex(fac.index)
    split = pd.Series([np.prod([f for d, f in inp.splits.get(r, []) if tq < d <= t]) if inp.splits.get(r) else 1.0
                       for r in fac.index], index=fac.index)
    g = (p_t / p_q) / split
    ok = g.notna() & (g > 0) & fac["MarketCap"].notna()
    me_t = fac["MarketCap"] * g
    ev_t = fac["EV"] - fac["MarketCap"] + me_t
    be_me = np.where((fac["ComEqTot"] > 0) & (me_t > 0), fac["ComEqTot"] / me_t, np.nan)
    eb_ev = np.where((fac["TTM_EBITDA"] > 0) & (ev_t > 0), fac["TTM_EBITDA"] / ev_t, np.nan)
    # solo se actualizan los ratios que existian en la fecha de fundamentals: un ratio
    # descartado por los controles de calidad (o EBITDA/EV de financieras) NO revive
    ok_be = ok & fac["BE_ME"].notna()
    ok_ev = ok & fac["EV"].notna() & fac["EBITDA_EV"].notna()
    fac.loc[ok_be, "BE_ME"] = pd.Series(be_me, index=fac.index)[ok_be]
    fac.loc[ok_ev, "EBITDA_EV"] = pd.Series(eb_ev, index=fac.index)[ok_ev]
    fac.loc[ok, "PrecioRelativoAFundamentals"] = g[ok]
    return fac


def build_schedule(inp: Inputs, cfg: Config) -> list:
    """Lista de (fecha de rebalanceo, fecha de fundamentals).
    - Trimestral (default): las fechas del cronograma post-60 dias; los
      fundamentals son los de esa misma fecha.
    - Semestral/anual: una de cada 2 o 4 fechas del cronograma.
    - Mensual: ademas de cada fecha trimestral, se rebalancea 1 y 2 meses
      despues. En esas fechas intermedias se actualizan universo, liquidez,
      Momentum y precios, pero Value usa los ratios de la ULTIMA fecha
      trimestral (no hay fundamentals nuevos hasta el proximo trimestre)."""
    qs = list(inp.schedule)
    if not cfg.monthly:
        return [(q, q) for i, q in enumerate(qs) if i % max(1, cfg.rebalance_every) == 0]
    last_day = inp.calendar[-1]
    out = []
    for i, q in enumerate(qs):
        nxt = qs[i + 1] if i + 1 < len(qs) else q + pd.DateOffset(months=3)
        out.append((q, q))
        for m in (1, 2):
            d = pd.Timestamp(q + pd.DateOffset(months=m))
            if d < nxt - pd.Timedelta(days=10) and d <= last_day:
                out.append((d, q))
    return out


def run_engine(inp: Inputs, cfg: Config, verbose: bool = True) -> dict:
    cal = inp.calendar
    holdings: dict = {}
    cash = float(cfg.initial_capital)
    prev_t = None
    value_hist = []
    nav_rows, ledger_rows, hold_rows, sel_frames, ca_rows, risk_rows = [], [], [], [], [], []
    receivables = []   # dividendos con derecho ya ganado (fecha ex) que todavia no se pagaron

    sched = build_schedule(inp, cfg)
    for k, (t_sched, q_date) in enumerate(sched):
        pos_s = cal.searchsorted(t_sched, side="right") - 1
        if pos_s < 0:
            continue
        t = cal[pos_s]  # DECISION: ultimo dia habil <= fecha de rebalanceo
        pos = pos_s
        pos_e = min(pos_s + cfg.execution_lag, len(cal) - 1)
        te = cal[pos_e]  # EJECUCION: cierre del dia habil siguiente (lag 1) o del mismo dia (lag 0)
        div_cash = cil_cash = liq_cash = 0.0
        n_liq_forced = 0

        # ---- 0. ARRASTRE desde la ejecucion anterior hasta la de ahora ---
        if prev_t is not None:
            cash = inp.accrue(cash, prev_t, te)
            for ric in sorted(holdings):
                # si un split/ajuste y un dividendo caen el MISMO dia, primero el ajuste: LSEG
                # expresa ese dividendo por accion NUEVA (p.ej. Transocean nov-2007: USD 33,03 por
                # accion vieja = USD 47,21 por accion nueva x 0,6996)
                events = [(d, 1, "DIVIDENDO", a) for d, a in inp.dividends.get(ric, []) if prev_t < d <= te]
                # splits/ajustes que caen en el mismo dia habil se aplican JUNTOS (p.ej. un
                # reverse split + un spin-off): una sola fraccion de accion, como en un broker
                grouped = {}
                for d, f in inp.splits.get(ric, []):
                    if prev_t < d <= te:
                        td, _ = inp.first_valid_between(ric, d, te)
                        key_d = td if td is not None else d
                        g0 = grouped.setdefault(key_d, [d, 1.0])
                        g0[0], g0[1] = min(g0[0], d), g0[1] * f
                events += [(d, 0, "SPLIT", f) for d, f in grouped.values()]
                events.sort(key=lambda e: (e[0], e[1]))
                for d, _, kind, val in events:
                    sh = holdings.get(ric, 0)
                    if sh <= 0:
                        break
                    if kind == "DIVIDENDO":
                        amount = sh * val
                        pay = inp.div_paydate.get((ric, d), d)
                        receivables.append((pay, amount))   # el derecho nace en la fecha ex; el efectivo llega en la de pago
                        div_cash += amount
                        ca_rows.append({"RebalanceDate": t_sched, "ExecutionDate": te, "RIC": ric, "Event": kind, "EventDate": d,
                                        "PayDate": pay, "SharesBefore": sh, "SharesAfter": sh, "PerShare": val,
                                        "CashReceived": amount})
                    else:
                        new = sh / val
                        whole = math.floor(new + 1e-9)
                        frac = max(new - whole, 0.0)
                        cil = 0.0
                        if frac > 1e-9:
                            pd_, px = inp.first_valid_between(ric, d, te)
                            if px is None:
                                ld, lp = inp.last_valid(ric, te)
                                px = lp * val if (lp is not None and ld is not None and ld < d) else lp
                            if px is not None:
                                cil = frac * px
                                cash += inp.accrue(cil, d, te)
                                cil_cash += cil
                        holdings[ric] = whole
                        ca_rows.append({"RebalanceDate": t_sched, "ExecutionDate": te, "RIC": ric, "Event": kind, "EventDate": d,
                                        "SharesBefore": sh, "SharesAfter": whole, "PerShare": val,
                                        "CashReceived": cil})
                if holdings.get(ric, 0) <= 0:
                    holdings.pop(ric, None)

            px_row = inp.close.iloc[pos_e]
            for ric in sorted(holdings):
                if pd.isna(px_row.get(ric, np.nan)):
                    ld, lp = inp.last_valid(ric, te)
                    sh = holdings.pop(ric)
                    proceeds = sh * lp if lp is not None else 0.0
                    if ld is not None:
                        cash += inp.accrue(proceeds, ld, te)
                    liq_cash += proceeds
                    n_liq_forced += 1
                    ledger_rows.append({"RebalanceDate": t_sched, "ExecutionDate": ld, "RIC": ric,
                                        "Action": "LIQUIDACION_FORZOSA", "SharesBefore": sh, "SharesAfter": 0,
                                        "DeltaShares": -sh, "Price": lp, "TradeValue": proceeds, "Cost": 0.0,
                                        "TargetWeight": 0.0, "WeightAfter": 0.0})

        # dividendos ya pagados hasta la ejecucion: pasan a efectivo (con interes desde el pago)
        still = []
        for pay, amount in receivables:
            if pay <= te:
                cash += inp.accrue(amount, pay, te)
            else:
                still.append((pay, amount))
        receivables = still
        recv = sum(a for _, a in receivables)   # a cobrar: cuenta en el valor, pero no se puede invertir todavia

        px_exec = inp.close.iloc[pos_e]   # precios a los que se opera
        px_row = inp.close.iloc[pos]      # precios del dia de la decision
        V = cash + recv + sum(sh * float(px_exec[r]) for r, sh in holdings.items())
        value_hist.append((te, V))

        # ---- 1. UNIVERSO de t -------------------------------------------
        members = [r for r in inp.members_at(t, cfg.universe_rule)
                   if r in px_row.index and pd.notna(px_row[r])]

        # ---- 2. LIQUIDEZ de t (63 dias ESTRICTAMENTE anteriores) --------
        addv = pd.Series(np.nan, index=pd.Index(members, name="RIC"), dtype=float)
        start = max(0, pos - cfg.liquidity_window)
        if pos > 0 and members:
            dv = inp.close.iloc[start:pos][members] * inp.volume.iloc[start:pos][members]
            addv = dv.mean()
            addv[dv.notna().sum() < cfg.liquidity_min_obs] = np.nan
        with_addv = addv.dropna()
        liquid = top_n(with_addv, int(round(len(with_addv) * cfg.liquidity_top_pct)))

        # ---- 3. FACTORES de t (solo universo liquido de t) ---------------
        fac = pd.DataFrame(index=pd.Index(liquid, name="RIC"))
        r_t = inp.ratios.get(pd.Timestamp(q_date))   # ratios del ultimo cronograma trimestral (post 60 dias)
        if r_t is not None:
            fac = fac.join(r_t, how="left")
        else:
            fac["BE_ME"] = np.nan
            fac["EBITDA_EV"] = np.nan
        fac = reprice_value(inp, cfg, fac, q_date, pos)
        fac.loc[fac["BE_ME"] <= 0, "BE_ME"] = np.nan
        fac.loc[fac["EBITDA_EV"] <= 0, "EBITDA_EV"] = np.nan
        fac["Momentum_12_1"] = [momentum_12_1(inp, r, t, cfg.momentum_max_gap_days) for r in liquid]
        fac["Pctl_BE_ME"] = fac["BE_ME"].rank(pct=True)
        fac["Pctl_EBITDA_EV"] = fac["EBITDA_EV"].rank(pct=True)
        fac["Pctl_Momentum"] = fac["Momentum_12_1"].rank(pct=True)
        legs = (["Pctl_BE_ME"] if cfg.use_be_me else []) + (["Pctl_EBITDA_EV"] if cfg.use_ebitda_ev else [])
        fac["ValueScore"] = fac[legs].mean(axis=1, skipna=True) if legs else np.nan
        wv, wm = cfg.weight_value, 1.0 - cfg.weight_value
        if wv >= 0.999:
            fac["Score"] = fac["ValueScore"]
        elif wv <= 0.001:
            fac["Score"] = fac["Pctl_Momentum"]
        else:
            fac["Score"] = wv * fac["ValueScore"] + wm * fac["Pctl_Momentum"]  # NaN si falta alguna pata

        # ---- 4. RANKING y seleccion de t ---------------------------------
        eligible = fac["Score"].dropna()
        n_sel = max(1, int(round(len(eligible) * cfg.top_pct))) if len(eligible) else 0
        selected = top_n_sector_capped(eligible, n_sel, inp.sectors, cfg.sector_cap,
                                       getattr(inp, "company", None))
        rank_map = {r: i + 1 for i, r in enumerate(top_n(eligible, len(eligible)))}

        sel = pd.DataFrame({"RIC": members})
        sel["ADDV63"] = sel["RIC"].map(addv)
        sel["IsLiquid"] = sel["RIC"].isin(set(liquid))
        sel = sel.merge(fac.reset_index(), on="RIC", how="left")
        sel["Rank"] = sel["RIC"].map(rank_map)
        sel["Selected"] = sel["RIC"].isin(set(selected))
        sel.insert(0, "ExecutionDate", te)
        sel.insert(0, "DecisionDate", t)
        sel.insert(0, "FundamentalsDate", q_date)
        sel.insert(0, "RebalanceDate", t_sched)
        sel_frames.append(sel)

        # ---- 5. PESOS objetivo de t -------------------------------------
        # si una elegida no cotiza el dia de ejecucion, no se puede comprar: queda afuera
        no_px = [r for r in selected if pd.isna(px_exec.get(r, np.nan))]
        selected = [r for r in selected if r not in no_px]
        ranked_all = top_n(eligible, len(eligible))
        cutoff = float(eligible[ranked_all[n_sel]]) if len(ranked_all) > n_sel else None
        weights = compute_weights(inp, cfg, selected, pos, scores=eligible, cutoff=cutoff)

        # ---- 6. OPERACIONES: solo la diferencia, en acciones enteras -----
        universe_trade = sorted(set(selected) | set(holdings))
        prices = {r: float(px_exec[r]) for r in universe_trade}
        V_inv = V - recv
        budget = V_inv
        target, cost, traded = {}, 0.0, 0.0
        for _ in range(25):
            target = integer_targets(weights, prices, budget) if selected else {}
            traded = sum(abs(target.get(r, 0) - holdings.get(r, 0)) * prices[r] for r in universe_trade)
            cost = traded * cfg.cost_bps / 10_000.0
            spend = sum(target[r] * prices[r] for r in target) + cost
            if spend <= V_inv + 1e-6:
                break
            budget -= (spend - V_inv) + 0.01
        # garantia final: si por el redondeo a acciones enteras + costos todavia
        # no alcanza el efectivo, se saca de a una accion de la posicion mas
        # pasada de su peso objetivo hasta que alcance
        def _spend(tg):
            tr = sum(abs(tg.get(r, 0) - holdings.get(r, 0)) * prices[r] for r in universe_trade)
            return sum(tg[r] * prices[r] for r in tg) + tr * cfg.cost_bps / 10_000.0, tr
        spend, traded = _spend(target)
        while spend > V_inv and any(v > 0 for v in target.values()):
            r_over = max((r for r in target if target[r] > 0),
                         key=lambda r: (target[r] * prices[r] - weights.get(r, 0.0) * V, str(r)))
            target[r_over] -= 1
            spend, traded = _spend(target)
        cost = traded * cfg.cost_bps / 10_000.0
        new_cash = V_inv - sum(target[r] * prices[r] for r in target) - cost
        if new_cash < -1e-6:
            raise RuntimeError(f"{te.date()}: el efectivo quedo negativo ({new_cash:.4f}). Revisar.")

        for r in universe_trade:
            before, after = holdings.get(r, 0), target.get(r, 0)
            delta = after - before
            ledger_rows.append({"RebalanceDate": t_sched, "ExecutionDate": te, "RIC": r,
                                "Action": classify(before, after), "SharesBefore": before,
                                "SharesAfter": after, "DeltaShares": delta, "Price": prices[r],
                                "TradeValue": delta * prices[r],
                                "Cost": abs(delta) * prices[r] * cfg.cost_bps / 10_000.0,
                                "TargetWeight": weights.get(r, 0.0),
                                "WeightAfter": after * prices[r] / V if V > 0 else np.nan})

        holdings = {r: s for r, s in target.items() if s > 0}
        cash = new_cash
        for r, s in holdings.items():
            hold_rows.append({"RebalanceDate": t_sched, "ExecutionDate": te, "RIC": r, "Shares": s,
                              "Price": prices[r], "MarketValue": s * prices[r],
                              "Weight": s * prices[r] / V if V > 0 else np.nan,
                              "TargetWeight": weights.get(r, 0.0)})

        # ---- 7. RIESGO de t (informacion hasta t) ------------------------
        snap = risk_snapshot(inp, cfg, te, pos, holdings, prices, V, cash, value_hist)
        snap["RebalanceDate"] = t_sched
        risk_rows.append(snap)

        nav_rows.append({"RebalanceDate": t_sched, "FundamentalsDate": q_date, "DecisionDate": t, "ExecutionDate": te,
                         "ValueBeforeTrades": V,
                         "CashAfterTrades": cash, "InvestedAfterTrades": V - cash - cost,
                         "NumUniverse": len(members), "NumLiquid": len(liquid),
                         "NumScored": len(eligible), "NumSelected": len(selected), "NumSinPrecioEjecucion": len(no_px),
                         "NumHoldings": len(holdings), "TradedValue": traded,
                         "Turnover": traded / V if V > 0 else np.nan, "Costs": cost,
                         "DividendsReceived": div_cash, "DividendReceivables": recv, "CashInLieu": cil_cash,
                         "ForcedLiquidationProceeds": liq_cash, "NumForcedLiquidations": n_liq_forced})

        if verbose and (k % (30 if cfg.monthly else 10) == 0 or k == len(sched) - 1):
            log(f"  {t.date()} | valor={V:,.0f} | universo={len(members)} liquidas={len(liquid)} "
                f"elegibles={len(eligible)} seleccionadas={len(selected)} | turnover={traded / V if V else 0:.1%}")
        prev_t = te

    out = {
        "nav": pd.DataFrame(nav_rows),
        "ledger": pd.DataFrame(ledger_rows),
        "holdings": pd.DataFrame(hold_rows),
        "selection": pd.concat(sel_frames, ignore_index=True) if sel_frames else pd.DataFrame(),
        "corporate_actions": pd.DataFrame(ca_rows),
        "risk": pd.DataFrame(risk_rows),
    }
    for key in ("ledger", "holdings", "selection", "corporate_actions"):
        df = out[key]
        if len(df) and "RIC" in df.columns:
            df.insert(df.columns.get_loc("RIC") + 1, "Name", df["RIC"].map(inp.names))
    return out


# ---------------------------------------------------------------------------
# METRICAS FINALES
# ---------------------------------------------------------------------------

def summarize(inp: Inputs, nav: pd.DataFrame) -> dict:
    v = nav.set_index("ExecutionDate")["ValueBeforeTrades"].astype(float)
    if len(v) < 2:
        return {}
    years = (v.index[-1] - v.index[0]).days / 365.25
    r = v.pct_change().dropna()
    ann = math.sqrt(len(r) / years)          # 2 con datos trimestrales
    rf = _rf_per_period(inp, v.index)
    ex = r - rf
    dd = v / v.cummax() - 1.0
    res = {
        "InitialValue": float(v.iloc[0]), "FinalValue": float(v.iloc[-1]),
        "CAGR": float((v.iloc[-1] / v.iloc[0]) ** (1 / years) - 1),
        "VolatilidadAnual": float(r.std() * ann),
        "Sharpe": float(ex.mean() / ex.std() * ann) if ex.std() > 0 else None,
        "MaxDrawdown": float(dd.min()),
        "TurnoverPromedio": float(nav["Turnover"].iloc[1:].mean()) if len(nav) > 1 else None,
        "CostosTotales": float(nav["Costs"].sum()),
        "DividendosCobrados": float(nav["DividendsReceived"].sum()),
        "LiquidacionesForzosas": int(nav["NumForcedLiquidations"].sum()),
    }
    res["Calmar"] = res["CAGR"] / abs(res["MaxDrawdown"]) if res["MaxDrawdown"] < 0 else None
    if inp.benchmark is not None:
        b = inp.benchmark
        idx = b.index.searchsorted(v.index, side="right") - 1
        bl = pd.Series(b.to_numpy()[np.clip(idx, 0, None)], index=v.index)
        br = bl.pct_change().dropna()
        res["Benchmark_CAGR"] = float((bl.iloc[-1] / bl.iloc[0]) ** (1 / years) - 1)
        if br.var() > 0:
            res["Beta"] = float(np.cov(r, br)[0, 1] / br.var())
            res["CorrelacionBenchmark"] = float(np.corrcoef(r, br)[0, 1])
            active = r - br
            res["TrackingError"] = float(active.std() * ann)
            res["InformationRatio"] = float(active.mean() * ann ** 2 / res["TrackingError"]) if res["TrackingError"] > 0 else None
        bp = _perf(inp, bl)
        res["Benchmark_VolatilidadAnual"], res["Benchmark_Sharpe"], res["Benchmark_MaxDrawdown"] = bp["Vol"], bp["Sharpe"], bp["MaxDD"]
        # comparacion justa: desde la primera fecha en que la cartera tuvo acciones
        # (Momentum necesita 12 meses de precios: los primeros rebalanceos quedan en caja)
        inv = nav.loc[nav["NumHoldings"] > 0, "ExecutionDate"]
        if len(inv) and inv.iloc[0] > v.index[0]:
            d0 = inv.iloc[0]
            sp, bp2 = _perf(inp, v[v.index >= d0]), _perf(inp, bl[bl.index >= d0])
            res["DesdePrimeraInversion"] = {"Fecha": str(pd.Timestamp(d0).date()),
                                            "CAGR": sp["CAGR"], "Sharpe": sp["Sharpe"], "MaxDrawdown": sp["MaxDD"],
                                            "Benchmark_CAGR": bp2["CAGR"], "Benchmark_Sharpe": bp2["Sharpe"],
                                            "Benchmark_MaxDrawdown": bp2["MaxDD"]}
    return res


def _rf_per_period(inp: Inputs, idx) -> pd.Series:
    """Tasa libre de riesgo de cada periodo entre fechas consecutivas
    (T-Bill vigente al inicio x dias / 365)."""
    idx = list(idx)
    vals = [inp.rate_on_or_before(a) * (b - a).days / 365.0 for a, b in zip(idx[:-1], idx[1:])]
    return pd.Series(vals, index=idx[1:])


def _perf(inp: Inputs, v: pd.Series) -> dict:
    """CAGR, volatilidad, Sharpe (exceso sobre T-Bill, trimestral anualizado) y max drawdown
    de una serie de valores en fechas de rebalanceo."""
    v = v.astype(float)
    if len(v) < 3:
        return {"CAGR": None, "Vol": None, "Sharpe": None, "MaxDD": None}
    years = (v.index[-1] - v.index[0]).days / 365.25
    r = v.pct_change().dropna()
    ann = math.sqrt(len(r) / years)
    ex = r - _rf_per_period(inp, v.index)
    return {"CAGR": float((v.iloc[-1] / v.iloc[0]) ** (1 / years) - 1), "Vol": float(r.std() * ann),
            "Sharpe": float(ex.mean() / ex.std() * ann) if ex.std() > 0 else None,
            "MaxDD": float((v / v.cummax() - 1).min())}


# ---------------------------------------------------------------------------
# CHEQUEOS
# ---------------------------------------------------------------------------

def check_fundamental_availability(root: Path) -> dict:
    """Cada trimestre usado en una fecha de rebalanceo tiene que haber sido
    publicado ANTES de esa fecha. Cuenta las violaciones."""
    path = root / "Processed" / "Fundamentals" / "fundamental_availability_by_rebalance_FINAL.csv"
    if not path.exists():
        return {"status": "archivo no encontrado", "path": str(path)}
    cols = pd.read_csv(path, nrows=0).columns.tolist()
    reb = next((c for c in cols if "rebalance" in c.lower() and "date" in c.lower()), None)
    ann = [c for c in cols if "announce" in c.lower() and "lag" not in c.lower()]
    if reb is None or not ann:
        return {"status": "no se identificaron las columnas de fecha", "columnas": cols}
    df = pd.read_csv(path, usecols=[reb] + ann)
    d_reb = parse_dates(df[reb])
    out = {"status": "ok", "columna_rebalanceo": reb}
    for a in ann:
        d_ann = parse_dates(df[a])
        valid = d_ann.notna() & d_reb.notna()
        out[a] = {"filas_chequeadas": int(valid.sum()),
                  "publicadas_despues_del_rebalanceo": int(((d_ann > d_reb) & valid).sum())}
    return out


def compare_with_stored(root: Path, sel: pd.DataFrame) -> dict:
    """Compara liquidez y momentum recalculados contra los archivos ya
    guardados por las Etapas 8 y 10 (diagnostico, no es una prueba)."""
    out = {}
    liq_path = root / "Processed" / "Fundamentals" / "liquidity_by_rebalance.csv"
    if liq_path.exists() and len(sel):
        stored = pd.read_csv(liq_path, usecols=lambda c: c in ("RIC", "RebalanceDate", "IsLiquidEligible"))
        if "IsLiquidEligible" in stored.columns:
            stored["RebalanceDate"] = parse_dates(stored["RebalanceDate"])
            stored = stored[stored["IsLiquidEligible"].map(is_true)]
            jac, worst = [], []
            for d, g in sel.groupby("RebalanceDate"):
                a = set(g.loc[g["IsLiquid"], "RIC"])
                b = set(stored.loc[stored["RebalanceDate"] == d, "RIC"])
                if not a and not b:
                    continue
                j = len(a & b) / len(a | b)
                jac.append(j)
                worst.append((str(pd.Timestamp(d).date()), round(j, 3), len(a - b), len(b - a)))
            worst.sort(key=lambda x: x[1])
            out["liquidez"] = {"coincidencia_promedio_jaccard": round(float(np.mean(jac)), 4) if jac else None,
                               "peores_fechas(fecha, jaccard, solo_motor, solo_guardado)": worst[:5]}
    mom_path = root / "Processed" / "Fundamentals" / "momentum_by_rebalance.csv"
    if mom_path.exists() and len(sel):
        stored = pd.read_csv(mom_path, usecols=lambda c: c in ("RIC", "RebalanceDate", "Momentum_12_1"))
        if "Momentum_12_1" in stored.columns:
            stored["RebalanceDate"] = parse_dates(stored["RebalanceDate"])
            m = sel[["RIC", "RebalanceDate", "Momentum_12_1"]].dropna().merge(
                stored.dropna(), on=["RIC", "RebalanceDate"], suffixes=("_motor", "_guardado"))
            if len(m):
                diff = (m["Momentum_12_1_motor"] - m["Momentum_12_1_guardado"]).abs()
                out["momentum"] = {"pares_comparados": int(len(m)),
                                   "pct_iguales_(dif<1e-6)": round(float((diff < 1e-6).mean()), 4),
                                   "diferencia_maxima": float(diff.max()),
                                   "nota": ("si los precios del archivo venian ajustados, la Etapa 8 corregia "
                                            "por splits sobre un precio ya corregido: las diferencias aparecen "
                                            "en empresas con un split dentro de la ventana de 12 meses")}
    return out


def perturb_future(inp: Inputs, cutoff: pd.Timestamp, seed: int = 12345) -> Inputs:
    """Copia de los insumos con TODO lo posterior a la fecha de corte
    alterado. Si el motor no mira el futuro, nada hasta el corte cambia."""
    rng = np.random.default_rng(seed)
    new = copy.copy(inp)
    mask = inp.close.index > cutoff
    close, vol = inp.close.copy(), inp.volume.copy()
    n = int(mask.sum())
    close.loc[mask] = close.loc[mask].to_numpy() * rng.lognormal(0.0, 0.5, size=(n, close.shape[1]))
    vol.loc[mask] = vol.loc[mask].to_numpy() * rng.lognormal(0.0, 1.0, size=(n, vol.shape[1]))
    new.close, new.volume = close, vol
    new.ratios = {}
    for d, df in inp.ratios.items():
        if d > cutoff:
            df = df.copy()
            for c in df.columns:
                df[c] = rng.permutation(df[c].to_numpy())
        new.ratios[d] = df
    new.splits = {r: [(d, f) for d, f in lst if d <= cutoff] for r, lst in inp.splits.items()}
    new.dividends = {r: [(d, a) for d, a in lst if d <= cutoff] for r, lst in inp.dividends.items()}
    new.events = inp.events[inp.events["EventDate"] <= cutoff]
    new.build_derived()
    return new


def frames_equal_until(a: pd.DataFrame, b: pd.DataFrame, cutoff, date_col=None):
    if len(a) == 0 and len(b) == 0:
        return True, ""
    if date_col is None:
        date_col = "ExecutionDate" if "ExecutionDate" in a.columns else "RebalanceDate"
    a = a[a[date_col] <= cutoff].reset_index(drop=True)
    b = b[b[date_col] <= cutoff].reset_index(drop=True)
    if a.shape != b.shape:
        return False, f"distinta cantidad de filas ({a.shape} vs {b.shape})"
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            bad = ~(np.isclose(xv, yv, rtol=1e-10, atol=1e-8) | (np.isnan(xv) & np.isnan(yv)))
        else:
            bad = ~((x.astype(str) == y.astype(str)).to_numpy())
        if bad.any():
            i = int(np.argmax(bad))
            return False, f"columna '{c}', fila {i}: {x.iloc[i]} vs {y.iloc[i]}"
    return True, ""


def lookahead_test(inp: Inputs, cfg: Config, base: dict, cutoff: pd.Timestamp) -> dict:
    log(f"\nPRUEBA DE NO-LOOKAHEAD: alterando todos los datos posteriores a {cutoff.date()}...")
    altered = run_engine(perturb_future(inp, cutoff), cfg, verbose=False)
    result = {"cutoff": str(cutoff.date())}
    ok_all = True
    for key in ("nav", "ledger", "holdings", "selection", "corporate_actions", "risk"):
        ok, detail = frames_equal_until(base[key], altered[key], cutoff)
        result[key] = "IDENTICO" if ok else f"DIFIERE: {detail}"
        ok_all &= ok
    later_changed = not frames_equal_until(base["nav"], altered["nav"], pd.Timestamp.max)[0]
    result["resultado"] = "APROBADA" if ok_all else "FALLIDA"
    result["control_(el_futuro_si_cambia)"] = "si" if later_changed else "no (revisar: la alteracion no tuvo efecto)"
    return result


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Motor walk-forward fecha por fecha")
    ap.add_argument("--weight-value", type=float, default=0.5, help="1.0 Value puro, 0.0 Momentum puro")
    ap.add_argument("--no-be-me", action="store_true", help="excluir BE/ME de Value")
    ap.add_argument("--no-ebitda-ev", action="store_true", help="excluir EBITDA/EV de Value")
    ap.add_argument("--universe-rule", choices=["member_at_date", "since_first_entry"], default="member_at_date")
    ap.add_argument("--weighting", choices=["equal", "inverse_vol", "rank", "score"], default="equal",
                    help="equal; inverse_vol; rank (proporcional a la posicion en el ranking); "
                         "score (proporcional a cuanto supera el score de corte)")
    ap.add_argument("--max-weight", type=float, default=0.0, help="tope por accion, p.ej. 0.05 (0 = sin tope)")
    ap.add_argument("--value-frozen", action="store_true",
                    help="con --monthly: congelar tambien el precio de Value en los meses intermedios")
    ap.add_argument("--cost-bps", type=float, default=10.0,
                    help="costo por operacion en puntos basicos (default 10 = el caso base de la tesis)")
    ap.add_argument("--rebalance-every", type=int, default=1, choices=[1, 2, 4],
                    help="1 trimestral (default), 2 semestral, 4 anual")
    ap.add_argument("--monthly", action="store_true",
                    help="rebalanceo mensual (Value se sigue actualizando solo cada trimestre)")
    ap.add_argument("--execution-lag", type=int, default=1,
                    help="dias habiles entre la decision (cierre de t) y la ejecucion; 0 = mismo cierre")
    ap.add_argument("--capital", type=float, default=1_000_000.0)
    ap.add_argument("--top-pct", type=float, default=0.20)
    ap.add_argument("--liquidity-top-pct", type=float, default=0.70)
    ap.add_argument("--lookahead-test", action="store_true")
    ap.add_argument("--cutoff", default="2010-01-01")
    ap.add_argument("--data-root", default=None, help="ruta alternativa a Data/SP500 (por defecto config.py)")
    ap.add_argument("--price-basis", choices=["auto", "raw", "adjusted"], default="auto",
                    help="auto: detecta si los precios vienen ya ajustados por splits y reconstruye el precio crudo")
    ap.add_argument("--value-correction", choices=["auto", "on", "off"], default="auto",
                    help="auto: corrige BE/ME y EBITDA/EV solo si SharesOut viene crudo")
    ap.add_argument("--no-value-correction", action="store_true", help="equivale a --value-correction off")
    ap.add_argument("--no-value-quality", action="store_true",
                    help="no aplicar el control de calidad de Value (valor de mercado LSEG, plausibilidad, financieras)")
    ap.add_argument("--exclude-financials-ev", action="store_true",
                    help="no usar EBITDA/EV en financieras (por defecto se usan todas las metricas en todos los sectores)")
    ap.add_argument("--sector-cap", type=float, default=0.40,
                    help="tope por sector en la seleccion (default 0.40 = como maximo 40%% de las acciones de un "
                         "sector; 0 = sin tope)")
    args = ap.parse_args()

    if args.data_root:
        root = Path(args.data_root)
    else:
        from config import DATA_ROOT
        root = DATA_ROOT

    cfg = Config(initial_capital=args.capital, weight_value=args.weight_value,
                 use_be_me=not args.no_be_me, use_ebitda_ev=not args.no_ebitda_ev,
                 top_pct=args.top_pct, liquidity_top_pct=args.liquidity_top_pct,
                 universe_rule=args.universe_rule, weighting=args.weighting, cost_bps=args.cost_bps,
                 execution_lag=args.execution_lag, rebalance_every=args.rebalance_every,
                 monthly=args.monthly, value_reprice=not args.value_frozen, max_weight=args.max_weight,
                 sector_cap=args.sector_cap)
    if cfg.monthly and cfg.rebalance_every > 1:
        raise SystemExit("--monthly y --rebalance-every son excluyentes.")
    if not (cfg.use_be_me or cfg.use_ebitda_ev) and cfg.weight_value > 0:
        raise SystemExit("Si excluis las dos metricas de Value, usa --weight-value 0.")

    log(f"=== Motor walk-forward | {cfg.label()} ===")
    inp = Inputs(root, price_basis=args.price_basis,
                 value_correction="off" if args.no_value_correction else args.value_correction,
                 value_quality=not args.no_value_quality, exclude_fin_ev=args.exclude_financials_ev)

    log("\nChequeo point-in-time de fundamentals (fecha de publicacion <= fecha de rebalanceo)...")
    avail = check_fundamental_availability(root)
    log(json.dumps(avail, indent=2, ensure_ascii=False, default=str))

    log("\nRecorriendo fechas de rebalanceo una por una...")
    res = run_engine(inp, cfg)

    out_dir = root / "Processed" / "WalkForward" / cfg.label()
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {"nav": "nav_by_rebalance.csv", "ledger": "trades_ledger.csv",
             "holdings": "holdings_after_trades.csv", "selection": "selection_audit.csv",
             "corporate_actions": "corporate_actions_applied.csv", "risk": "risk_by_rebalance.csv"}
    for key, fname in files.items():
        res[key].to_csv(out_dir / fname, index=False)
    inp.split_checks.to_csv(out_dir / "price_basis_split_checks.csv", index=False)
    if len(inp.mc_detail):
        inp.mc_detail.to_csv(out_dir / "value_market_cap_corrections.csv", index=False)
    if len(inp.shares_checks):
        inp.shares_checks.to_csv(out_dir / "sharesout_basis_split_checks.csv", index=False)
    if len(getattr(inp, "turnover_detail", [])):
        inp.turnover_detail.to_csv(out_dir / "value_rotacion_implausible.csv", index=False)
    for attr, fname in (("consistency_detail", "value_incoherencia_precio_x_acciones.csv"),
                        ("price_only_events", "ajustes_solo_de_precio.csv"),
                        ("dividend_basis_detail", "dividendos_cambio_de_base.csv"),
                        ("distributions", "distribuciones_spinoffs_aplicadas.csv")):
        df_ = getattr(inp, attr, None)
        if df_ is not None and len(df_):
            df_.to_csv(out_dir / fname, index=False)

    summary = {"config": asdict(cfg), "metricas": summarize(inp, res["nav"]),
               "base_de_precios": inp.basis_summary, "correccion_value": inp.value_correction_summary,
               "fecha_pago_dividendos": inp.paydate_summary,
               "calidad_value": inp.value_quality_summary,
               "clases_de_acciones": getattr(inp, "class_summary", {}),
               "distribuciones_spinoffs": getattr(inp, "distribution_summary", {}),
               "chequeo_fundamentals": avail, "comparacion_con_archivos_guardados": compare_with_stored(root, res["selection"])}

    # chequeos de consistencia interna
    led = res["ledger"]
    summary["consistencia"] = {
        "acciones_siempre_enteras": bool((res["holdings"]["Shares"] % 1 == 0).all()) if len(res["holdings"]) else True,
        "efectivo_minimo": float(res["nav"]["CashAfterTrades"].min()),
        "operaciones_por_tipo": led["Action"].value_counts().to_dict() if len(led) else {},
    }

    if args.lookahead_test:
        summary["prueba_no_lookahead"] = lookahead_test(inp, cfg, res, pd.Timestamp(args.cutoff))
        log(json.dumps(summary["prueba_no_lookahead"], indent=2, ensure_ascii=False))

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    m = summary["metricas"]
    log("\n=== RESULTADO ===")
    def fmt(x, pct=True):
        return "   -   " if x is None else (f"{x:7.2%}" if pct else f"{x:7.3f}")
    log(f"  {'':22s}{'Cartera':>9s}{'S&P500 TR':>11s}")
    log(f"  {'CAGR':22s}{fmt(m.get('CAGR')):>9s}{fmt(m.get('Benchmark_CAGR')):>11s}")
    log(f"  {'Volatilidad anual':22s}{fmt(m.get('VolatilidadAnual')):>9s}{fmt(m.get('Benchmark_VolatilidadAnual')):>11s}")
    log(f"  {'Sharpe':22s}{fmt(m.get('Sharpe'), False):>9s}{fmt(m.get('Benchmark_Sharpe'), False):>11s}")
    log(f"  {'Max drawdown':22s}{fmt(m.get('MaxDrawdown')):>9s}{fmt(m.get('Benchmark_MaxDrawdown')):>11s}")
    log(f"  Beta {fmt(m.get('Beta'), False)} | Tracking error {fmt(m.get('TrackingError'))} | Information ratio {fmt(m.get('InformationRatio'), False)} | Turnover promedio {fmt(m.get('TurnoverPromedio'))}")
    if m.get("DesdePrimeraInversion"):
        d = m["DesdePrimeraInversion"]
        log(f"  Desde la primera inversion ({d['Fecha']}): CAGR {fmt(d['CAGR'])} vs {fmt(d['Benchmark_CAGR'])} | "
            f"Sharpe {fmt(d['Sharpe'], False)} vs {fmt(d['Benchmark_Sharpe'], False)} | "
            f"MaxDD {fmt(d['MaxDrawdown'])} vs {fmt(d['Benchmark_MaxDrawdown'])}")
    log(f"  Valor final       : {m.get('FinalValue', 0):,.0f} (desde {m.get('InitialValue', 0):,.0f})")
    log(f"\nComparacion con archivos guardados: {json.dumps(summary['comparacion_con_archivos_guardados'], ensure_ascii=False)}")
    log(f"Consistencia: {json.dumps(summary['consistencia'], ensure_ascii=False)}")
    log(f"\nArchivos en: {out_dir}")


if __name__ == "__main__":
    main()
