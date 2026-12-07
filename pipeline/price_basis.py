"""
pipeline/price_basis.py

Detecta si los precios del archivo daily_prices_observed.csv vienen CRUDOS
(el precio que se veia en pantalla ese dia) o YA AJUSTADOS POR SPLITS
(todo el pasado dividido por los splits que ocurrieron despues), y
reconstruye la serie cruda cuando hace falta.

Por que importa
---------------
El motor trabaja en el "mundo real": acciones enteras al precio de ese
dia, splits que multiplican la cantidad de acciones, dividendos por
accion tal como se pagaron (TR.DIVUNADJUSTEDGROSS, sin ajustar). Si los
precios ya vienen ajustados y encima se aplica el split a la tenencia,
la cartera "gana" el split dos veces; y un dividendo sin ajustar cobrado
sobre una cantidad de acciones ajustada queda inflado.

Como se detecta (empiricamente, split por split)
------------------------------------------------
Para cada split con factor claro (|log factor| >= 0.2, o sea 2:1, 3:2,
reverse, etc.) se mira el precio alrededor de la fecha efectiva:
  - CRUDO    : hay un dia en la ventana cuyo salto coincide con el factor
               (en un 2:1 el precio cae a la mitad).
  - AJUSTADO : el precio pasa de largo sin salto (la serie es continua).
Cada RIC toma la clasificacion mayoritaria de sus splits; los RICs sin
splits clasificables toman la mayoritaria de todo el archivo (y para
ellos da igual: sin splits no hay nada que reconstruir).

Reconstruccion (solo para RICs AJUSTADOS)
-----------------------------------------
    PrecioCrudo(d)  = PrecioArchivo(d) / F(d)
    VolumenCrudo(d) = VolumenArchivo(d) x F(d)   (si el volumen tambien
                                                  venia ajustado)
    F(d) = producto de los factores de los splits con fecha > d.

Esto usa splits futuros, pero no es lookahead: DESHACE el ajuste que el
proveedor hizo con informacion futura, y devuelve el precio que
efectivamente se observaba. Ademas, la reconstruccion es robusta: si
falta un split en el archivo de eventos, el nivel de precio de ese tramo
queda mal pero el RETORNO no cambia (el motor tampoco ajusta la tenencia),
y si sobra un split, el salto artificial del precio se compensa con el
ajuste de la tenencia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_ABS_LOG_FACTOR = 0.20   # splits "claros"; los menores (dividendos en acciones del 5%) no se clasifican
MATCH_TOL = 0.10            # tolerancia en log para decir "el salto coincide con el factor"
WINDOW = 2                  # dias habiles antes/despues de la fecha efectiva


def after_factor(dates: np.ndarray, split_list: list) -> np.ndarray:
    """F(d) = producto de factores con EffectiveDate > d, para cada d."""
    if not split_list:
        return np.ones(len(dates))
    sl = sorted(split_list, key=lambda x: x[0])
    effs = np.array([np.datetime64(pd.Timestamp(e)) for e, _ in sl], dtype="datetime64[ns]")
    facs = np.array([f for _, f in sl], dtype=float)
    suffix = np.r_[np.cumprod(facs[::-1])[::-1], 1.0]   # suffix[k] = prod facs[k:]
    k = np.searchsorted(effs, dates.astype("datetime64[ns]"), side="right")
    return suffix[k]


def classify_split(dates: np.ndarray, px: np.ndarray, eff, factor: float) -> dict:
    lf = float(np.log(factor))
    out = {"EffectiveDate": pd.Timestamp(eff), "Factor": factor, "Basis": "NO_CLASIFICABLE",
           "WindowRatio": np.nan, "BestDayRatio": np.nan}
    if abs(lf) < MIN_ABS_LOG_FACTOR:
        return out
    i = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(eff)), side="left"))
    if i - WINDOW - 1 < 0 or i + WINDOW >= len(dates):
        out["Basis"] = "FUERA_DE_SERIE"
        return out
    if (dates[i] - dates[i - 1]) > np.timedelta64(10, "D"):
        out["Basis"] = "HUECO_DE_PRECIOS"
        return out
    lo, hi = i - WINDOW, i + WINDOW
    r = np.log(px[lo:hi + 1] / px[lo - 1:hi])
    best = int(np.argmin(np.abs(r - lf)))
    window_lr = float(np.log(px[hi] / px[lo - 1]))
    out["BestDayRatio"] = float(np.exp(r[best]))
    out["WindowRatio"] = float(np.exp(window_lr))
    if abs(r[best] - lf) < MATCH_TOL:
        out["Basis"] = "CRUDO"
    elif abs(window_lr) < abs(lf) / 2:
        out["Basis"] = "AJUSTADO"
    else:
        out["Basis"] = "AMBIGUO"
    return out


def volume_ratio(dates: np.ndarray, vol: np.ndarray, eff, factor: float, n: int = 20) -> float:
    """log(mediana volumen despues / antes) / (-log factor): ~1 si el volumen
    es crudo (en un 2:1 se duplica la cantidad de acciones operadas), ~0 si
    ya venia ajustado."""
    lf = float(np.log(factor))
    if abs(lf) < 0.4:
        return np.nan
    i = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(eff)), side="left"))
    if i - n < 0 or i + n > len(dates):
        return np.nan
    b, a = np.nanmedian(vol[i - n:i]), np.nanmedian(vol[i:i + n])
    if not (b > 0 and a > 0):
        return np.nan
    return float(np.log(a / b) / (-lf))


def detect_and_reconstruct(close: pd.DataFrame, volume: pd.DataFrame, splits: dict, mode: str = "auto"):
    """close/volume: DataFrames anchos (fechas x RICs) con los valores del archivo.
    splits: {ric: [(fecha, factor), ...]}.
    mode: 'auto' (detectar), 'raw' (no tocar), 'adjusted' (reconstruir todo).
    Devuelve (close_crudo, volume_crudo, checks DataFrame, resumen dict, basis por RIC)."""
    rows = []
    for ric, lst in splits.items():
        if ric not in close.columns:
            continue
        s = close[ric].dropna()
        if len(s) < 10:
            continue
        d, x = s.index.to_numpy(dtype="datetime64[ns]"), s.to_numpy(dtype=float)
        v = volume[ric].reindex(s.index).to_numpy(dtype=float)
        for eff, fac in lst:
            c = classify_split(d, x, eff, fac)
            c["RIC"] = ric
            c["VolumeRatio"] = volume_ratio(d, v, eff, fac)
            rows.append(c)
    checks = pd.DataFrame(rows, columns=["RIC", "EffectiveDate", "Factor", "Basis", "BestDayRatio", "WindowRatio", "VolumeRatio"])

    n_raw = int((checks["Basis"] == "CRUDO").sum())
    n_adj = int((checks["Basis"] == "AJUSTADO").sum())
    default = "AJUSTADO" if n_adj > n_raw else "CRUDO"

    basis = {}
    for ric in close.columns:
        if mode == "raw":
            basis[ric] = "CRUDO"
        elif mode == "adjusted":
            basis[ric] = "AJUSTADO"
        else:
            g = checks.loc[checks["RIC"] == ric, "Basis"] if len(checks) else pd.Series(dtype=str)
            a, r = int((g == "AJUSTADO").sum()), int((g == "CRUDO").sum())
            basis[ric] = "AJUSTADO" if a > r else ("CRUDO" if r > a else default)

    adj_checks = checks[checks["Basis"] == "AJUSTADO"]
    vr = adj_checks["VolumeRatio"].dropna()
    volume_adjusted = bool(len(vr) and float(vr.median()) < 0.5)

    close_raw, vol_raw = close.copy(), volume.copy()
    n_rec = 0
    for ric, b in basis.items():
        if b != "AJUSTADO" or not splits.get(ric):
            continue
        F = after_factor(close.index.to_numpy(dtype="datetime64[ns]"), splits[ric])
        if np.allclose(F, 1.0):
            continue
        close_raw[ric] = close[ric].to_numpy() / F
        if volume_adjusted:
            vol_raw[ric] = volume[ric].to_numpy() * F
        n_rec += 1

    summary = {
        "modo": mode,
        "splits_clasificados_CRUDO": n_raw,
        "splits_clasificados_AJUSTADO": n_adj,
        "splits_AMBIGUO": int((checks["Basis"] == "AMBIGUO").sum()),
        "splits_no_clasificables_o_fuera_de_serie": int((~checks["Basis"].isin(["CRUDO", "AJUSTADO", "AMBIGUO"])).sum()),
        "base_mayoritaria_del_archivo": default,
        "rics_tratados_como_AJUSTADOS": int(sum(1 for b in basis.values() if b == "AJUSTADO")),
        "rics_reconstruidos_a_precio_crudo": n_rec,
        "volumen_tambien_ajustado": volume_adjusted,
        "mediana_VolumeRatio_en_splits_ajustados": float(vr.median()) if len(vr) else None,
    }
    return close_raw, vol_raw, checks, summary, basis


def find_price_only_events(close: pd.DataFrame, splits: dict, before_days: int = 3, after_days: int = 6,
                           tol: float = MATCH_TOL) -> dict:
    """Ajustes "solo de precio": el proveedor dividio el pasado por el factor
    (archivo ajustado), pero en el mercado el precio NO cambio. Se nota porque
    el ARCHIVO pega un salto exactamente inverso al factor pocos dias despues
    de la fecha efectiva (TCI 1998: split 2x1 el 6-feb, el archivo salta x2,03
    el 9-feb y las acciones del balance no se duplican).
    Devuelve {ric: [(fecha_efectiva, factor, fecha_del_salto), ...]}."""
    out = {}
    for ric, lst in splits.items():
        if ric not in close.columns:
            continue
        s = close[ric].dropna()
        if len(s) < 10:
            continue
        d = s.index
        x = s.to_numpy(dtype=float)
        lr = np.r_[np.nan, np.log(x[1:] / x[:-1])]
        for eff, fac in lst:
            lf = float(np.log(fac))
            if abs(lf) < 0.4:
                continue
            eff = pd.Timestamp(eff)
            m = (d >= eff - pd.Timedelta(days=before_days)) & (d <= eff + pd.Timedelta(days=after_days))
            idx = np.where(m)[0]
            hit = [i for i in idx if np.isfinite(lr[i]) and abs(lr[i] + lf) < tol]
            if hit:
                out.setdefault(ric, []).append((eff, fac, d[hit[0]]))
    return out


def dividend_yield_check(close_file: pd.DataFrame, close_raw: pd.DataFrame, dividends: dict) -> dict:
    """Rendimiento de cada dividendo sobre el precio del dia anterior, con
    el precio del archivo y con el precio crudo. Con la base correcta la
    mediana tiene que ser ~0.3%-1% por pago y casi ningun pago > 10%."""
    yf, yr = [], []
    idx = close_file.index.to_numpy(dtype="datetime64[ns]")
    for ric, lst in dividends.items():
        if ric not in close_file.columns:
            continue
        cf, cr = close_file[ric].to_numpy(), close_raw[ric].to_numpy()
        for ex, amt in lst:
            i = int(np.searchsorted(idx, np.datetime64(pd.Timestamp(ex)), side="left")) - 1
            if 0 <= i and not np.isnan(cf[i]) and cf[i] > 0:
                yf.append(amt / cf[i])
                yr.append(amt / cr[i])
    yf, yr = np.array(yf), np.array(yr)
    if not len(yf):
        return {}
    return {
        "dividendos_chequeados": int(len(yf)),
        "precio_archivo": {"mediana_por_pago": float(np.median(yf)), "pct_pagos_mayores_10%": float((yf > 0.10).mean())},
        "precio_crudo_reconstruido": {"mediana_por_pago": float(np.median(yr)), "pct_pagos_mayores_10%": float((yr > 0.10).mean())},
    }


def detect_shares_basis(ratios: pd.DataFrame, splits: dict) -> tuple[pd.DataFrame, dict]:
    """Las acciones en circulacion del balance (SharesOut, Etapa 7) pueden
    venir CRUDAS (las que la empresa reportaba en ese balance) o
    REEXPRESADAS por splits posteriores, igual que el precio.
    Se compara SharesOut justo antes de cada split contra el primer balance
    claramente posterior (entre 100 y 400 dias despues):
        CRUDO    : sube en la proporcion del split (x2 en un 2:1)
        AJUSTADO : no cambia (salvo recompras/emisiones normales)
    Esto decide si el MarketCap de la Etapa 7 (precio ajustado x SharesOut)
    esta mal (SharesOut crudo) o bien (SharesOut tambien ajustado)."""
    r = ratios.dropna(subset=["SharesOut"]).sort_values(["RIC", "RebalanceDate"])
    r = r[r["SharesOut"] > 0]
    g_by = {ric: g for ric, g in r.groupby("RIC")}
    rows = []
    for ric, lst in splits.items():
        g = g_by.get(ric)
        if g is None:
            continue
        d = g["RebalanceDate"].to_numpy(dtype="datetime64[ns]")
        s = g["SharesOut"].to_numpy(dtype=float)
        for eff, fac in lst:
            lf = float(np.log(fac))
            if abs(lf) < 0.4:
                continue
            e = np.datetime64(pd.Timestamp(eff))
            ib = np.searchsorted(d, e, side="left") - 1
            ia = np.searchsorted(d, e + np.timedelta64(100, "D"), side="left")
            if ib < 0 or ia >= len(d) or (e - d[ib]) > np.timedelta64(200, "D") \
                    or (d[ia] - e) > np.timedelta64(400, "D"):
                continue
            lr = float(np.log(s[ia] / s[ib]))
            if abs(lr + lf) < 0.25:
                b = "CRUDO"
            elif abs(lr) < 0.25:
                b = "AJUSTADO"
            else:
                b = "AMBIGUO"
            rows.append({"RIC": ric, "EffectiveDate": pd.Timestamp(eff), "Factor": fac,
                         "DateBefore": pd.Timestamp(d[ib]), "SharesBefore": s[ib],
                         "DateAfter": pd.Timestamp(d[ia]), "SharesAfter": s[ia],
                         "SharesRatio": float(np.exp(lr)), "ExpectedIfRaw": 1.0 / fac, "Basis": b})
    checks = pd.DataFrame(rows)
    n_raw = int((checks["Basis"] == "CRUDO").sum()) if len(checks) else 0
    n_adj = int((checks["Basis"] == "AJUSTADO").sum()) if len(checks) else 0
    summary = {
        "splits_chequeados": int(len(checks)),
        "SharesOut_CRUDO": n_raw,
        "SharesOut_AJUSTADO": n_adj,
        "AMBIGUO": int(len(checks) - n_raw - n_adj),
        "conclusion": ("CRUDO" if n_raw > n_adj else "AJUSTADO") if (n_raw + n_adj) else "SIN_DATOS",
    }
    return checks, summary


def prices_path(root) -> "Path":
    """Archivo de precios a usar: la base extendida a 1993-1994 (script 44)
    si existe; si no, la base original de la Etapa 3."""
    from pathlib import Path
    md = Path(root) / "Processed" / "MarketData"
    ext = md / "daily_prices_extended.csv"
    if ext.exists():
        print(f"  Usando precios EXTENDIDOS a 1993-1994: {ext.name}", flush=True)
        return ext
    return md / "daily_prices_observed.csv"
