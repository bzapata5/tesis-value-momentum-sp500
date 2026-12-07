"""
48_thesis_charts.py
===================
Graficos y tablas de la tesis, a partir de los resultados del motor 41 y de
la grilla de sensibilidad 46 (no recalcula carteras: lee lo ya guardado).

Requiere haber corrido antes:
    python pipeline\\46_sensitivity_grid.py
(usa sensitivity_daily_nav.csv, sensitivity_grid.csv y sensitivity_crises.csv)

Estrategias principales que se grafican
---------------------------------------
    Combinada 50/50   (caso base: 50% Value / 50% Momentum)
    Solo Value        (BE/ME + EBITDA/EV)
    Solo Momentum     (12-1)
    Universo pesos iguales (todo el universo liquido, sin seleccion por factores)
    S&P 500 TR        (benchmark, en gris)

Graficos (carpeta Processed/WalkForward/Charts/)
------------------------------------------------
  01_acumulado_log.png            evolucion de USD 1, escala logaritmica
  02_acumulado_lineal.png         evolucion acumulada, escala lineal (0% en el eje)
  02b_relativo_al_sp.png          riqueza de cada estrategia relativa al S&P (0% = igual)
  03_drawdown.png                 caidas desde maximos (cada estrategia vs S&P)
  04_retornos_anuales.png         retorno por ano: combinada vs S&P
  05_diferencia_anual.png         diferencia anual combinada - S&P
  06_sharpe_movil_36m.png         Sharpe movil de 3 anos
  07_exceso_movil_36m.png         exceso de retorno anualizado movil 3 anos vs S&P
  08_correlaciones.png            correlacion de retornos mensuales
  09_correlaciones_activas.png    correlacion de retornos ACTIVOS (menos el S&P)
  10_correlacion_movil_VM.png     correlacion movil 3 anos Value vs Momentum (activos)
  11_riesgo_retorno.png           volatilidad vs CAGR de las 21 configuraciones
  12_frontera_value_momentum.png  combinaciones Value/Momentum: por qué combinar
  13_crisis.png                   retorno en cada crisis
  14_sensibilidad.png             exceso de CAGR y t del alfa de cada configuracion
  15_subperiodos.png              CAGR por decada: combinada vs S&P

Tablas (misma carpeta)
----------------------
  tabla_metricas.csv          metricas completas de las estrategias principales
  tabla_correlaciones.csv     correlaciones de retornos mensuales
  tabla_covarianzas.csv       covarianzas anualizadas
  tabla_combinaciones_VM.csv  riesgo y retorno de cada mezcla Value/Momentum
  tabla_subperiodos.csv       CAGR por decada de cada estrategia y del S&P
                              (v4: cada periodo parte del cierre del dia habil anterior)
                              (v5: incluye la cartera de control, pesos iguales)
  tabla_sensibilidad_completa.csv  las 23 configuraciones, volatilidad con raiz de 252
                                   (igual que tabla_metricas), con filas listas para LaTeX

Uso (desde la carpeta del repo, con el entorno activado):
  python pipeline\\48_thesis_charts.py
  python pipeline\\48_thesis_charts.py --tesis   (sin titulos, para LaTeX: Charts/tesis/)
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import matplotlib.dates  # noqa: E402,F401
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))

# ---------------------------------------------------------------------------
# Ortografia de los graficos: los textos se escriben sin tildes (consola de Windows)
# y antes de guardar se corrigen todos ("ano" -> "año", etc.)
# ---------------------------------------------------------------------------
import re

_WORDS = {
    "evolucion": "evolución", "logaritmica": "logarítmica", "caidas": "caídas", "caida": "caída",
    "maximo": "máximo", "maxima": "máxima", "minimo": "mínimo", "ultimo": "último", "ultima": "última",
    "ano": "año", "anos": "años", "movil": "móvil", "moviles": "móviles",
    "correlacion": "correlación", "combinacion": "combinación", "configuracion": "configuración",
    "decada": "década", "decadas": "décadas", "elaboracion": "elaboración", "operacion": "operación",
    "ejecucion": "ejecución", "dia": "día", "dias": "días", "habil": "hábil", "exposicion": "exposición",
    "academicos": "académicos", "academico": "académico", "inversion": "inversión", "segun": "según",
    "estadisticamente": "estadísticamente", "petroleo": "petróleo", "inflacion": "inflación",
    "asiatica": "asiática", "gano": "ganó", "perdio": "perdió", "llego": "llegó", "conclusion": "conclusión",
    "parametros": "parámetros", "periodo": "período", "liquido": "líquido", "seleccion": "selección",
    "posicion": "posición", "area": "área", "analisis": "análisis", "tambien": "también",
    "despues": "después", "grafico": "gráfico", "rentabilidad": "rentabilidad", "mas": "más",
    "promedio": "promedio", "volatil": "volátil",
}
_PHRASES = [
    (r"\bCuanto más \(o menos\)", "Cuánto más (o menos)"),
    (r"\bCuanto llegó\b", "Cuánto llegó"),
    (r"\ble esta ganando\b", "le está ganando"),
    (r"\bTamano\b", "Tamaño"),
]
_RX = re.compile(r"\b(" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")\b", re.IGNORECASE)


def _case(src: str, dst: str) -> str:
    if src.isupper() and len(src) > 1:
        return dst.upper()
    if src[0].isupper():
        return dst[0].upper() + dst[1:]
    return dst


def acentos(s: str) -> str:
    if not s:
        return s
    out = _RX.sub(lambda m: _case(m.group(0), _WORDS[m.group(0).lower()]), s)
    for pat, rep in _PHRASES:
        out = re.sub(pat, rep, out)
    return out


def fix_figure_text(fig) -> None:
    """Corrige las tildes de todos los textos de la figura (se llama justo antes de guardar)."""
    from matplotlib.text import Text
    # etiquetas fijas de los ejes (barras por categoria): matplotlib las regenera al dibujar
    # a partir del formateador, asi que hay que corregir el formateador, no solo el texto
    from matplotlib.ticker import FuncFormatter
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for which in ("major", "minor"):
                fmt = axis.get_major_formatter() if which == "major" else axis.get_minor_formatter()
                if hasattr(fmt, "seq") and fmt.seq is not None:
                    fmt.seq = [acentos(str(x)) for x in fmt.seq]
                elif isinstance(fmt, FuncFormatter) and not getattr(fmt, "_con_acentos", False):
                    f0 = fmt.func
                    new = FuncFormatter(lambda x, pos=None, f0=f0: acentos(str(f0(x, pos))))
                    new._con_acentos = True
                    (axis.set_major_formatter if which == "major" else axis.set_minor_formatter)(new)
    for t in fig.findobj(Text):
        txt = t.get_text()
        if txt:
            new = acentos(txt)
            if new != txt:
                t.set_text(new)


TESIS = False   # --tesis: graficos sin titulo/subtitulo/fuente, para usar con epigrafes de LaTeX

# ---------------------------------------------------------------------------
# ESTILO (paleta categorica validada: azul, naranja, aqua, amarillo; benchmark gris)
# ---------------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
BENCH = "#404040"   # S&P 500 TR: gris oscuro (referencia)
POS, NEG, MID = "#3a7cc0", "#d13559", "#f0efec"

MAIN = [  # (clave en la grilla, etiqueta, color)
    ("base", "Combinada 50/50", "#940028"),
    ("wv100", "Solo Value", "#d13559"),
    ("wv0", "Solo Momentum", "#3a7cc0"),
    ("universe_ew", "Universo pesos iguales", "#a6a6a6"),
]
SP = ("SP500TR", "S&P 500 TR", BENCH)
# Nombres cortos para la version de la tesis (los mismos que se usan en el texto)
NOMBRES_TESIS = {"base": "Combinada", "wv100": "Solo value", "wv0": "Solo momentum",
                 "universe_ew": "Pesos iguales"}

TESIS_W = 8.0   # ancho (pulgadas) de los graficos en modo --tesis: en el PDF se ven casi a tamano real


def _fs(w, h):
    """Tamano de figura. En modo --tesis se achica a TESIS_W de ancho, asi las letras
    y las etiquetas quedan legibles cuando LaTeX lo ajusta al ancho de la pagina."""
    if TESIS and w > TESIS_W:
        return (TESIS_W, h * TESIS_W / w)
    return (w, h)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 10, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 9, "font.size": 10, "lines.linewidth": 1.8,
})


def log(m):
    print(m, flush=True)


def finish(fig, ax, path, title, subtitle=None, source=True, right=1.0):
    """Titulo, subtitulo y fuente; en modo --tesis se omiten (van en el epigrafe de LaTeX).
    Antes de guardar se corrigen las tildes de todos los textos (fix_figure_text)."""
    if not TESIS:
        ax.set_title(title, pad=26 if subtitle else 10, loc="left")
        if subtitle:
            ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=9.5, va="bottom")
        if source:
            fig.text(0.01, 0.005, "Fuente: elaboracion propia con datos de LSEG. Backtest 1995-2025, "
                     "costos de 10 pb por operacion, ejecucion al dia habil siguiente.",
                     color=INK2, fontsize=7.5, ha="left", va="bottom")
    fix_figure_text(fig)
    fig.tight_layout(rect=(0, 0.0 if TESIS else 0.03, right, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    if TESIS:   # PNG sin canal de transparencia: Overleaf compila mucho mas rapido
        from PIL import Image
        Image.open(path).convert("RGB").save(path, optimize=True)
    log(f"  {path.name}")


def end_label(ax, x, y, text, color, y_label=None):
    """Etiqueta al final de la linea, fuera del grafico; y_label permite correrla para no pisar otras."""
    ax.annotate(text, xy=(x, y), xytext=(x, y if y_label is None else y_label), textcoords="data",
                color=INK, fontsize=9.5 if TESIS else 8.5, va="center", ha="left", annotation_clip=False,
                bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=color, lw=1.2),
                arrowprops=None)


def spread_labels(values: dict, log_scale: bool, lo: float, hi: float, min_frac=0.055) -> dict:
    """Separa verticalmente las etiquetas finales (en fraccion del eje) para que no se pisen."""
    f = (lambda v: math.log10(v)) if log_scale else (lambda v: v)
    finv = (lambda u: 10 ** u) if log_scale else (lambda u: u)
    a, b = f(lo), f(hi)
    items = sorted(values.items(), key=lambda kv: kv[1])
    pos = [(f(v) - a) / (b - a) for _, v in items]
    for _ in range(200):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < min_frac:
                mid = (pos[i] + pos[i - 1]) / 2
                pos[i - 1], pos[i] = mid - min_frac / 2, mid + min_frac / 2
                moved = True
        if not moved:
            break
    # que ninguna etiqueta quede fuera del grafico (arriba o abajo)
    if pos and pos[-1] > 0.97:
        shift = pos[-1] - 0.97
        pos = [p - shift for p in pos]
    if pos and pos[0] < 0.03:
        shift = 0.03 - pos[0]
        pos = [p + shift for p in pos]
    return {k: finv(a + p * (b - a)) for (k, _), p in zip(items, pos)}


def _num_es(x, dec):
    """Numero con formato espanol: punto para miles y coma decimal (1.234,5)."""
    s = f"{x:,.{dec}f}"
    if s.lstrip("-").strip("0,.") == "":   # evita "-0"
        s = s.lstrip("-")
    return s.replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "\u2212")


def _tex_num(x, dec):
    """Numero para pegar en una tabla de LaTeX: coma decimal y $-$ para los negativos."""
    s = f"{abs(x):,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return ("$-$" + s) if round(x, dec) < 0 else s


def pct_fmt(dec=0):
    """Porcentaje con coma decimal; agrega decimales si la marca no es redonda
    (antes 2,5% se mostraba como "2%" y 7,5% como "8%")."""
    def f(v, _):
        x = v * 100
        d = dec
        while d < 2 and abs(x - round(x, d)) > 1e-6:
            d += 1
        return _num_es(x, d) + "%"
    return mticker.FuncFormatter(f)


# ---------------------------------------------------------------------------
# DATOS
# ---------------------------------------------------------------------------

def load_rf(root: Path) -> pd.Series:
    tb = pd.read_csv(root / "Processed" / "RiskFree" / "tbill_3m_daily.csv")
    tb["Date"] = pd.to_datetime(tb["Date"], errors="coerce")
    return tb.dropna().set_index("Date")["TBill3M_AnnualPct"].sort_index() / 100.0


def monthly(nav: pd.DataFrame, rf_daily: pd.Series):
    m = nav.resample("ME").last()
    r = m.pct_change().iloc[1:]
    rate = rf_daily.reindex(m.index, method="ffill")
    days = pd.Series(m.index, index=m.index).diff().dt.days
    rf = (rate.shift(1) * days / 365.0).iloc[1:]
    return r, rf


def metrics(v: pd.Series, b: pd.Series, rf_m: pd.Series, r_m: pd.Series, rb_m: pd.Series) -> dict:
    years = (v.index[-1] - v.index[0]).days / 365.25
    rd = v.pct_change().dropna()
    dd = v / v.cummax() - 1
    ex = r_m - rf_m
    down = ex[ex < 0]
    act = r_m - rb_m
    X = np.column_stack([np.ones(len(ex)), (rb_m - rf_m).to_numpy()])
    y = ex.to_numpy()
    beta_hat = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta_hat
    # Newey-West (3 rezagos)
    XtX = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, 4):
        w = 1 - l / 4
        G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None])
        S += w * (G + G.T)
    se = np.sqrt(np.diag(XtX @ S @ XtX))
    return {
        "CAGR": (v.iloc[-1] / v.iloc[0]) ** (1 / years) - 1,
        "Volatilidad anual (diaria)": rd.std() * math.sqrt(252),
        "Sharpe (mensual)": ex.mean() / ex.std() * math.sqrt(12),
        "Sortino (mensual)": ex.mean() * 12 / (math.sqrt((down ** 2).sum() / len(ex)) * math.sqrt(12)),
        "Max drawdown": dd.min(),
        "Peor mes": r_m.min(), "Mejor mes": r_m.max(),
        "Meses positivos": (r_m > 0).mean(),
        "Beta vs S&P": beta_hat[1],
        "Correlacion con S&P": np.corrcoef(r_m, rb_m)[0, 1],
        "Tracking error": act.std() * math.sqrt(12),
        "Information ratio": act.mean() * 12 / (act.std() * math.sqrt(12)) if act.std() > 0 else np.nan,
        "Alfa CAPM anual": beta_hat[0] * 12, "t alfa (Newey-West)": beta_hat[0] / se[0],
        "Valor final de USD 1": v.iloc[-1] / v.iloc[0],
    }


# ---------------------------------------------------------------------------
# GRAFICOS
# ---------------------------------------------------------------------------

def series_list(nav):
    out = [(k, lab, c) for k, lab, c in MAIN if k in nav.columns]
    return out


def chart_cumulative(nav, out, log_scale):
    fig, ax = plt.subplots(figsize=_fs(15, 8.5))
    g = nav.div(nav.bfill().iloc[0])   # cada serie relativa a SU primer valor disponible
    if not log_scale:
        g = g - 1.0   # escala lineal: ganancia acumulada, 0% sobre el eje
    items = series_list(nav) + [SP]
    for k, lab, c in items:
        ax.plot(g.index, g[k], color=c, lw=2.0 if k == "base" else 1.3, label=lab,
                zorder=3 if k == "base" else 2, ls=(0, (4, 2)) if k == "SP500TR" else "-")
    if log_scale:
        ax.set_yscale("log")
        ax.set_ylim(g.min().min() * 0.95, g.max().max() * 1.08)
    else:
        ax.set_ylim(min(0.0, g.min().min() * 1.05), g.max().max() * 1.04)
    lo, hi = ax.get_ylim()
    ys = spread_labels({k: g[k].iloc[-1] for k, _, _ in items}, log_scale, lo, hi,
                       min_frac=0.07 if TESIS else 0.045)
    span = g.index[-1] - g.index[0]
    x_lab = g.index[-1] + span * 0.008
    for k, lab, c in items:
        gain = g[k].iloc[-1] - (1.0 if log_scale else 0.0)
        txt = lab if TESIS else f"{lab}  {gain * 100:,.0f}%".replace(",", ".").replace("-", "\u2212")
        end_label(ax, x_lab, g[k].iloc[-1], txt, c, y_label=ys[k])
    if log_scale:
        # marcas "redondas" de ganancia: 0%, 50%, 100%, 200%, 400%, 900%, ...
        if TESIS:   # eje = valor de USD 1 invertido, marcas que se duplican (1, 2, 4, 8, ...)
            cands = [0.5, 1, 2, 4, 8, 16, 32, 64, 128]
            ax.yaxis.set_major_locator(mticker.FixedLocator([c_ for c_ in cands if lo <= c_ <= hi]))
            ax.yaxis.set_minor_locator(mticker.NullLocator())
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _num_es(v, 0 if v >= 1 else 1)))
            ax.set_ylabel("Valor de USD 1 invertido")
        else:
            cands = [0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50, 70, 100]
            ax.yaxis.set_major_locator(mticker.FixedLocator([c_ for c_ in cands if lo <= c_ <= hi]))
            ax.yaxis.set_minor_locator(mticker.NullLocator())
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{(v - 1) * 100:,.0f}%".replace(",", ".")))
        ttl, sub, fn = ("Evolucion acumulada (escala logaritmica)",
                        "Ganancia acumulada desde mayo 1995; misma distancia vertical = mismo retorno porcentual",
                        "01_acumulado_log.png")
    else:
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=10))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v * 100:,.0f}%".replace(",", ".")))
        ttl, sub, fn = ("Evolucion acumulada (escala lineal)", "Ganancia acumulada desde mayo 1995",
                        "02_acumulado_lineal.png")
    _year_ticks(ax, g.index)
    ax.set_xlim(g.index[0], g.index[-1] + span * (0.25 if TESIS else 0.14))   # margen DENTRO del grafico para las etiquetas
    ax.tick_params(labelsize=10.5)
    _legend(ax, len(items))
    finish(fig, ax, out / fn, ttl, sub)


def _legend(ax, n):
    """Leyenda: en la tesis va debajo del grafico, en una fila, para no tapar ninguna linea."""
    if TESIS:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=n, frameon=False,
                  handlelength=1.6, columnspacing=1.2)
    else:
        ax.legend(loc="upper left", ncol=1, fontsize=10.5)


def _year_ticks(ax, idx):
    """Anos pares como marcas, solo hasta la ultima fecha con datos (no en la zona de etiquetas)."""
    paso = 4 if TESIS else 2   # en la tesis el grafico es mas angosto: cada 4 anos para que no se pisen
    yrs = [pd.Timestamp(f"{y}-01-01") for y in range(idx[0].year + 1, idx[-1].year + 1) if y % paso == 0]
    ax.xaxis.set_major_locator(mticker.FixedLocator(matplotlib.dates.date2num(yrs)))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))


def chart_relative(nav, out):
    """Riqueza de cada estrategia dividida por la del S&P: 1 = igual al S&P.
    Es la forma mas clara de ver cuando y cuanto se separa cada una."""
    fig, ax = plt.subplots(figsize=_fs(15, 7.5))
    g = nav.div(nav.bfill().iloc[0])
    rel = g.div(g["SP500TR"], axis=0) - 1.0
    items = series_list(nav)
    if "base" in rel.columns:   # para describir el grafico en el texto con las fechas exactas
        rb = rel["base"]
        log("\n=== GRAFICO RELATIVO: maximos de la combinada (capital relativo al S&P) ===")
        for a, z in (("1995", "2009"), ("2010", "2019"), ("2020", "2025")):
            tramo = rb[a:z]
            log(f"  {a}-{z}: maximo {tramo.max() * 100:6.1f}% el {tramo.idxmax().date()}")
        for y in range(2013, 2019):
            log(f"  al inicio de {y}: {rb[str(y)].iloc[0] * 100:6.1f}%")
        log(f"  al final: {rb.iloc[-1] * 100:6.1f}%")
    # v5: capital relativo al S&P a fines de 2014 y al final, para la decada 2015-2025
    log("\n=== GRAFICO RELATIVO: fines de 2014 y final (v5) ===")
    for k, lab, _ in series_list(nav):
        r_ = rel[k].dropna()
        log(f"  {lab:24s} fines de 2014 {r_[:'2014-12-31'].iloc[-1] * 100:6.1f}%   final {r_.iloc[-1] * 100:6.1f}%")
    for k, lab, c in items:
        ax.plot(rel.index, rel[k], color=c, lw=2.0 if k == "base" else 1.3, label=lab, zorder=3 if k == "base" else 2)
    ax.axhline(0, color=INK2, lw=1.0)
    lo, hi = rel[[k for k, _, _ in items]].min().min(), rel[[k for k, _, _ in items]].max().max()
    pad = (hi - lo) * 0.06
    ax.set_ylim(lo - pad, hi + pad)
    ys = spread_labels({k: rel[k].iloc[-1] for k, _, _ in items}, False, lo - pad, hi + pad,
                       min_frac=0.075 if TESIS else 0.05)
    span = rel.index[-1] - rel.index[0]
    x_lab = rel.index[-1] + span * 0.008
    for k, lab, c in items:
        end_label(ax, x_lab, rel[k].iloc[-1], f"{lab}  {rel[k].iloc[-1] * 100:+,.0f}%".replace(",", ".").replace("-", "\u2212"), c, y_label=ys[k])
    ax.yaxis.set_major_formatter(pct_fmt())
    _year_ticks(ax, rel.index)
    ax.set_xlim(rel.index[0], rel.index[-1] + span * (0.25 if TESIS else 0.12))
    ax.tick_params(labelsize=10.5)
    _legend(ax, len(items))
    finish(fig, ax, out / "02b_relativo_al_sp.png", "Riqueza acumulada relativa al S&P 500 TR",
           "Cuanto mas (o menos) capital tiene cada estrategia que el S&P en cada fecha. 0% = igual al S&P. "
           "Subiendo = le esta ganando")


def chart_drawdown(nav, out):
    items = series_list(nav)
    fig, axes = plt.subplots(len(items), 1, figsize=_fs(10, 2.2 * len(items) + 0.8), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    dd_sp = nav["SP500TR"] / nav["SP500TR"].cummax() - 1
    for ax, (k, lab, c) in zip(axes, items):
        dd = nav[k] / nav[k].cummax() - 1
        ax.fill_between(dd_sp.index, dd_sp, 0, color=BENCH, alpha=0.25, lw=0, label="S&P 500 TR")
        ax.plot(dd.index, dd, color=c, lw=1.4, label=lab)
        ax.yaxis.set_major_formatter(pct_fmt())
        ax.text(0.005, 0.08, f"{lab}: peor caida {dd.min() * 100:.1f}%  |  S&P: {dd_sp.min() * 100:.1f}%",
                transform=ax.transAxes, color=INK, fontsize=8.5)
        ax.set_ylim(-0.75, 0.02)
    axes[0].legend(loc="lower right", ncol=2, handles=[
        plt.Line2D([], [], color=INK2, lw=1.4, label="Estrategia"),
        plt.Rectangle((0, 0), 1, 1, color=BENCH, alpha=0.25, label="S&P 500 TR")])
    fig.suptitle("")
    finish(fig, axes[0], out / "03_drawdown.png", "Caidas desde el maximo anterior (drawdown)",
           "Cuanto llego a perder cada estrategia desde su ultimo maximo; area gris = S&P 500 TR")


def chart_annual(nav, out):
    y = nav.resample("YE").last()
    first = nav.iloc[0]
    r = y.pct_change()
    r.iloc[0] = y.iloc[0] / first - 1
    yrs = r.index.year
    fig, ax = plt.subplots(figsize=_fs(11, 5.2))
    x = np.arange(len(yrs))
    w = 0.38
    ax.bar(x - w / 2 - 0.01, r["base"], w, color=MAIN[0][2], label=MAIN[0][1], zorder=3)
    ax.bar(x + w / 2 + 0.01, r["SP500TR"], w, color=BENCH, label="S&P 500 TR", zorder=3)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}" + ("*" if i == 0 else "") for i, a in enumerate(yrs)], rotation=90)
    ax.yaxis.set_major_formatter(pct_fmt())
    ax.legend(loc="upper left", ncol=2)
    finish(fig, ax, out / "04_retornos_anuales.png", "Retorno por ano calendario",
           "* 1995 parcial (desde el 31 de mayo)")

    d = (r["base"] - r["SP500TR"])
    fig, ax = plt.subplots(figsize=_fs(11, 4.8))
    ax.bar(x, d, 0.75, color=[POS if v >= 0 else NEG for v in d], zorder=3)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(a) for a in yrs], rotation=90)
    ax.yaxis.set_major_formatter(pct_fmt())
    ax.grid(False, axis="x")
    wins = int((d > 0).sum())
    finish(fig, ax, out / "05_diferencia_anual.png", "Diferencia anual: combinada menos S&P 500 TR",
           f"Azul: la combinada le gano al S&P ({wins} de {len(d)} anos). Rojo: perdio.")
    return r


def chart_rolling(r_m, rf_m, out):
    win = 36
    fig, ax = plt.subplots(figsize=_fs(10, 5.2))
    ex = r_m.sub(rf_m, axis=0)
    rs = ex.rolling(win).mean() / ex.rolling(win).std() * math.sqrt(12)
    for k, lab, c in series_list(r_m)[:3] + [SP]:
        ax.plot(rs.index, rs[k], color=c, lw=2.0 if k == "base" else 1.4, label=lab,
                ls="--" if k == "SP500TR" else "-")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.legend(loc="lower left", ncol=4)
    finish(fig, ax, out / "06_sharpe_movil_36m.png", "Sharpe movil de 3 anos",
           "Exceso de retorno sobre la letra del Tesoro / volatilidad, ventana de 36 meses")

    fig, ax = plt.subplots(figsize=_fs(10, 5.2))
    act = r_m.sub(r_m["SP500TR"], axis=0)
    roll = (1 + act).rolling(win).apply(np.prod, raw=True) ** (12 / win) - 1
    for k, lab, c in series_list(r_m):
        ax.plot(roll.index, roll[k], color=c, lw=2.0 if k == "base" else 1.4, label=lab)
    ax.axhline(0, color=INK2, lw=0.9)
    ax.yaxis.set_major_formatter(pct_fmt())
    ax.legend(loc="upper right", ncol=2)
    finish(fig, ax, out / "07_exceso_movil_36m.png", "Exceso de retorno anualizado sobre el S&P, ventana movil de 3 anos",
           "Por encima de 0%: la estrategia le gano al S&P en los 3 anos previos")


def heatmap(mat: pd.DataFrame, out_path, title, subtitle):
    cmap = LinearSegmentedColormap.from_list("div", [NEG, MID, POS])
    fig, ax = plt.subplots(figsize=_fs(7.6, 6.2))
    im = ax.imshow(mat.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(mat)))
    ax.set_yticks(range(len(mat)))
    ax.set_xticklabels(mat.columns, rotation=30, ha="right")
    ax.set_yticklabels(mat.index)
    ax.grid(False)
    for i in range(len(mat)):
        for j in range(len(mat)):
            v = mat.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if abs(v) > 0.6 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2)
    finish(fig, ax, out_path, title, subtitle)


def chart_correlations(r_m, out):
    names = {k: lab for k, lab, _ in series_list(r_m)}
    names["SP500TR"] = "S&P 500 TR"
    cols = [c for c in names if c in r_m.columns]
    corr = r_m[cols].corr().rename(index=names, columns=names)
    heatmap(corr, out / "08_correlaciones.png", "Correlacion de retornos mensuales",
            "1995-2025. Todas las estrategias se mueven muy juntas con el mercado")
    act = r_m[cols].sub(r_m["SP500TR"], axis=0).drop(columns="SP500TR")
    corr_a = act.corr().rename(index=names, columns=names)
    heatmap(corr_a, out / "09_correlaciones_activas.png", "Correlacion de retornos activos",
            "Lo que cada estrategia hace distinto del mercado. Negativo = se compensan")
    return corr, corr_a, act


def chart_rolling_corr(act, out):
    if "wv100" not in act.columns or "wv0" not in act.columns:
        return
    rc = act["wv100"].rolling(36).corr(act["wv0"])
    fig, ax = plt.subplots(figsize=_fs(10, 4.8))
    ax.fill_between(rc.index, rc, 0, where=rc < 0, color=POS, alpha=0.25, lw=0)
    ax.fill_between(rc.index, rc, 0, where=rc >= 0, color=NEG, alpha=0.25, lw=0)
    ax.plot(rc.index, rc, color=INK, lw=1.4)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-1, 1)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _num_es(v, 2)))   # coma decimal
    full = act["wv100"].corr(act["wv0"])
    finish(fig, ax, out / "10_correlacion_movil_VM.png",
           "Correlacion movil de 3 anos entre Value y Momentum (retornos activos)",
           f"Azul: se compensan (combinar baja el riesgo). Correlacion de todo el periodo: {full:.2f}")


def chart_risk_return(grid, out):
    fig, ax = plt.subplots(figsize=_fs(10, 6))
    hl = {"base": MAIN[0], "wv100": MAIN[1], "wv0": MAIN[2], "universe_ew": MAIN[3]}
    others = grid[~grid["Clave"].isin(hl)]
    ax.scatter(others["Volatilidad"], others["CAGR"], s=46, color="#BFBFBF", edgecolor=SURFACE, lw=1.5,
               zorder=2, label="Otras configuraciones")
    for _, r in grid[grid["Clave"].isin(hl)].iterrows():
        k, lab, c = hl[r["Clave"]]
        ax.scatter(r["Volatilidad"], r["CAGR"], s=90, color=c, edgecolor=SURFACE, lw=2, zorder=3)
        ax.annotate(lab, (r["Volatilidad"], r["CAGR"]), xytext=(8, 4), textcoords="offset points", fontsize=9, color=INK)
    sp = grid.iloc[0]
    vol_sp = None
    if "Volatilidad_SP" in grid.columns:
        vol_sp = sp["Volatilidad_SP"]
    if vol_sp is not None and pd.notna(vol_sp):
        ax.scatter(vol_sp, sp["CAGR_SP"], s=90, color=BENCH, marker="D", edgecolor=SURFACE, lw=2, zorder=3)
        ax.annotate("S&P 500 TR", (vol_sp, sp["CAGR_SP"]), xytext=(8, -12), textcoords="offset points", fontsize=9)
    else:
        ax.axhline(sp["CAGR_SP"], color=BENCH, ls="--", lw=1.2)
        ax.text(ax.get_xlim()[0], sp["CAGR_SP"], " CAGR del S&P 500 TR", color=INK2, fontsize=8.5, va="bottom")
    ax.xaxis.set_major_formatter(pct_fmt(1))
    ax.yaxis.set_major_formatter(pct_fmt(1))
    ax.set_xlabel("Volatilidad anual (datos diarios)")
    ax.set_ylabel("CAGR")
    ax.legend(loc="best")
    finish(fig, ax, out / "11_riesgo_retorno.png", f"Riesgo y retorno de las {len(grid)} configuraciones",
           "Todas quedan en una franja angosta alrededor del S&P: la conclusion no depende de los parametros")


def chart_frontier(r_m, rf_m, grid, out):
    if "wv100" not in r_m or "wv0" not in r_m:
        return None
    rv, rm = r_m["wv100"], r_m["wv0"]
    rows = []
    for w in np.linspace(0, 1, 21):
        mix = w * rv + (1 - w) * rm
        n = len(mix)
        cagr = (1 + mix).prod() ** (12 / n) - 1
        vol = mix.std() * math.sqrt(12)
        ex = mix - rf_m
        rows.append({"PesoValue": w, "CAGR": cagr, "Volatilidad": vol,
                     "Sharpe": ex.mean() / ex.std() * math.sqrt(12)})
    fr = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=_fs(10, 6))
    ax.plot(fr["Volatilidad"], fr["CAGR"], color=INK2, lw=1.6, zorder=2,
            label="Mezcla de las dos carteras (Value y Momentum por separado)")
    for w in (0, 0.25, 0.5, 0.75, 1.0):
        rr = fr.iloc[(fr["PesoValue"] - w).abs().idxmin()]
        ax.scatter(rr["Volatilidad"], rr["CAGR"], s=28, color=INK2, zorder=3)
        ax.annotate(f"{int(w * 100)}% V", (rr["Volatilidad"], rr["CAGR"]), xytext=(-8, -14),
                    textcoords="offset points", fontsize=8, color=INK2)
    # combinacion por score (corridas reales)
    keys = [("wv0", 0), ("wv25", 25), ("base", 50), ("wv75", 75), ("wv100", 100)]
    pts = []
    for k, w in keys:
        if k in r_m.columns:
            s = r_m[k]
            pts.append((s.std() * math.sqrt(12), (1 + s).prod() ** (12 / len(s)) - 1, w))
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=MAIN[0][2], lw=1.6, ls=":", zorder=2)
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=80, color=MAIN[0][2], edgecolor=SURFACE, lw=2,
                   zorder=4, label="Combinacion por score (una sola cartera, corridas del motor)")
        for vx, cy, w in pts:
            ax.annotate(f"{w}% V", (vx, cy), xytext=(8, 4), textcoords="offset points", fontsize=8.5, color=INK)
    s = r_m["SP500TR"]
    ax.scatter(s.std() * math.sqrt(12), (1 + s).prod() ** (12 / len(s)) - 1, s=90, marker="D", color=BENCH,
               edgecolor=SURFACE, lw=2, zorder=4, label="S&P 500 TR")
    ax.xaxis.set_major_formatter(pct_fmt(1))
    ax.yaxis.set_major_formatter(pct_fmt(1))
    ax.set_xlabel("Volatilidad anual (mensual)")
    ax.set_ylabel("CAGR")
    ax.legend(loc="lower right")
    rho = rv.corr(rm)
    finish(fig, ax, out / "12_frontera_value_momentum.png", "Combinar Value y Momentum",
           f"Correlacion de retornos mensuales Value-Momentum: {rho:.2f}. Con correlacion < 1, mezclar baja la "
           f"volatilidad respecto del promedio")
    return fr


def chart_crises(crises, out):
    if crises is None or crises.empty:
        return
    keys = [k for k, _, _ in MAIN[:3]]
    c = crises[crises["Clave"].isin(keys)]
    if c.empty:
        return
    eps = list(dict.fromkeys(c["Episodio"]))
    fig, ax = plt.subplots(figsize=_fs(11, 5.6))
    x = np.arange(len(eps))
    w = 0.2
    sp = c[c["Clave"] == "base"].set_index("Episodio")["SP500TR"].reindex(eps)
    series = [(k, lab, col) for k, lab, col in MAIN[:3]] + [("SP", "S&P 500 TR", BENCH)]
    for i, (k, lab, col) in enumerate(series):
        vals = sp if k == "SP" else c[c["Clave"] == k].set_index("Episodio")["Cartera"].reindex(eps)
        ax.bar(x + (i - 1.5) * (w + 0.015), vals, w, color=col, label=lab, zorder=3)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x)
    short = {"Crisis asiatica/LTCM 1998": "LTCM\n1998", "Burbuja puntocom 2000-02": "Puntocom\n2000-02",
             "Crisis financiera 2007-09": "Crisis financiera\n2007-09", "Deuda europea / rebaja EEUU 2011": "Deuda europea\n2011",
             "Petroleo / China 2015-16": "Petroleo/China\n2015-16", "Suba de tasas Q4 2018": "Tasas\nQ4 2018",
             "COVID 2020": "COVID\n2020", "Inflacion / tasas 2022": "Inflacion\n2022"}
    ax.set_xticklabels([short.get(e, e) for e in eps], fontsize=8.5)
    ax.yaxis.set_major_formatter(pct_fmt())
    ax.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.30))
    finish(fig, ax, out / "13_crisis.png", "Retorno en cada crisis (del pico al piso del S&P)",
           "Episodios definidos de antemano con las fechas del S&P 500, no elegidos mirando la cartera")


def chart_sensitivity(grid, out):
    g = grid.copy().iloc[::-1]
    fig, ax = plt.subplots(figsize=_fs(10, 0.36 * len(g) + 1.6))
    y = np.arange(len(g))
    cols = [MAIN[0][2] if k == "base" else ("#a6a6a6" if k == "universe_ew" else "#BFBFBF") for k in g["Clave"]]
    ax.barh(y, g["Exceso_CAGR"], 0.7, color=cols, zorder=3)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(g["Descripcion"], fontsize=8.5)
    ax.xaxis.set_major_formatter(pct_fmt(1))
    xmax = max(g["Exceso_CAGR"].max(), 0.001)
    for yi, (ex, t) in enumerate(zip(g["Exceso_CAGR"], g["t_Alfa"])):
        ax.text(max(ex, 0) + xmax * 0.02, yi, f"t alfa = {t:.2f}", va="center", fontsize=8, color=INK2)
    ax.set_xlim(min(g["Exceso_CAGR"].min() * 1.3, -0.002), xmax * 1.35)
    ax.set_xlabel("CAGR por encima del S&P 500 TR")
    ax.grid(axis="y", visible=False)
    finish(fig, ax, out / "14_sensibilidad.png", "Sensibilidad: exceso de CAGR de cada configuracion",
           "Ninguna tiene alfa estadisticamente significativo (t < 2). Azul oscuro = caso base")


def chart_subperiods(nav, out):
    periods = [("1995-2004", "1995-05-31", "2004-12-31"), ("2005-2014", "2005-01-01", "2014-12-31"),
               ("2015-2025", "2015-01-01", "2025-12-31")]
    items = series_list(nav)[:4] + [SP]   # v5: combinada, value, momentum, control y S&P
    fig, ax = plt.subplots(figsize=_fs(10, 5.2))
    x = np.arange(len(periods))
    w = 0.16
    tabla = {}
    for i, (k, lab, c) in enumerate(items):
        vals = []
        s_all = nav[k].dropna()
        for _, a, z in periods:
            # v4: cada periodo se mide desde el CIERRE del ultimo dia habil ANTERIOR a su inicio
            # (2005-2014 parte del cierre del 31/12/2004). La v3 partia del cierre del primer dia
            # del periodo y dejaba afuera su rendimiento (p. ej. el -0,8% del S&P el 3/1/2005).
            # El primer periodo no tiene dia previo: arranca con la inversion inicial.
            prev = s_all[s_all.index < a]
            hasta = s_all[s_all.index <= z]
            v0, d0 = (prev.iloc[-1], prev.index[-1]) if len(prev) else (s_all.iloc[0], s_all.index[0])
            v1, d1 = hasta.iloc[-1], hasta.index[-1]
            yrs = (d1 - d0).days / 365.25
            vals.append((v1 / v0) ** (1 / yrs) - 1)
        tabla[lab] = vals
        ax.bar(x + (i - (len(items) - 1) / 2) * (w + 0.01), vals, w, color=c, label=lab, zorder=3)
    # misma informacion en tabla (para citar los numeros en la tesis)
    tab = pd.DataFrame(tabla, index=[p[0] for p in periods])
    tab.index.name = "Periodo"
    tab["Combinada menos S&P"] = tab[items[0][1]] - tab[SP[1]]
    tab.to_csv(out / "tabla_subperiodos.csv")
    log("\n=== CAGR POR DECADA (tabla_subperiodos.csv) ===")
    log((tab * 100).round(2).to_string())
    log("  Filas para el Cuadro de rendimiento por decada (LaTeX):")
    for per, row in tab.iterrows():
        log("    " + per + " & " + " & ".join(_tex_num(v * 100, 2) for v in row.values) + r" \\")
    # v5: cuanto de la diferencia con el S&P se explica por ponderar en partes iguales
    if len(items) >= 5:
        comb, ctrl, spl = items[0][1], items[3][1], SP[1]
        log("  Descomposicion (puntos por ano): combinada - S&P = (control - S&P) + (combinada - control)")
        for per, row in tab.iterrows():
            log(f"    {per}: {(row[comb] - row[spl]) * 100:6.2f} = {(row[ctrl] - row[spl]) * 100:6.2f}"
                f" + {(row[comb] - row[ctrl]) * 100:6.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in periods])
    ax.yaxis.set_major_formatter(pct_fmt())
    ax.axhline(0, color=INK2, lw=0.8)
    ax.legend(loc="upper right", ncol=2)
    finish(fig, ax, out / "15_subperiodos.png", "CAGR por decada", "1995 desde el 31 de mayo")


def conteo_seleccion(wf, grid):
    """Cuantas empresas liquidas, con puntaje y seleccionadas hubo en cada fecha del caso base,
    para citar los rangos exactos en la tesis. Busca en la carpeta del caso base un CSV con las
    columnas RebalanceDate y Selected (la auditoria de seleccion del motor)."""
    try:
        carpeta = wf / grid.set_index("Clave").loc["base", "Carpeta"]
    except Exception:
        return
    if not carpeta.exists():
        log(f"\n(conteo de seleccion: no existe {carpeta})")
        return
    for f in sorted(carpeta.glob("*.csv")):
        try:
            cols = pd.read_csv(f, nrows=0).columns
        except Exception:
            continue
        if not {"RebalanceDate", "Selected"}.issubset(cols):
            continue
        use = [c for c in ("RebalanceDate", "IsLiquid", "Score", "Selected") if c in cols]
        d = pd.read_csv(f, usecols=use)
        es_true = lambda s: s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])
        d["Selected"] = es_true(d["Selected"])
        agg = {"seleccionadas": ("Selected", "sum")}
        if "IsLiquid" in d.columns:
            d["IsLiquid"] = es_true(d["IsLiquid"])
            agg["liquidas"] = ("IsLiquid", "sum")
        if "Score" in d.columns:
            agg["con_puntaje"] = ("Score", lambda s: s.notna().sum())
        c = d.groupby("RebalanceDate").agg(**agg)
        log(f"\n=== CANTIDAD DE EMPRESAS POR FECHA (caso base, {f.name}, {len(c)} fechas) ===")
        for col in c.columns:
            log(f"  {col:14s} min {c[col].min():4d} ({c[col].idxmin()})  max {c[col].max():4d} ({c[col].idxmax()})"
                f"  mediana {c[col].median():.0f}")
        return
    log(f"\n(conteo de seleccion: no encontre en {carpeta} un CSV con RebalanceDate y Selected)")


ETIQUETAS_SENS = [  # (clave en la grilla, etiqueta en la tesis), en el orden del anexo
    ("base", r"Caso base"),
    ("wv0", r"Solo \eng{momentum}"),
    ("wv25", r"25\,\% \eng{value} y 75\,\% \eng{momentum}"),
    ("wv75", r"75\,\% \eng{value} y 25\,\% \eng{momentum}"),
    ("wv100", r"Solo \eng{value}"),
    ("bm_only", r"\eng{Value} solo con BE/ME"),
    ("ev_only", r"\eng{Value} solo con EBITDA/EV"),
    ("fin_ex", r"Financieras solo con BE/ME"),
    ("top10", r"El 10\,\% con mejor puntaje"),
    ("top30", r"El 30\,\% con mejor puntaje"),
    ("invvol", r"Pesos por inversa de volatilidad"),
    ("rank", r"Pesos según la posición en el orden"),
    ("score", r"Pesos según el puntaje"),
    ("no_sector_cap", r"Sin tope por sector"),
    ("since_first", r"Incluye ex miembros del índice"),
    ("monthly", r"Rebalanceo mensual"),
    ("monthly_frozen", r"Rebalanceo mensual, \eng{value} trimestral"),
    ("semi", r"Rebalanceo semestral"),
    ("annual", r"Rebalanceo anual"),
    ("lag0", r"Ejecución el mismo día"),
    ("cost0", r"Sin costos"),
    ("cost25", r"Costos de 25 pb"),
    ("universe_ew", r"Cartera de control"),
]


def tabla_sensibilidad_completa(nav_raw, grid, out):
    """Las 23 configuraciones con la volatilidad calculada IGUAL que en el cuadro de metricas
    (desvio de los rendimientos diarios x raiz de 252). La grilla del 46 anualiza con los dias
    habiles observados por ano (~251,7), por eso su volatilidad da ~0,07% menos en terminos
    relativos. Rendimiento, diferencia, alpha y t se toman de la grilla (coinciden con el cuadro
    de metricas). Cada configuracion usa sus propias fechas (la de ejecucion el mismo dia
    arranca un dia antes)."""
    g = grid.set_index("Clave")
    filas = []
    for k, etiqueta in ETIQUETAS_SENS:
        if k not in g.index or k not in nav_raw.columns:
            log(f"  AVISO: falta la configuracion {k} en la grilla o en el NAV diario")
            continue
        s = nav_raw[k].dropna()
        vol252 = s.pct_change().dropna().std() * math.sqrt(252)
        anos = (s.index[-1] - s.index[0]).days / 365.25
        cagr_nav = (s.iloc[-1] / s.iloc[0]) ** (1 / anos) - 1
        r = g.loc[k]
        filas.append({"Clave": k, "Etiqueta": etiqueta, "CAGR": r["CAGR"], "CAGR_SP": r["CAGR_SP"],
                      "Diferencia": r["Exceso_CAGR"], "Volatilidad": vol252,
                      "Volatilidad_grilla": r["Volatilidad"], "Alfa": r["Alfa_CAPM_anual"],
                      "t": r["t_Alfa"], "CAGR_desde_NAV": cagr_nav})
    t = pd.DataFrame(filas)
    t.to_csv(out / "tabla_sensibilidad_completa.csv", index=False)
    log("\n=== SENSIBILIDAD: LAS 23 CONFIGURACIONES (tabla_sensibilidad_completa.csv) ===")
    log("  Control: CAGR recalculado desde el NAV menos CAGR de la grilla, maximo "
        f"{(t['CAGR_desde_NAV'] - t['CAGR']).abs().max() * 100:.4f} puntos (deberia ser ~0)")
    log("  Filas para LaTeX (rendimiento, diferencia, volatilidad con raiz de 252, alpha, t):")
    for _, r in t.iterrows():
        nums = [_tex_num(r["CAGR"] * 100, 2), _tex_num(r["Diferencia"] * 100, 2),
                _tex_num(r["Volatilidad"] * 100, 2), _tex_num(r["Alfa"] * 100, 2), _tex_num(r["t"], 2)]
        log(f"    {r['Etiqueta']} & " + " & ".join(nums) + r" \\")
    return t


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--tesis", action="store_true",
                    help="graficos sin titulo ni fuente (para la tesis en LaTeX), en Charts/tesis/")
    args = ap.parse_args()
    global TESIS
    TESIS = args.tesis
    if TESIS:   # fondo blanco, igual que la pagina del PDF, letras algo mas grandes y nombres cortos
        plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                             "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
                             "font.size": 10.5, "axes.labelsize": 10.5,
                             # lineamientos de la tesis: graficos en Arial
                             "font.family": "sans-serif",
                             "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]})
        global MAIN
        MAIN = [(k, NOMBRES_TESIS.get(k, lab), c) for k, lab, c in MAIN]
    if args.data_root:
        root = Path(args.data_root)
    else:
        from config import DATA_ROOT
        root = Path(DATA_ROOT)
    wf = root / "Processed" / "WalkForward"
    out = wf / "Charts" / ("tesis" if TESIS else "")
    out.mkdir(parents=True, exist_ok=True)

    nav = pd.read_csv(wf / "sensitivity_daily_nav.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    nav = nav.dropna(how="all")
    # las configuraciones no arrancan todas el mismo dia (p.ej. la de ejecucion el mismo dia
    # empieza un dia antes): se toma como inicio el primer dia en que TODAS las principales tienen valor
    nav = nav.apply(pd.to_numeric, errors="coerce")
    nav_raw = nav.copy()   # sin recortar: cada configuracion con sus propias fechas
    main_cols = [k for k, _, _ in MAIN if k in nav.columns] + ["SP500TR"]
    complete = nav[main_cols].dropna()
    if complete.empty:
        raise SystemExit("No hay ningun dia con todas las series principales: revisar sensitivity_daily_nav.csv")
    nav = nav.loc[complete.index[0]:].ffill()
    log(f"Version 48 v5 | inicio comun {nav.index[0].date()} | fin {nav.index[-1].date()}")
    for k in main_cols:
        s_ = nav[k].dropna()
        log(f"  {k:12s} datos {len(s_):6d}  primer valor {s_.iloc[0]:10.2f}  ultimo {s_.iloc[-1]:12.2f}")
    grid = pd.read_csv(wf / "sensitivity_grid.csv")
    crises = pd.read_csv(wf / "sensitivity_crises.csv") if (wf / "sensitivity_crises.csv").exists() else None
    missing = [k for k, _, _ in MAIN if k not in nav.columns]
    if missing:
        log(f"AVISO: faltan en la grilla {missing}; esos graficos se omiten (correr el 46 completo).")
    rf_daily = load_rf(root)
    r_m, rf_m = monthly(nav, rf_daily)

    # volatilidad del S&P para el grafico de riesgo-retorno
    grid["Volatilidad_SP"] = nav["SP500TR"].pct_change().std() * math.sqrt(252)

    log(f"Graficos en {out}:")
    chart_cumulative(nav, out, log_scale=True)
    chart_cumulative(nav, out, log_scale=False)
    chart_relative(nav, out)
    chart_drawdown(nav, out)
    chart_annual(nav, out)
    chart_rolling(r_m, rf_m, out)
    corr, corr_a, act = chart_correlations(r_m, out)
    chart_rolling_corr(act, out)
    chart_risk_return(grid, out)
    fr = chart_frontier(r_m, rf_m, grid, out)
    chart_crises(crises, out)
    chart_sensitivity(grid, out)
    chart_subperiods(nav, out)
    tabla_sensibilidad_completa(nav_raw, grid, out)
    conteo_seleccion(wf, grid)

    # ---- tablas
    names = {k: lab for k, lab, _ in MAIN}
    names["SP500TR"] = "S&P 500 TR"
    rows = {}
    for k in [k for k in list(names) if k in nav.columns]:
        rows[names[k]] = metrics(nav[k], nav["SP500TR"], rf_m, r_m[k], r_m["SP500TR"])
        if k == "SP500TR":
            for col in ("Beta vs S&P", "Correlacion con S&P", "Tracking error", "Information ratio",
                        "Alfa CAPM anual", "t alfa (Newey-West)"):
                rows[names[k]][col] = np.nan
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "tabla_metricas.csv")
    corr.to_csv(out / "tabla_correlaciones.csv")
    cols = [k for k in names if k in r_m.columns]
    (r_m[cols].cov() * 12).rename(index=names, columns=names).to_csv(out / "tabla_covarianzas.csv")
    if fr is not None:
        fr.to_csv(out / "tabla_combinaciones_VM.csv", index=False)

    # ---- explicacion numerica de por que combinar
    pd.set_option("display.width", 200)
    log("\n=== METRICAS (1995-2025) ===")
    fmt = tab.copy().astype(object)
    for idx in fmt.index:
        for c in fmt.columns:
            v = tab.loc[idx, c]
            fmt.loc[idx, c] = "-" if pd.isna(v) else (f"{v:.3f}" if idx in ("Sharpe (mensual)", "Sortino (mensual)", "Beta vs S&P",
                                                    "Correlacion con S&P", "Information ratio", "t alfa (Newey-West)",
                                                    "Valor final de USD 1") else f"{v * 100:.2f}%")
    log(fmt.to_string())
    if {"wv100", "wv0"}.issubset(r_m.columns):
        sv, sm = r_m["wv100"].std() * math.sqrt(12), r_m["wv0"].std() * math.sqrt(12)
        rho = r_m["wv100"].corr(r_m["wv0"])
        mix = math.sqrt(0.25 * sv ** 2 + 0.25 * sm ** 2 + 2 * 0.25 * rho * sv * sm)
        rho_a = corr_a.iloc[1, 2] if corr_a.shape[0] > 2 else np.nan
        log("\n=== POR QUE COMBINAR (retornos mensuales) ===")
        log(f"  Volatilidad Value {sv:.2%} | Momentum {sm:.2%} | correlacion {rho:.2f}")
        log(f"  Mezcla 50/50 de las dos carteras: sqrt(0.25 sV^2 + 0.25 sM^2 + 2 x 0.25 x rho x sV x sM) = {mix:.2%}")
        log(f"  (si la correlacion fuera 1 seria el promedio: {(sv + sm) / 2:.2%})")
        log(f"  Correlacion de los retornos ACTIVOS (menos el S&P) Value vs Momentum: {rho_a:.2f}")
        if rho_a < -0.1:
            log("  -> Ambas comparten la exposicion al mercado (correlacion alta), pero lo que cada una hace DISTINTO")
            log("     del mercado se compensa (correlacion activa negativa): por eso combinarlas baja el riesgo relativo.")
        elif rho_a < 0.3:
            log("  -> Lo que cada una hace distinto del mercado esta poco relacionado: combinarlas diversifica el")
            log("     riesgo relativo al S&P, aunque no lo compensa del todo.")
        else:
            log("  -> Lo que cada una hace distinto del mercado esta positivamente relacionado: combinarlas")
            log("     diversifica poco.")
    log(f"\nTablas en {out}")


if __name__ == "__main__":
    main()
