"""
55_factor_regressions.py
========================
Evaluacion de las carteras con los FACTORES ACADEMICOS de Kenneth French
(Fama-French 3 y 5 factores + Momentum de Carhart).

Pregunta que responde: el exceso de retorno de la estrategia, ¿es ALFA
(habilidad de seleccion que ningun factor conocido explica) o es simplemente
EXPOSICION a primas ya documentadas (mercado, tamaño, value, momentum,
rentabilidad, inversion)?

Modelos (retornos mensuales en exceso de la tasa libre de riesgo de French)
------------------------------------------------------------------------
  CAPM      R - RF = a + b*(Mkt-RF)
  FF3       + s*SMB + h*HML
  Carhart   FF3 + m*MOM
  FF5+MOM   Mkt-RF, SMB, HML, RMW, CMA, MOM
Errores estandar Newey-West (3 rezagos). Alfa anualizado = alfa mensual x 12.

Ademas: retorno anualizado de los propios factores de French por subperiodo
(1995-2004, 2005-2014, 2015-2025) para poner los resultados en contexto: si
HML (value) rindio poco en un periodo, ninguna cartera value long-only podia
lucirse en ese periodo.

Datos de French
---------------
Se bajan solos de la biblioteca de Kenneth French (Dartmouth) a
Raw/FamaFrench/. Si tu red no los deja bajar, descargalos a mano de
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
  (F-F_Research_Data_Factors_CSV.zip, F-F_Momentum_Factor_CSV.zip,
   F-F_Research_Data_5_Factors_2x3_CSV.zip)
y ponelos (zip o csv) en esa carpeta.

Entradas: Processed/WalkForward/sensitivity_daily_nav.csv (script 46)
Salidas (Processed/WalkForward/Charts/):
  tabla_regresiones_factoriales.csv     todas las configuraciones x modelos
  tabla_regresiones_subperiodos.csv     Carhart por subperiodo (carteras principales)
  tabla_premios_french.csv              retorno anual de cada factor por subperiodo
  16_cargas_factoriales.png             exposiciones (Carhart) de las carteras principales
  17_alfa_por_modelo.png                alfa e intervalo de confianza segun el modelo
  18_premios_french.png                 primas de los factores academicos por subperiodo

Uso:
  python pipeline\\55_factor_regressions.py
  python pipeline\\55_factor_regressions.py --tesis   (sin titulos, para LaTeX: Charts/tesis/)
"""
from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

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



def _num_es(x, dec):
    """Numero con formato espanol: punto para miles y coma decimal (1.234,5)."""
    s = f"{x:,.{dec}f}"
    if s.lstrip("-").strip("0,.") == "":   # evita "-0"
        s = s.lstrip("-")
    return s.replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "\u2212")


def pct_fmt(dec=0):
    """Porcentaje con coma decimal; agrega decimales si la marca no es redonda."""
    def f(v, _):
        x = v * 100
        d = dec
        while d < 2 and abs(x - round(x, d)) > 1e-6:
            d += 1
        return _num_es(x, d) + "%"
    return mticker.FuncFormatter(f)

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


TESIS = False   # --tesis: graficos sin titulo ni fuente, en Charts/tesis/

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {"ff3": "F-F_Research_Data_Factors_CSV.zip",
         "mom": "F-F_Momentum_Factor_CSV.zip",
         "ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip"}
NW_LAGS = 3
SUBPERIODS = [("1995-2004", "1995-06-01", "2004-12-31"), ("2005-2014", "2005-01-01", "2014-12-31"),
              ("2015-2025", "2015-01-01", "2025-12-31")]

SURFACE, INK, INK2, GRID, BENCH = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#404040"
MAIN = [("base", "Combinada 50/50", "#940028"), ("wv100", "Solo Value", "#d13559"),
        ("wv0", "Solo Momentum", "#3a7cc0"), ("universe_ew", "Universo pesos iguales", "#a6a6a6")]
NOMBRES_TESIS = {"base": "Combinada", "wv100": "Solo value", "wv0": "Solo momentum",
                 "universe_ew": "Pesos iguales"}
TESIS_W = 8.0   # ancho (pulgadas) de los graficos en modo --tesis


def _fs(w, h):
    """En modo --tesis achica la figura a TESIS_W de ancho para que las letras queden legibles en el PDF."""
    if TESIS and w > TESIS_W:
        return (TESIS_W, h * TESIS_W / w)
    return (w, h)
FACTOR_NAMES = {"Mkt-RF": "Mercado", "SMB": "Tamaño (SMB)", "HML": "Value (HML)", "MOM": "Momentum (MOM)",
                "RMW": "Rentabilidad (RMW)", "CMA": "Inversion (CMA)"}
MODELS = {"CAPM": ["Mkt-RF"], "FF3": ["Mkt-RF", "SMB", "HML"], "Carhart": ["Mkt-RF", "SMB", "HML", "MOM"],
          "FF5+MOM": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 10, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 9, "font.size": 10,
})


def log(m):
    print(m, flush=True)


# ---------------------------------------------------------------------------
# Datos de French
# ---------------------------------------------------------------------------
def _read_text(ff_dir: Path, fname: str) -> str:
    z = ff_dir / fname
    csv = ff_dir / fname.replace("_CSV.zip", ".csv")
    if not z.exists() and not csv.exists():
        url = BASE_URL + fname
        log(f"  bajando {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            z.write_bytes(r.read())
    if z.exists():
        with zipfile.ZipFile(z) as zf:
            name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
            return zf.read(name).decode("latin-1")
    return csv.read_text(encoding="latin-1")


def parse_french_monthly(text: str) -> pd.DataFrame:
    """Toma solo el bloque MENSUAL (filas AAAAMM); los archivos traen despues un bloque anual."""
    header, rows = None, []
    for line in io.StringIO(text):
        parts = [p.strip() for p in line.strip().split(",")]
        if not parts or parts == [""]:
            if rows:
                break
            continue
        if parts[0] == "" and len(parts) > 1 and header is None and not rows:
            header = parts[1:]
            continue
        if len(parts[0]) == 6 and parts[0].isdigit():
            rows.append(parts)
        elif rows:
            break
    if header is None or not rows:
        raise ValueError("No se encontro el bloque mensual en el archivo de French")
    df = pd.DataFrame([r[1:len(header) + 1] for r in rows], columns=header)
    df.index = pd.to_datetime([r[0] for r in rows], format="%Y%m") + pd.offsets.MonthEnd(0)
    df = df.apply(pd.to_numeric, errors="coerce") / 100.0
    df.columns = [c.strip() for c in df.columns]
    if "Mom" in df.columns:
        df = df.rename(columns={"Mom": "MOM"})
    return df


def load_french(ff_dir: Path) -> pd.DataFrame:
    ff_dir.mkdir(parents=True, exist_ok=True)
    ff3 = parse_french_monthly(_read_text(ff_dir, FILES["ff3"]))
    mom = parse_french_monthly(_read_text(ff_dir, FILES["mom"]))
    ff5 = parse_french_monthly(_read_text(ff_dir, FILES["ff5"]))
    out = ff3[["Mkt-RF", "SMB", "HML", "RF"]].join(mom[["MOM"]], how="inner")
    out = out.join(ff5[["RMW", "CMA"]], how="left")
    return out


# ---------------------------------------------------------------------------
# Regresion con Newey-West
# ---------------------------------------------------------------------------
def ols_nw(y: np.ndarray, X: np.ndarray, lags: int = NW_LAGS):
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        G = Xu[lag:].T @ Xu[:-lag]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    r2 = 1 - (u @ u) / (((y - y.mean()) ** 2).sum())
    return b, se, r2, n


def regress(excess: pd.Series, fac: pd.DataFrame, cols: list) -> dict:
    d = pd.concat([excess.rename("y"), fac[cols]], axis=1, sort=True).dropna()
    X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy() for c in cols])
    b, se, r2, n = ols_nw(d["y"].to_numpy(), X)
    res = {"Meses": n, "Desde": d.index.min().date(), "Hasta": d.index.max().date(),
           "Alfa_anual": b[0] * 12, "t_Alfa": b[0] / se[0], "R2": r2}
    for i, c in enumerate(cols, 1):
        res[f"b_{c}"] = b[i]
        res[f"t_{c}"] = b[i] / se[i]
    return res


# ---------------------------------------------------------------------------
# Graficos
# ---------------------------------------------------------------------------
def finish(fig, ax, path, title, subtitle=None):
    if not TESIS:
        ax.set_title(title, pad=26 if subtitle else 10, loc="left")
        if subtitle:
            ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=9.5, va="bottom")
        fig.text(0.01, 0.005, "Fuente: elaboracion propia con datos de LSEG y de la biblioteca de Kenneth French. "
                 "Regresiones mensuales, errores Newey-West (3 rezagos).", color=INK2, fontsize=7.5, ha="left",
                 va="bottom")
    fix_figure_text(fig)
    fig.tight_layout(rect=(0, 0.0 if TESIS else 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    if TESIS:   # PNG sin canal de transparencia: Overleaf compila mucho mas rapido
        from PIL import Image
        Image.open(path).convert("RGB").save(path, optimize=True)
    log(f"  {path.name}")


def chart_loadings(tab: pd.DataFrame, out: Path):
    cols = MODELS["Carhart"]
    keys = [m for m in MAIN if m[0] in set(tab["Clave"])]
    fig, ax = plt.subplots(figsize=_fs(11, 5.2))
    width = 0.8 / max(1, len(keys))
    x = np.arange(len(cols))
    for j, (k, lab, colr) in enumerate(keys):
        r = tab[(tab["Clave"] == k) & (tab["Modelo"] == "Carhart")].iloc[0]
        vals = np.array([r[f"b_{c}"] for c in cols])
        se = np.array([abs(r[f"b_{c}"] / r[f"t_{c}"]) if r[f"t_{c}"] else 0 for c in cols])
        xs = x - 0.4 + width * (j + 0.5)
        ax.bar(xs, vals, width * 0.92, color=colr, label=lab, zorder=3)
        ax.errorbar(xs, vals, yerr=1.96 * se, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5, zorder=4)
    ax.axhline(0, color=INK2, lw=1)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _num_es(v, 1)))
    ax.grid(False, axis="x")   # en barras, solo lineas horizontales de referencia
    ax.set_xticks(x, [FACTOR_NAMES[c] for c in cols])
    ax.legend(loc="upper right", ncol=2)
    finish(fig, ax, out, "Exposicion a los factores academicos (modelo de Carhart)",
           "Coeficiente de cada factor; barra negra = intervalo de confianza del 95%. Mercado = beta")


def chart_alpha(tab: pd.DataFrame, out: Path):
    keys = [m for m in MAIN if m[0] in set(tab["Clave"])]
    models = list(MODELS)
    fig, ax = plt.subplots(figsize=_fs(11, 5.2))
    width = 0.8 / max(1, len(keys))
    x = np.arange(len(models))
    for j, (k, lab, colr) in enumerate(keys):
        sub = tab[tab["Clave"] == k].set_index("Modelo").reindex(models)
        a = sub["Alfa_anual"].to_numpy()
        se = np.abs(a / sub["t_Alfa"].to_numpy())
        xs = x - 0.4 + width * (j + 0.5)
        ax.bar(xs, a, width * 0.92, color=colr, label=lab, zorder=3)
        ax.errorbar(xs, a, yerr=1.96 * se, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5, zorder=4)
    ax.axhline(0, color=INK2, lw=1)
    ax.yaxis.set_major_formatter(pct_fmt())
    ax.grid(False, axis="x")
    ax.set_xticks(x, ["CAPM", "Fama-French 3", "Carhart", "FF5 + momentum"])
    if TESIS:   # leyenda debajo, para no tapar los intervalos
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(keys), frameon=False)
    else:
        ax.legend(loc="upper right", ncol=2)
    finish(fig, ax, out, "Alfa anual segun el modelo de factores",
           "Si el intervalo (barra negra) cruza el 0%, el alfa no es estadisticamente distinto de cero")


def chart_premia(prem: pd.DataFrame, out: Path):
    cols = ["Mkt-RF", "SMB", "HML", "MOM", "RMW", "CMA"]
    colors = ["#940028", "#d13559", "#3a7cc0", "#a6a6a6", BENCH]
    periods = list(prem.index)
    fig, ax = plt.subplots(figsize=_fs(11, 5.2))
    width = 0.8 / len(periods)
    x = np.arange(len(cols))
    for j, p in enumerate(periods):
        ax.bar(x - 0.4 + width * (j + 0.5), prem.loc[p, cols].to_numpy(), width * 0.92,
               color=colors[j % len(colors)], label=p, zorder=3)
    ax.axhline(0, color=INK2, lw=1)
    ax.yaxis.set_major_formatter(pct_fmt())
    ax.set_xticks(x, [FACTOR_NAMES[c] for c in cols])
    ax.legend(loc="upper right", ncol=4)
    finish(fig, ax, out, "Retorno anual de los factores academicos (carteras long-short de French)",
           "Las primas de value y momentum no son constantes: el contexto de cada decada pesa")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--ff-dir", default=None, help="carpeta con los archivos de French (si no, Raw/FamaFrench)")
    ap.add_argument("--tesis", action="store_true", help="graficos sin titulo ni fuente (LaTeX), en Charts/tesis/")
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
    ff_dir = Path(args.ff_dir) if args.ff_dir else root / "Raw" / "FamaFrench"

    log("Cargando factores de Kenneth French...")
    fac = load_french(ff_dir)
    log(f"  factores mensuales {fac.index.min():%Y-%m} a {fac.index.max():%Y-%m}")

    nav = pd.read_csv(wf / "sensitivity_daily_nav.csv", index_col=0, parse_dates=True)
    grid_path = wf / "sensitivity_grid.csv"
    desc = dict(zip(*pd.read_csv(grid_path)[["Clave", "Descripcion"]].T.values)) if grid_path.exists() else {}
    desc["SP500TR"] = "S&P 500 TR"
    month_end = nav.resample("ME").last()
    ret = month_end.pct_change().iloc[1:]
    ret = ret[ret.index >= pd.Timestamp("1995-06-30")]
    last_ff = fac.index.max()
    if ret.index.max() > last_ff:
        log(f"  AVISO: los factores de French llegan hasta {last_ff:%Y-%m}; los meses posteriores quedan afuera")

    rows = []
    for k in ret.columns:
        ex = ret[k] - fac["RF"].reindex(ret.index)
        for m, cols in MODELS.items():
            if any(c not in fac.columns or fac[c].dropna().empty for c in cols):
                continue
            rows.append({"Clave": k, "Descripcion": desc.get(k, k), "Modelo": m, **regress(ex, fac, cols)})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "tabla_regresiones_factoriales.csv", index=False)

    sub_rows = []
    for k in [m[0] for m in MAIN] + ["SP500TR"]:
        if k not in ret.columns:
            continue
        ex = ret[k] - fac["RF"].reindex(ret.index)
        for name, a, b in SUBPERIODS:
            e = ex.loc[a:b]
            if e.dropna().shape[0] < 24:
                continue
            sub_rows.append({"Clave": k, "Descripcion": desc.get(k, k), "Subperiodo": name,
                             **regress(e, fac, MODELS["Carhart"])})
    sub = pd.DataFrame(sub_rows)
    sub.to_csv(out / "tabla_regresiones_subperiodos.csv", index=False)

    prem = {}
    f = fac.loc[ret.index.min():ret.index.max()]
    for name, a, b in [("1995-2025", "1995-06-01", "2025-12-31")] + SUBPERIODS:
        x = f.loc[a:b]
        prem[name] = {c: (1 + x[c]).prod() ** (12 / len(x)) - 1 for c in ["Mkt-RF", "SMB", "HML", "MOM", "RMW", "CMA"]
                      if c in x.columns and len(x)}
    prem = pd.DataFrame(prem).T
    prem.to_csv(out / "tabla_premios_french.csv")

    log("\nGraficos y tablas en " + str(out) + ":")
    chart_loadings(tab, out / "16_cargas_factoriales.png")
    chart_alpha(tab, out / "17_alfa_por_modelo.png")
    chart_premia(prem.loc[[s[0] for s in SUBPERIODS]], out / "18_premios_french.png")

    # ---------------------------------------------------------------- impresion
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    keys = [m[0] for m in MAIN] + ["SP500TR"]
    show = tab[tab["Clave"].isin(keys)].copy()
    show["Cartera"] = show["Descripcion"]
    for c in ["Alfa_anual"]:
        show[c] = show[c].map(lambda v: f"{v:.2%}")
    num = [c for c in show.columns if c.startswith(("b_", "t_")) or c in ("R2",)]
    show[num] = show[num].round(2)
    log("\n=== REGRESIONES FACTORIALES (mensual, Newey-West) ===")
    for m in MODELS:
        s = show[show["Modelo"] == m]
        if not len(s):
            continue
        cols = ["Cartera", "Alfa_anual", "t_Alfa"] + [x for c in MODELS[m] for x in (f"b_{c}", f"t_{c}")] + ["R2"]
        log(f"\n-- {m} --")
        log(s[cols].to_string(index=False))
    log("\n=== CARHART POR SUBPERIODO ===")
    s2 = sub.copy()
    s2["Alfa_anual"] = s2["Alfa_anual"].map(lambda v: f"{v:.2%}")
    log(s2[["Descripcion", "Subperiodo", "Alfa_anual", "t_Alfa", "b_Mkt-RF", "b_SMB", "b_HML", "b_MOM", "R2"]]
        .round(2).to_string(index=False))
    log("\n=== PRIMAS DE LOS FACTORES DE FRENCH (retorno anual compuesto) ===")
    log((prem * 100).round(1).to_string())
    log("\nTodas las configuraciones (Carhart): alfa y t")
    allc = tab[tab["Modelo"] == "Carhart"][["Descripcion", "Alfa_anual", "t_Alfa", "b_HML", "b_MOM", "R2"]].copy()
    allc["Alfa_anual"] = allc["Alfa_anual"].map(lambda v: f"{v:.2%}")
    log(allc.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
