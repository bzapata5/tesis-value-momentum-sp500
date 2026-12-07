"""
56_exportar_anexo.py
====================
Exporta las series mensuales de las carteras para el anexo digital de la
tesis (pedido del tutor: "adjunta el codigo y las series mensuales de las
carteras"). No recalcula nada: lee lo que ya guardo la grilla del script 46.

Requiere haber corrido antes:
    python pipeline\\46_sensitivity_grid.py

Entradas
    Processed/WalkForward/sensitivity_daily_nav.csv   valor diario de cada configuracion y del S&P 500 TR
    Processed/WalkForward/sensitivity_grid.csv        nombre de cada configuracion (Clave -> Descripcion)
    Processed/RiskFree/tbill_3m_daily.csv             tasa del Tesoro a 3 meses

Salidas (carpeta Processed/WalkForward/AnexoDigital/)
    valores_mensuales.csv        valor de cada cartera al cierre de cada mes (base 100 = 31/5/1995)
    rendimientos_mensuales.csv   rendimiento mensual de cada cartera y la tasa libre de riesgo de cada
                                 mes (en decimales: 0,0123 = 1,23 %)
    diccionario.csv              que es cada columna
    LEEME.txt                    descripcion breve de los archivos

La serie del S&P 500 Total Return no se exporta: proviene de LSEG y su licencia no
permite redistribuirla (el indice .SPXTR se obtiene de LSEG o de S&P Dow Jones Indices).

Los rendimientos mensuales son los mismos que usan las regresiones (script 55) y el ratio de
Sharpe (script 48): valor al cierre del mes dividido por el del cierre del mes anterior, menos uno.
La tasa libre de riesgo del mes se calcula igual que en el script 48: la tasa anual vigente al
cierre del mes anterior, proporcional a los dias del mes.

Uso (desde la carpeta del repo, con el entorno activado):
  python pipeline\\56_exportar_anexo.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

PRINCIPALES = ["base", "wv100", "wv0", "universe_ew"]   # combinada, solo value, solo momentum, control
NOMBRES = {"base": "Combinada (caso base)", "wv100": "Solo value", "wv0": "Solo momentum",
           "universe_ew": "Cartera de control (pesos iguales)", "SP500TR": "S&P 500 Total Return"}


def log(m):
    print(m, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    if args.data_root:
        root = Path(args.data_root)
    else:
        from config import DATA_ROOT
        root = Path(DATA_ROOT)
    wf = root / "Processed" / "WalkForward"
    out = wf / "AnexoDigital"
    out.mkdir(parents=True, exist_ok=True)

    nav = pd.read_csv(wf / "sensitivity_daily_nav.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    nav = nav.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    grid = pd.read_csv(wf / "sensitivity_grid.csv")
    desc = dict(zip(grid["Clave"], grid["Descripcion"]))

    # orden: las cuatro carteras principales, el resto de las configuraciones (orden de la grilla) y el S&P
    otras = [k for k in grid["Clave"] if k in nav.columns and k not in PRINCIPALES]
    cols = [k for k in PRINCIPALES if k in nav.columns] + otras + (["SP500TR"] if "SP500TR" in nav.columns else [])
    nav = nav[cols]

    # valor al cierre de cada mes (cada serie con sus propias fechas)
    valores = nav.resample("ME").last()
    rend = valores.pct_change()
    rend = rend[rend.index >= pd.Timestamp("1995-06-30")]   # primer mes completo, como en el script 55

    # tasa libre de riesgo mensual, igual que en el script 48
    tb = pd.read_csv(root / "Processed" / "RiskFree" / "tbill_3m_daily.csv")
    tb["Date"] = pd.to_datetime(tb["Date"], errors="coerce")
    rate = tb.dropna().set_index("Date")["TBill3M_AnnualPct"].sort_index() / 100.0
    rate_m = rate.reindex(valores.index, method="ffill")
    days = pd.Series(valores.index, index=valores.index).diff().dt.days
    rf = (rate_m.shift(1) * days / 365.0).reindex(rend.index)
    rend["TasaLibreRiesgo"] = rf

    valores.index.name = rend.index.name = "Fecha"
    # el S&P 500 TR se usa solo para el control de abajo: no se publica (licencia de LSEG)
    publicar = [c for c in cols if c != "SP500TR"]
    valores_pub = valores[publicar]
    rend_pub = rend[publicar + ["TasaLibreRiesgo"]]
    valores_pub.to_csv(out / "valores_mensuales.csv", float_format="%.4f", date_format="%Y-%m-%d")
    rend_pub.to_csv(out / "rendimientos_mensuales.csv", float_format="%.8f", date_format="%Y-%m-%d")

    filas = [{"Columna": k, "Descripcion": NOMBRES.get(k, desc.get(k, k))} for k in publicar]
    filas.append({"Columna": "TasaLibreRiesgo",
                  "Descripcion": "Tasa del Tesoro de EE.UU. a 3 meses del cierre del mes anterior, "
                                 "proporcional a los dias del mes (FRED, DGS3MO)"})
    pd.DataFrame(filas).to_csv(out / "diccionario.csv", index=False, encoding="utf-8-sig")

    (out / "LEEME.txt").write_text(
        "Series mensuales de las carteras de la tesis\n"
        "Benjamin Zapata, Universidad del CEMA, 2026\n\n"
        "valores_mensuales.csv: valor de cada cartera al cierre de cada mes, desde mayo de 1995\n"
        "  (base 100 = 31 de mayo de 1995; la cartera combinada termina en 2615,80, es decir,\n"
        "  USD 26,16 por cada dolar invertido, como en el Cuadro 4).\n"
        "rendimientos_mensuales.csv: rendimiento de cada mes, en decimales, de junio de 1995 a\n"
        "  diciembre de 2025, y la tasa libre de riesgo del mes.\n"
        "diccionario.csv: descripcion de cada columna.\n\n"
        "No se incluye el S&P 500 Total Return porque proviene de LSEG y su licencia no permite\n"
        "redistribuirlo. El indice (.SPXTR en LSEG) se obtiene de LSEG o de S&P Dow Jones Indices.\n\n"
        "Todas las carteras pagan 10 puntos basicos por monto operado (salvo las variantes de costos)\n"
        "y operan al cierre del dia habil siguiente a cada decision (salvo la variante del mismo dia).\n",
        encoding="utf-8")

    # control: rendimiento anual compuesto de las carteras principales (comparar con el Cuadro 4)
    log(f"Series en {out}")
    log(f"  {len(cols)} columnas de carteras, {len(rend)} meses ({rend.index[0]:%Y-%m} a {rend.index[-1]:%Y-%m})")
    log("  Control contra el Cuadro 4 (rendimiento anual compuesto desde el inicio comun):")
    principales = [c for c in PRINCIPALES + ["SP500TR"] if c in cols]
    inicio = max(nav[c].dropna().index[0] for c in principales)   # 31/5/1995, como en el Cuadro 4
    for k in principales:
        s = nav[k].dropna()
        s = s[s.index >= inicio]
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1
        log(f"    {NOMBRES[k]:36s} {cagr * 100:6.2f} %")


if __name__ == "__main__":
    main()
