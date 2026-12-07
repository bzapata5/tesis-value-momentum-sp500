"""
01b_build_membership_events.py
==============================
Arma membership_events.csv, la lista de altas y bajas del S&P 500 que usa
el motor 41 para saber que empresas integraban el indice en cada fecha.

El archivo junta dos salidas del script 01:
  - baseline_constituents_1994_12_31.csv: las empresas que ya integraban el
    indice al 31/12/1994 (se registran como un alta en esa fecha);
  - membership_events_all_to_anchor.csv: todas las altas y bajas posteriores.
Cuando una empresa tiene un alta y una baja el MISMO dia (cambios de nombre o
de codigo), se compensan: la empresa sigue en el estado en que estaba.

NOTA: el backtest de la tesis uso un membership_events.csv generado por una
version anterior del script 01 que ya no existe (se incluye tal cual en
datos/membership_events_tesis.csv). Ese archivo difiere de este en la
composicion inicial de 18 empresas y en el tratamiento de las altas y bajas
del mismo dia. El script 57 mide el efecto sobre el caso base: 11,25 % anual
con este archivo frente a 11,26 % con el de la tesis.

Requiere haber corrido antes:
    python pipeline\\01_build_sp500_membership_history.py

Salida (carpeta Processed/Membership/)
    membership_events.csv   RIC, Name, EventDate, EventType (JOIN/LEAVE), Source

Si membership_events.csv ya existe, NO lo reemplaza: escribe
membership_events_reconstruido.csv y compara los dos (altas y bajas por
empresa y fecha). Para reemplazarlo, usar --sobrescribir.

Uso (desde la carpeta del repo, con el entorno activado):
  python pipeline\\01b_build_membership_events.py
  python pipeline\\01b_build_membership_events.py --sobrescribir
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

RESEARCH_END = pd.Timestamp("2025-12-31")


def log(m):
    print(m, flush=True)


def build(mem_dir: Path) -> pd.DataFrame:
    base = pd.read_csv(mem_dir / "baseline_constituents_1994_12_31.csv")
    ev = pd.read_csv(mem_dir / "membership_events_all_to_anchor.csv")

    ini = pd.DataFrame({
        "RIC": base["RIC"],
        "Name": base.get("Name"),
        "EventDate": pd.to_datetime(base["BaselineDate"]),
        "EventType": "JOIN",
        "Source": "initial_snapshot_rollback",
    })
    rest = pd.DataFrame({
        "RIC": ev["RIC"],
        "Name": ev.get("Name"),
        "EventDate": pd.to_datetime(ev["EventDate"]),
        "EventType": ev["EventType"].astype(str).str.upper(),
        "Source": "leavers_joiners",
    })
    out = pd.concat([ini, rest], ignore_index=True)
    return out.sort_values(["EventDate", "RIC", "EventType"], kind="stable").reset_index(drop=True)


def neutralize_same_day(ev: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Alta y baja de la misma empresa el mismo dia: se compensan (queda la diferencia neta)."""
    ev = ev.copy()
    ev["EventDate"] = pd.to_datetime(ev["EventDate"])
    ev["EventType"] = ev["EventType"].astype(str).str.upper()
    keep, afectadas = [], []
    for (ric, d), g in ev.groupby(["RIC", "EventDate"], sort=False):
        nj = int(g["EventType"].str.startswith("J").sum())
        nl = len(g) - nj
        if nj and nl:
            afectadas.append(f"{ric} {d:%Y-%m-%d}")
            net = nj - nl
            if net > 0:
                keep.append(g[g["EventType"].str.startswith("J")].head(net))
            elif net < 0:
                keep.append(g[~g["EventType"].str.startswith("J")].head(-net))
        else:
            keep.append(g)
    out = pd.concat(keep, ignore_index=True) if keep else ev.iloc[0:0]
    return out.sort_values(["EventDate", "RIC", "EventType"], kind="stable").reset_index(drop=True), afectadas


def keys(df: pd.DataFrame, hasta=None) -> pd.Series:
    d = pd.to_datetime(df["EventDate"], errors="coerce")
    k = df.assign(_d=d)
    if hasta is not None:
        k = k[k["_d"] <= hasta]
    return (k["RIC"].astype(str) + " | " + k["_d"].dt.strftime("%Y-%m-%d") + " | "
            + k["EventType"].astype(str).str.upper()).value_counts()


def compare(old: pd.DataFrame, new: pd.DataFrame, out_dir: Path) -> bool:
    ok = True
    for nombre, hasta in (("hasta el 31/12/2025 (lo que usa el backtest)", RESEARCH_END), ("completo", None)):
        a, b = keys(old, hasta), keys(new, hasta)
        dif = a.sub(b, fill_value=0)
        solo_viejo = dif[dif > 0]
        solo_nuevo = -dif[dif < 0]
        iguales = solo_viejo.empty and solo_nuevo.empty
        log(f"  {nombre}: archivo actual {int(a.sum())} eventos, reconstruido {int(b.sum())} eventos -> "
            + ("IDENTICOS" if iguales else f"DIFIEREN ({int(solo_viejo.sum())} solo en el actual, "
                                           f"{int(solo_nuevo.sum())} solo en el reconstruido)"))
        if not iguales:
            pd.concat([solo_viejo.rename("solo_en_actual"), solo_nuevo.rename("solo_en_reconstruido")],
                      axis=1).fillna(0).astype(int).to_csv(
                out_dir / f"membership_events_diferencias_{'2025' if hasta is not None else 'completo'}.csv")
            log("    primeras diferencias:")
            for k_, v in list(solo_viejo.items())[:5]:
                log(f"      solo en el actual:       {k_} (x{v:g})")
            for k_, v in list(solo_nuevo.items())[:5]:
                log(f"      solo en el reconstruido: {k_} (x{v:g})")
            if hasta is not None:
                ok = False
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--sobrescribir", action="store_true", help="reemplaza membership_events.csv si ya existe")
    args = ap.parse_args()
    if args.data_root:
        root = Path(args.data_root)
    else:
        from config import DATA_ROOT
        root = Path(DATA_ROOT)
    mem_dir = root / "Processed" / "Membership"
    target = mem_dir / "membership_events.csv"

    new, pares = neutralize_same_day(build(mem_dir))
    log(f"Eventos reconstruidos: {len(new)} ({(new['Source'] == 'initial_snapshot_rollback').sum()} miembros "
        f"al 31/12/1994 y {(new['Source'] == 'leavers_joiners').sum()} altas y bajas)")
    log(f"Altas y bajas del mismo dia compensadas: {len(pares)}" + (f" ({', '.join(pares)})" if pares else ""))

    if target.exists() and not args.sobrescribir:
        rec = mem_dir / "membership_events_reconstruido.csv"
        new.to_csv(rec, index=False, date_format="%Y-%m-%d")
        log(f"Ya existe {target.name}: lo dejo como esta y guardo {rec.name} para comparar.")
        old = pd.read_csv(target)
        ok = compare(old, new, mem_dir)
        log("RESULTADO: " + ("el archivo reconstruido coincide con el existente."
                             if ok else "hay diferencias en el periodo del backtest (ver los CSV de diferencias). "
                                        "Si el existente es el de la tesis, son las esperadas (ver la NOTA al "
                                        "comienzo de este script); el script 57 mide su efecto."))
    else:
        new.to_csv(target, index=False, date_format="%Y-%m-%d")
        log(f"Guardado {target}")


if __name__ == "__main__":
    main()
