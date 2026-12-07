# ¿Es posible ganarle sostenidamente al mercado? Value y momentum frente al S&P 500, 1995-2025

Código y resultados del trabajo final de la Licenciatura en Finanzas de la Universidad del CEMA.

- **Autor:** Benjamín Zapata
- **Tutor:** Dr. Néstor Bruno
- **Fecha:** diciembre de 2026

El trabajo simula una estrategia que cada trimestre selecciona las acciones del S&P 500 con mejor puntaje combinado de *value* (BE/ME y EBITDA/EV) y *momentum* (12-1), las compra en partes iguales y en acciones enteras, paga costos de transacción y solo usa la información disponible en cada fecha.

## Contenido

```
pipeline/     scripts en Python, con su numeración original (ver el orden de ejecución)
resultados/   series mensuales de las carteras (anexo digital de la tesis)
datos/        lista de altas y bajas del S&P 500 usada en la tesis (ver la nota más abajo)
config.py     ruta de la carpeta de datos
```

## Datos

- **LSEG (London Stock Exchange Group):** composición histórica del S&P 500, precios y volúmenes diarios, estados contables con su fecha de publicación, dividendos, splits y otros eventos corporativos, valor de mercado, sector y el índice S&P 500 Total Return. **No se incluyen**, porque la licencia de LSEG no permite redistribuirlos. Para descargarlos hace falta acceso a LSEG Workspace y la librería `lseg-data` configurada con credenciales propias.
- **FRED:** tasa de los títulos del Tesoro de Estados Unidos a tres meses (serie DGS3MO), pública. La descarga el script 11.
- **Kenneth R. French Data Library:** factores de Fama, French y Carhart, públicos. Los descarga el script 55. French actualiza sus series periódicamente; la tesis usó la versión consultada en noviembre de 2026.

Las series de `resultados/` son resultados propios y no incluyen la serie del S&P 500 TR, que proviene de LSEG.

## Requisitos y configuración

1. Python 3.13 y las librerías de `requirements.txt`:
   ```
   pip install -r requirements.txt
   ```
2. Ruta de la carpeta de datos. Por defecto es `data/SP500` dentro del repositorio. Para usar otra, crear un archivo `.env.local` en la carpeta del repositorio con la línea:
   ```
   FACTOR_PLATFORM_DATA_ROOT=C:\ruta\a\los\datos\SP500
   ```
   `python config.py` muestra la ruta que se está usando.
3. Todos los scripts se corren desde la carpeta del repositorio, por ejemplo `python pipeline\48_thesis_charts.py`.

## Orden de ejecución

**1. Construcción de la base de datos** (requiere LSEG, salvo el 11)

| Paso | Script | Qué hace |
|---|---|---|
| 1 | `01_build_sp500_membership_history.py` | Historial de altas y bajas del índice y universo de empresas 1995-2025 |
| 2 | `01b_build_membership_events.py` | Lista de altas y bajas que usa el motor (ver la nota) |
| 3 | `02_build_security_master.py` | Identificadores de cada empresa |
| 4 | `03_download_daily_market_data.py` | Precios y volúmenes diarios |
| 5 | `03b_build_market_data_processed.py` | Depuración de los precios |
| 6 | `44_extend_prices_1994.py` | Precios de 1993-1994, para medir momentum y liquidez desde la primera decisión |
| 7 | `04_download_corporate_actions.py` | Dividendos, splits y otros eventos corporativos |
| 8 | `47_download_dividend_pay_dates.py` | Fechas de pago de los dividendos |
| 9 | `06_download_value_fundamentals.py` | Estados contables trimestrales con su fecha de publicación |
| 10 | `06f_audit_fundamental_temporal_exceptions.py` | Días entre el cierre del trimestre y la publicación (Cuadro 2) |
| 11 | `06h_build_rebalance_fundamental_availability.py` | Fechas de rebalanceo (60 días después del cierre) y balances disponibles en cada una |
| 12 | `06k_build_final_point_in_time_availability.py` | Disponibilidad final de los balances en cada fecha |
| 13 | `07_build_fundamental_ratios.py` | BE/ME y EBITDA/EV en cada fecha de rebalanceo |
| 14 | `51_download_market_cap.py` | Valor de mercado mensual de LSEG, para controlar el de los ratios |
| 15 | `52_download_sectors.py` | Sector de cada empresa |
| 16 | `54_download_distribution_checks.py` | Rendimiento total, para detectar spin-offs no registrados |
| 17 | `11_download_risk_free_rate.py` | Tasa libre de riesgo (FRED) |
| 18 | `13_download_benchmark_total_return.py` | S&P 500 Total Return |

**2. Simulación y resultados**

| Paso | Script | Qué hace |
|---|---|---|
| 19 | `46_sensitivity_grid.py` | Corre el motor walk-forward (`41_walk_forward_engine.py`, con `price_basis.py` y `45_daily_nav_analysis.py`) para las 23 configuraciones |
| 20 | `48_thesis_charts.py --tesis` | Cuadros 4 a 7 y B1, Gráficos 1 a 4 |
| 21 | `55_factor_regressions.py --tesis` | Cuadros 8 a 10, Gráficos 5 y 6 |
| 22 | `56_exportar_anexo.py` | Series mensuales de `resultados/` |

La prueba de *look-ahead* de la Sección IV.F se corre con:
```
python pipeline\41_walk_forward_engine.py --lookahead-test --cutoff 2010-01-01
```

## Correspondencia con la tesis

| Tesis | Script | Archivo |
|---|---|---|
| Cuadro 2 | 06f | `06f_lag_buckets.csv` |
| Cuadro 4 | 48 | `tabla_metricas.csv` |
| Cuadro 5 | 48 | `tabla_subperiodos.csv` |
| Cuadro 6 | 46 y 48 | `sensitivity_crises.csv` |
| Cuadro 7 y Cuadro B1 | 48 | `tabla_sensibilidad_completa.csv` |
| Cuadros 8 y 9 | 55 | `tabla_regresiones_factoriales.csv` |
| Cuadro 10 | 55 | `tabla_regresiones_subperiodos.csv` y `tabla_premios_french.csv` |
| Gráficos 1 a 4 | 48 | `01_acumulado_log.png`, `02b_relativo_al_sp.png`, `05_diferencia_anual.png`, `10_correlacion_movil_VM.png` |
| Gráficos 5 y 6 | 55 | `16_cargas_factoriales.png`, `17_alfa_por_modelo.png` |

Los cuadros 1 y 3 no surgen de un script: el primero resume los supuestos del caso base y el segundo es un ejemplo con empresas hipotéticas.

## Nota sobre la lista de altas y bajas del índice

El backtest de la tesis usó un archivo `membership_events.csv` generado por una versión anterior del script 01 que ya no existe. Ese archivo se incluye tal cual en `datos/membership_events_tesis.csv`. Para reproducir exactamente los resultados de la tesis, copiarlo como `data/SP500/Processed/Membership/membership_events.csv` después de correr el script 01; en ese caso, el 01b no lo reemplaza.

El script 01b reconstruye el archivo a partir de las salidas del 01 actual, y difiere del de la tesis en dos aspectos:

- **Composición al 31/12/1994.** El archivo de la tesis incluye 11 empresas que entraron al índice en 2026 (sin efecto en el backtest, porque no tienen precios en la base) y omite 7 que sí lo integraban: Conagra, Campbell, PSEG, Rockwell Automation, Harrah's, Fort James y Morton International.
- **Altas y bajas de una misma empresa el mismo día** (cambios de nombre o de código). El archivo de la tesis las trata como una alta seguida de una baja, y el 01b las compensa, de modo que la empresa sigue en el estado en que estaba.

El script `57_prueba_membership.py` mide el efecto sobre el caso base sin modificar ningún resultado de la tesis:

| Lista de altas y bajas | Rendimiento anual | Alpha anual frente al S&P 500 (t) |
|---|---|---|
| Archivo de la tesis | 11,26 % | 1,40 % (0,83) |
| Reconstruida por el 01b | 11,25 % | 1,41 % (0,83) |

## Series de `resultados/`

- `valores_mensuales.csv`: valor de cada cartera al cierre de cada mes, con base 100 el 31 de mayo de 1995.
- `rendimientos_mensuales.csv`: rendimiento de cada mes, en decimales, de junio de 1995 a diciembre de 2025, y la tasa libre de riesgo de cada mes.
- `diccionario.csv`: qué es cada columna (las 23 configuraciones del análisis de sensibilidad; `base` es la cartera combinada y `universe_ew` la cartera de control).

Los rendimientos mensuales son los que usan las regresiones de la Sección VI y el ratio de Sharpe del Cuadro 4.
