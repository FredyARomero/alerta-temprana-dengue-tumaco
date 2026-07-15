"""
============================================================================
TFM - Dengue Tumaco | FASE 2 CRISP-DM - Ingesta y preparacion de datos (ETL)
----------------------------------------------------------------------------
Construye la serie semanal continua que sirve de base al analisis:
  (1) Descarga las variables climaticas reales desde NASA POWER.
  (2) Carga la incidencia semanal de dengue de OpenDengue (SIVIGILA).
  (3) Reconstruye el calendario semanal completo. Las semanas ausentes en
      la fuente se corresponden con semanas sin casos notificados y se
      registran como cero, supuesto documentado y habitual en vigilancia.
  (4) Agrega el clima diario a cada semana epidemiologica.

Genera un unico dataset semanal, continuo, limpio y auditable.
Autor: Fredy Armando Romero Rodriguez
============================================================================
REQUISITOS:  pip install requests pandas numpy
PREVIO:      opendengue_spatial.csv en esta carpeta
EJECUCION:   python 01_etl_tumaco.py
============================================================================
"""
import os, sys, datetime as dt
import requests, numpy as np, pandas as pd

# ---------------------------------------------------------------- parametros
LAT, LON = 1.7986, -78.8156          # San Andres de Tumaco
FECHA_INI, FECHA_FIN = "2007-01-01", "2024-12-31"
ARCH_OD   = "opendengue_spatial.csv"
CACHE_NASA = "nasa_power_diario_tumaco.csv"
SALIDA = "datos_procesados"; os.makedirs(SALIDA, exist_ok=True)

LOG = []
def log(m): print(m); LOG.append(str(m))
log("="*76); log("ETL Tumaco | " + dt.datetime.now().isoformat(timespec="seconds")); log("="*76)

# ---------------------------------------------- 1. CLIMA (NASA POWER) + cache
if os.path.exists(CACHE_NASA):
    log("\n[1] Clima: usando cache local " + CACHE_NASA)
    clima = pd.read_csv(CACHE_NASA, parse_dates=["fecha"])
else:
    log("\n[1] Descargando clima real de NASA POWER...")
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {"parameters": "T2M,PRECTOTCORR,RH2M", "community": "AG",
              "longitude": LON, "latitude": LAT,
              "start": FECHA_INI.replace("-", ""), "end": FECHA_FIN.replace("-", ""),
              "format": "JSON"}
    try:
        data = requests.get(url, params=params, timeout=120).json()["properties"]["parameter"]
    except Exception as e:
        log("ERROR NASA POWER: " + str(e)); sys.exit(1)
    clima = pd.DataFrame(data)
    clima.index = pd.to_datetime(clima.index, format="%Y%m%d")
    clima = clima.rename_axis("fecha").reset_index().replace(-999.0, np.nan)
    clima.to_csv(CACHE_NASA, index=False)
    log("    Guardado cache: " + CACHE_NASA)
log(f"    Dias de clima: {len(clima)} ({clima['fecha'].min().date()} a {clima['fecha'].max().date()})")

# ------------------------------------------------- 2. CASOS (OpenDengue crudo)
log("\n[2] Cargando casos reales de OpenDengue (Colombia -> Tumaco)...")
od = pd.read_csv(ARCH_OD, low_memory=False)
m = (od["adm_0_name"].astype(str).str.contains("Colombia", case=False, na=False) &
     od["adm_2_name"].astype(str).str.contains("Tumaco",  case=False, na=False))
casos = od.loc[m, ["calendar_start_date", "dengue_total"]].copy()
casos["week_start"] = pd.to_datetime(casos["calendar_start_date"], errors="coerce")
casos = (casos.dropna(subset=["week_start"])
              .groupby("week_start", as_index=False)["dengue_total"].sum()
              .rename(columns={"dengue_total": "Casos_Reales"})
              .sort_values("week_start"))
log(f"    Semanas con reporte (>=1 caso): {len(casos)}  | total casos: {int(casos['Casos_Reales'].sum())}")

# --------------------- 3. CALENDARIO SEMANAL COMPLETO + relleno de ceros (0)
log("\n[3] Reconstruyendo calendario semanal completo y rellenando ceros...")
wd = int(casos["week_start"].dt.weekday.mode()[0])
dias = {0:"lunes",1:"martes",2:"miercoles",3:"jueves",4:"viernes",5:"sabado",6:"domingo"}
log(f"    Las semanas de OpenDengue inician en: {dias[wd]} (convencion epidemiologica)")
semanas_full = pd.date_range(casos["week_start"].min(), casos["week_start"].max(), freq="7D")
serie = (casos.set_index("week_start").reindex(semanas_full)
              .rename_axis("week_start").reset_index())
n_faltantes = serie["Casos_Reales"].isna().sum()
serie["Casos_Reales"] = serie["Casos_Reales"].fillna(0).astype(int)
log(f"    Semanas totales del calendario: {len(serie)}")
log(f"    Semanas ausentes rellenadas con 0 casos: {n_faltantes} "
    f"({100*n_faltantes/len(serie):.1f}% del periodo)  [SUPUESTO DOCUMENTADO]")

# ----------------- 4. AGREGACION CLIMATICA sobre las MISMAS semanas completas
log("\n[4] Agregando clima diario a cada semana (sin inflar la lluvia)...")
sem_df = pd.DataFrame({"week_start": semanas_full})
lim_inf, lim_sup = semanas_full.min(), semanas_full.max() + pd.Timedelta(days=6)
cl = clima[(clima["fecha"] >= lim_inf) & (clima["fecha"] <= lim_sup)].sort_values("fecha")
cl = pd.merge_asof(cl, sem_df.sort_values("week_start"),
                   left_on="fecha", right_on="week_start", direction="backward")
clima_sem = (cl.dropna(subset=["week_start"]).groupby("week_start")
               .agg(Temperatura_Promedio=("T2M", "mean"),
                    Precipitacion_Total=("PRECTOTCORR", "sum"),
                    Humedad_Relativa=("RH2M", "mean"),
                    dias_en_semana=("fecha", "count")).reset_index())

# ----------------------------------------------- 5. UNION + control de calidad
log("\n[5] Unificando y controlando calidad...")
df = pd.merge(serie, clima_sem, on="week_start", how="left").sort_values("week_start")
# imputacion corta de posibles huecos de clima
for c in ["Temperatura_Promedio", "Precipitacion_Total", "Humedad_Relativa"]:
    f = df[c].isna().sum()
    if f:
        df[c] = df[c].interpolate(limit=3).ffill().bfill()
        log(f"    Imputados {f} valores climaticos en '{c}'.")
iso = df["week_start"].dt.isocalendar()
df["Semana_Epi"] = iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)
df = df.rename(columns={"week_start": "fecha"})[
     ["Semana_Epi", "fecha", "Casos_Reales",
      "Temperatura_Promedio", "Precipitacion_Total", "Humedad_Relativa"]]

# semanas incompletas de clima (menos de 7 dias) - aviso
inc = (clima_sem["dias_en_semana"] < 7).sum()
log(f"    Semanas con clima < 7 dias (bordes del periodo): {inc}")

log("\n--- Verificacion de rangos tras la correccion ---")
log(f"    Temperatura: {df['Temperatura_Promedio'].min():.1f} a {df['Temperatura_Promedio'].max():.1f} C")
log(f"    Humedad:     {df['Humedad_Relativa'].min():.1f} a {df['Humedad_Relativa'].max():.1f} %")
log(f"    Precip sem.: min {df['Precipitacion_Total'].min():.1f} / mediana {df['Precipitacion_Total'].median():.1f} / max {df['Precipitacion_Total'].max():.1f} mm")
log(f"    Casos:       0 en {int((df['Casos_Reales']==0).sum())} semanas | max {int(df['Casos_Reales'].max())} | media {df['Casos_Reales'].mean():.2f}")
log(f"    Filas finales (serie continua): {len(df)}")

ruta = os.path.join(SALIDA, "dataset_tumaco_semanal.csv")
df.to_csv(ruta, index=False, encoding="utf-8")
with open(os.path.join(SALIDA, "log_calidad_etl.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG))
log("\nOK -> dataset continuo guardado en: " + ruta)
print("Fase 2 completada.")
