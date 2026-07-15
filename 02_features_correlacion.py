"""
============================================================================
TFM - Dengue Tumaco | FASE 3 CRISP-DM: Ingenieria de caracteristicas
----------------------------------------------------------------------------
1) Cuantifica el DESFASE (lag) entre el clima y los casos mediante la funcion
   de correlacion cruzada (CCF). Esto justifica biologicamente los predictores.
2) Construye la matriz analitica de modelado con: rezagos climaticos optimos,
   rezagos autorregresivos de casos y terminos estacionales.
Todo con los datos REALES de la Fase 2.
Autor: Fredy Armando Romero Rodriguez
============================================================================
REQUISITOS:  pip install pandas numpy matplotlib
EJECUCION:   python 02_features_correlacion.py
============================================================================
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SALIDA = "datos_procesados"
df = (pd.read_csv(os.path.join(SALIDA, "dataset_tumaco_semanal.csv"), parse_dates=["fecha"])
        .sort_values("fecha").reset_index(drop=True))

CLIMA = ["Temperatura_Promedio", "Precipitacion_Total", "Humedad_Relativa"]
MAXLAG = 16   # semanas hacia atras a explorar (~4 meses)

# Se usa log(1+casos) para estabilizar la varianza de una serie de conteo
y = np.log1p(df["Casos_Reales"])

# ---------------------------------------------------------------------------
# 1. FUNCION DE CORRELACION CRUZADA:  corr( clima[t-k] , log_casos[t] )
# ---------------------------------------------------------------------------
print("="*68)
print("FASE 3 | Correlacion cruzada clima -> dengue (lags 0 a", MAXLAG, "semanas)")
print("="*68)
filas = []
for v in CLIMA:
    for k in range(0, MAXLAG + 1):
        filas.append({"variable": v, "lag_semanas": k,
                      "correlacion": round(df[v].shift(k).corr(y), 4)})
ccf = pd.DataFrame(filas)
ccf.to_csv(os.path.join(SALIDA, "correlacion_cruzada.csv"), index=False)

# lag optimo por variable (mayor correlacion en valor absoluto)
best = {}
print("\nLag optimo por variable (donde el clima explica mejor los casos):")
for v in CLIMA:
    sub = ccf[ccf["variable"] == v]
    idx = sub["correlacion"].abs().idxmax()
    lag_opt = int(sub.loc[idx, "lag_semanas"])
    corr_opt = float(sub.loc[idx, "correlacion"])
    best[v] = lag_opt
    print(f"   {v:<24} -> lag {lag_opt:>2} semanas  (r = {corr_opt:+.3f})")

# figura CCF (evidencia para la memoria)
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, v in zip(axes, CLIMA):
    sub = ccf[ccf["variable"] == v]
    ax.bar(sub["lag_semanas"], sub["correlacion"], color="#2c7fb8")
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(best[v], color="#d95f02", ls="--", lw=1.2, label=f"lag optimo = {best[v]}")
    ax.set_title(v, fontsize=10); ax.set_xlabel("Rezago (semanas)"); ax.legend(fontsize=8)
axes[0].set_ylabel("Correlacion con log(casos)")
fig.suptitle("Correlacion cruzada: influencia climatica rezagada sobre el dengue en Tumaco", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(SALIDA, "fig_correlacion_cruzada.png"), dpi=150, bbox_inches="tight")
print("\nFigura guardada: datos_procesados/fig_correlacion_cruzada.png")

# ---------------------------------------------------------------------------
# 2. MATRIZ DE MODELADO:  lags climaticos + autorregresivos + estacionalidad
# ---------------------------------------------------------------------------
print("\n" + "="*68)
print("Construyendo matriz de modelado...")
print("="*68)
feat = df[["fecha", "Semana_Epi", "Casos_Reales"]].copy()

# (a) rezagos autorregresivos de la propia serie de casos
for k in [1, 2, 3, 4]:
    feat[f"casos_lag{k}"] = df["Casos_Reales"].shift(k)

# (b) rezagos climaticos: lag optimo por CCF + set biologico estandar (4, 8, 12)
lags_clima = sorted(set([4, 8, 12] + list(best.values())))
print("Rezagos climaticos incluidos (semanas):", lags_clima)
for v in CLIMA:
    for k in lags_clima:
        feat[f"{v}_lag{k}"] = df[v].shift(k)

# (c) estacionalidad anual (semana epidemiologica -> senos/cosenos)
woy = df["fecha"].dt.isocalendar().week.astype(int)
feat["sin_anual"] = np.sin(2 * np.pi * woy / 52.0)
feat["cos_anual"] = np.cos(2 * np.pi * woy / 52.0)

# eliminar filas iniciales sin historia (por los lags)
antes = len(feat)
feat = feat.dropna().reset_index(drop=True)
print(f"Filas: {antes} -> {len(feat)} (se descartan las primeras {antes-len(feat)} por los rezagos)")
print(f"Predictores generados: {feat.shape[1]-3}")  # menos fecha, Semana_Epi, target

ruta = os.path.join(SALIDA, "matriz_modelado_tumaco.csv")
feat.to_csv(ruta, index=False, encoding="utf-8")
print(f"\nOK -> matriz de modelado guardada en: {ruta}")
print("Columnas:", ", ".join(feat.columns))
print("\nFase 3 completada.")
