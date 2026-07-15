"""
============================================================================
TFM - Dengue Tumaco | FASE 5 (Despliegue): dataset para el Dashboard
----------------------------------------------------------------------------
Genera los archivos que alimentan el cuadro de mando en Power BI:

  1) dataset_dashboard.csv  -> línea histórica de casos + clima + predicciones
     de ARIMAX y Random Forest en los horizontes h1..h4 + umbral de alerta.
  2) pronostico_actual.csv  -> alerta operativa: predicción de casos para las
     próximas 1 a 4 semanas (lo que verían los KPIs del panel).

Reutiliza exactamente el mismo modelado validado en la Fase 4.
Autor: Fredy Armando Romero Rodriguez
============================================================================
REQUISITOS:  pip install pandas numpy scikit-learn statsmodels
EJECUCION:   python 04_dataset_dashboard.py
============================================================================
"""
import os, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
import statsmodels.api as sm
warnings.filterwarnings("ignore")

SALIDA = "datos_procesados"
HORIZONTES = [1, 2, 3, 4]
N_TEST = 156

base = pd.read_csv(os.path.join(SALIDA, "dataset_tumaco_semanal.csv"), parse_dates=["fecha"])
mat  = pd.read_csv(os.path.join(SALIDA, "matriz_modelado_tumaco.csv"), parse_dates=["fecha"])
N = len(mat)

clima_exog = [c for c in mat.columns
              if any(v in c for v in ["Temperatura", "Precipitacion", "Humedad"])
              and not c.endswith("_lag0")]
rf_cols   = ["Casos_Reales"] + [f"casos_lag{k}" for k in [1, 2, 3, 4]] + clima_exog + ["sin_anual", "cos_anual"]
exog_cols = clima_exog + ["sin_anual", "cos_anual"]
y = mat["Casos_Reales"].astype(float).values
X = mat[rf_cols].values
train_end = N - N_TEST
RF_PARAMS = dict(n_estimators=500, max_depth=14, min_samples_leaf=1, random_state=42, n_jobs=-1)

print("Generando predicciones h1..h4 para el dashboard...")

# ---- Random Forest (walk-forward, reentrenado periodicamente) ----
pred_rf = {h: np.full(N, np.nan) for h in HORIZONTES}
for h in HORIZONTES:
    m = None
    for t in range(train_end - h, N - h):
        if (t - (train_end - h)) % 13 == 0 or m is None:
            idx = np.arange(0, t - h + 1)
            m = RandomForestRegressor(**RF_PARAMS).fit(X[idx], y[idx + h])
        pred_rf[h][t + h] = max(0.0, m.predict(X[t:t+1])[0])

# ---- ARIMAX (params en train, walk-forward por append) ----
ylog = np.log1p(mat["Casos_Reales"].astype(float))
E = mat[exog_cols].astype(float)
res = sm.tsa.SARIMAX(ylog.iloc[:train_end], exog=E.iloc[:train_end], order=(2, 0, 2),
                     trend="c", enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
pred_ax = {h: np.full(N, np.nan) for h in HORIZONTES}
for t in range(train_end - 1, N - 1):
    pasos = min(max(HORIZONTES), N - 1 - t)
    if pasos <= 0: break
    fc = res.get_forecast(steps=pasos, exog=E.iloc[t+1:t+1+pasos]).predicted_mean.values
    for h in HORIZONTES:
        if h <= pasos:
            pred_ax[h][t + h] = max(0.0, np.expm1(fc[h-1]))
    res = res.append(endog=ylog.iloc[t+1:t+2], exog=E.iloc[t+1:t+2], refit=False)

# ---- Umbral de alerta estacional (percentil 75 historico por semana ISO) ----
base["semana_iso"] = base["fecha"].dt.isocalendar().week.astype(int)
umbral = base.groupby("semana_iso")["Casos_Reales"].quantile(0.75).rename("Umbral_Alerta")

# ---- Consolidar dataset ancho para Power BI ----
dash = mat[["fecha", "Semana_Epi", "Casos_Reales"]].copy()
dash = dash.merge(base[["fecha", "Temperatura_Promedio", "Precipitacion_Total", "Humedad_Relativa"]],
                  on="fecha", how="left")
for h in HORIZONTES:
    dash[f"Pred_ARIMAX_h{h}"] = np.round(pred_ax[h], 2)
    dash[f"Pred_RandomForest_h{h}"] = np.round(pred_rf[h], 2)
dash["semana_iso"] = dash["fecha"].dt.isocalendar().week.astype(int)
dash = dash.merge(umbral, on="semana_iso", how="left").drop(columns="semana_iso")
dash.to_csv(os.path.join(SALIDA, "dataset_dashboard.csv"), index=False, encoding="utf-8")
print("OK -> dataset_dashboard.csv  (", len(dash), "filas )")
print("Columnas:", ", ".join(dash.columns))
print("\nListo. Este CSV alimenta el dashboard en Power BI.")
