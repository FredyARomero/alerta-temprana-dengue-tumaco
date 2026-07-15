"""
============================================================================
TFM - Dengue Tumaco | FASE 4 CRISP-DM - Modelado y evaluacion comparativa
----------------------------------------------------------------------------
Compara ambos modelos en igualdad de condiciones:
  * El Random Forest se reentrena periodicamente durante la validacion
    walk-forward, del mismo modo que el ARIMAX incorpora datos nuevos.
  * Sus hiperparametros se ajustan mediante validacion temporal sobre el
    tramo de entrenamiento, sin acceder en ningun momento al de prueba.
Autor: Fredy Armando Romero Rodriguez
============================================================================
REQUISITOS:  pip install pandas numpy scikit-learn statsmodels
EJECUCION:   python 03_modelado.py
============================================================================
"""
import os, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import statsmodels.api as sm
warnings.filterwarnings("ignore")

SALIDA = "datos_procesados"
HORIZONTES = [1, 2, 3, 4]
N_TEST     = 156     # ~3 anios finales para evaluar
REFIT_RF   = 13      # reentrenar el RF cada 13 semanas (~trimestral)

df = pd.read_csv(os.path.join(SALIDA, "matriz_modelado_tumaco.csv"), parse_dates=["fecha"]).reset_index(drop=True)
N = len(df)
clima_exog = [c for c in df.columns
              if any(v in c for v in ["Temperatura", "Precipitacion", "Humedad"])
              and not c.endswith("_lag0")]
rf_cols  = ["Casos_Reales"] + [f"casos_lag{k}" for k in [1, 2, 3, 4]] + clima_exog + ["sin_anual", "cos_anual"]
exog_cols = clima_exog + ["sin_anual", "cos_anual"]
y = df["Casos_Reales"].astype(float).values
X_all = df[rf_cols].values
train_end = N - N_TEST

print("="*70)
print("FASE 4 | Modelado y evaluacion: ARIMAX vs Random Forest")
print("="*70)
print(f"Observaciones: {N} | test: {N_TEST} | RF reentrenado cada {REFIT_RF} semanas")

# ---------------------------------------------------------------------------
# 1. AJUSTE DE HIPERPARAMETROS DEL RF (validacion temporal, solo en train)
# ---------------------------------------------------------------------------
print("\n[1] Ajustando hiperparametros del Random Forest (h=1, TimeSeriesSplit)...")
grid = [{"n_estimators": ne, "max_depth": md, "min_samples_leaf": ml}
        for ne in (300, 500) for md in (8, 14, None) for ml in (1, 3)]
Xtr_full, ytr_full = X_all[:train_end - 1], y[1:train_end]  # h=1
tscv = TimeSeriesSplit(n_splits=4)
mejor, mejor_mae = None, np.inf
for g in grid:
    maes = []
    for tr, va in tscv.split(Xtr_full):
        m = RandomForestRegressor(random_state=42, n_jobs=-1, **g).fit(Xtr_full[tr], ytr_full[tr])
        maes.append(mean_absolute_error(ytr_full[va], m.predict(Xtr_full[va])))
    if np.mean(maes) < mejor_mae:
        mejor_mae, mejor = np.mean(maes), g
print(f"    Mejores hiperparametros: {mejor}  (MAE val = {mejor_mae:.3f})")

# ---------------------------------------------------------------------------
# 2. RANDOM FOREST con reentrenamiento periodico (walk-forward, leakage-free)
# ---------------------------------------------------------------------------
print("\n[2] Random Forest walk-forward...")
pred_rf = {h: np.full(N, np.nan) for h in HORIZONTES}
importancias = None
for h in HORIZONTES:
    modelo_rf, ultimo_fit = None, -10**9
    for t in range(train_end - h, N - h):
        if (t - (train_end - h)) % REFIT_RF == 0 or modelo_rf is None:
            idx = np.arange(0, t - h + 1)            # pares observados (i+h <= t)
            modelo_rf = RandomForestRegressor(random_state=42, n_jobs=-1, **mejor)
            modelo_rf.fit(X_all[idx], y[idx + h])
            if h == 1 and t >= train_end:
                importancias = modelo_rf.feature_importances_
        pred_rf[h][t + h] = max(0.0, modelo_rf.predict(X_all[t:t+1])[0])

# ---------------------------------------------------------------------------
# 3. ARIMAX (igual que antes: params en train, walk-forward por append)
# ---------------------------------------------------------------------------
print("[3] ARIMAX walk-forward...")
ylog = np.log1p(df["Casos_Reales"].astype(float))
E = df[exog_cols].astype(float)
res = sm.tsa.SARIMAX(ylog.iloc[:train_end], exog=E.iloc[:train_end], order=(2, 0, 2),
                     trend="c", enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
pred_ax = {h: np.full(N, np.nan) for h in HORIZONTES}
for t in range(train_end - 1, N - 1):
    pasos = min(max(HORIZONTES), N - 1 - t)
    if pasos <= 0:
        break
    fc = res.get_forecast(steps=pasos, exog=E.iloc[t+1:t+1+pasos]).predicted_mean.values
    for h in HORIZONTES:
        if h <= pasos:
            pred_ax[h][t + h] = max(0.0, np.expm1(fc[h - 1]))
    res = res.append(endog=ylog.iloc[t+1:t+2], exog=E.iloc[t+1:t+2], refit=False)

# ---------------------------------------------------------------------------
# 4. METRICAS
# ---------------------------------------------------------------------------
def met(yt_all, yp):
    m = ~np.isnan(yp); a, b = yt_all[m], yp[m]
    return mean_absolute_error(a, b), np.sqrt(mean_squared_error(a, b)), r2_score(a, b), int(m.sum())

filas = []
print("\n" + "="*70)
print(f"{'Modelo':<15}{'Horizonte':<11}{'MAE':>8}{'RMSE':>9}{'R2':>8}{'n':>6}")
print("-"*70)
for h in HORIZONTES:
    for nombre, pred in [("ARIMAX", pred_ax[h]), ("Random Forest", pred_rf[h])]:
        mae, rmse, r2, n = met(y, pred)
        filas.append({"Modelo": nombre, "Horizonte_semanas": h,
                      "MAE": round(mae, 3), "RMSE": round(rmse, 3), "R2": round(r2, 3), "n_test": n})
        print(f"{nombre:<15}{h:<11}{mae:>8.3f}{rmse:>9.3f}{r2:>8.3f}{n:>6}")
print("="*70)
pd.DataFrame(filas).to_csv(os.path.join(SALIDA, "metricas_modelos.csv"), index=False)

if importancias is not None:
    imp = pd.DataFrame({"variable": rf_cols, "importancia": importancias}).sort_values("importancia", ascending=False)
    imp.to_csv(os.path.join(SALIDA, "importancia_variables_rf.csv"), index=False)
    print("\nTop 6 predictores (RF ajustado, h=1):")
    print(imp.head(6).to_string(index=False))

pd.DataFrame({"fecha": df["fecha"], "Semana_Epi": df["Semana_Epi"], "Casos_Reales": df["Casos_Reales"],
              "Pred_ARIMAX_h1": pred_ax[1], "Pred_RandomForest_h1": pred_rf[1]}
             ).to_csv(os.path.join(SALIDA, "predicciones_para_powerbi.csv"), index=False)
print("\nGuardado: metricas_modelos.csv, importancia_variables_rf.csv, predicciones_para_powerbi.csv")
print("Fase 4 completada.")
