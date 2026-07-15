# -*- coding: utf-8 -*-
"""
Convierte dataset_dashboard.csv a formato español para Power BI,
evitando el problema del separador decimal (punto vs coma).
Ejecutar:  python 05_convertir_powerbi.py
"""
import pandas as pd

ENTRADA = "datos_procesados/dataset_dashboard.csv"
SALIDA  = "datos_procesados/dataset_dashboard_powerbi.csv"

# se lee el archivo original (con punto decimal, tal como lo escribió Python)
df = pd.read_csv(ENTRADA)

# se redondean las columnas numéricas para una lectura limpia
num = df.select_dtypes(include="number").columns
df[num] = df[num].round(2)

# se guarda con ';' como separador de columnas y ',' como separador decimal.
# 'utf-8-sig' asegura que las tildes se vean bien en Power BI.
df.to_csv(SALIDA, sep=";", decimal=",", index=False, encoding="utf-8-sig")

print("Listo -> dataset_dashboard_powerbi.csv (formato español, listo para Power BI)")
print("Importa ESTE archivo, no el anterior.")
