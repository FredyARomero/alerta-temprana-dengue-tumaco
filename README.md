# Sistema de alerta temprana de dengue — Tumaco (Nariño, Colombia)

Código fuente del Trabajo de Fin de Máster que desarrolla y evalúa un sistema de alerta
temprana de dengue para el municipio de San Andrés de Tumaco. El trabajo compara un modelo
estadístico (**ARIMAX**) con un algoritmo de aprendizaje automático (**Random Forest**) e
integra los resultados en un tablero de Power BI.

Autor: **Fredy Armando Romero Rodríguez**
Metodología: **CRISP-DM**

---

## Fuentes de datos (abiertas)

- **Incidencia de dengue:** [OpenDengue](https://opendengue.org/data.html), que recopila las
  notificaciones del Sistema de Vigilancia en Salud Pública de Colombia (SIVIGILA), a nivel
  municipal y con resolución semanal.
- **Variables climáticas:** [NASA POWER](https://power.larc.nasa.gov/): temperatura,
  precipitación y humedad relativa, obtenidas por coordenadas.

Todos los datos son recuentos agregados y variables ambientales. No contienen información personal.

## Estructura y orden de ejecución

| Script | Fase (CRISP-DM) | Descripción |
|--------|-----------------|-------------|
| `01_etl_tumaco.py` | Preparación de datos | Descarga el clima de NASA POWER, carga los casos de OpenDengue, reconstruye el calendario semanal completo y une ambas fuentes. |
| `02_features_correlacion.py` | Ingeniería de características | Calcula la correlación cruzada clima-casos y construye la matriz de predictores. |
| `03_modelado.py` | Modelado y evaluación | Entrena y compara ARIMAX y Random Forest mediante validación temporal deslizante; calcula MAE, RMSE y R² por horizonte. |
| `04_dataset_dashboard.py` | Despliegue | Consolida predicciones (h1-h4), clima y umbral de alerta en un único archivo. |
| `05_convertir_powerbi.py` | Despliegue | Adapta el archivo al formato regional español para Power BI. |

## Requisitos

```
pip install -r requirements.txt
```

## Ejecución

1. Descargar el extracto espacial de OpenDengue desde https://opendengue.org/data.html y
   guardarlo en esta carpeta como `opendengue_spatial.csv`.
2. Ejecutar los scripts en orden:

```
python 01_etl_tumaco.py
python 02_features_correlacion.py
python 03_modelado.py
python 04_dataset_dashboard.py
python 05_convertir_powerbi.py
```

Los resultados se guardan en la carpeta `datos_procesados/`.

## Nota

La memoria del TFM reproduce fragmentos condensados de estos scripts con fines de lectura.
Este repositorio contiene las versiones completas y ejecutables.
