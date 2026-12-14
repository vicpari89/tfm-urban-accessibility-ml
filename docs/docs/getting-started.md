# Introducción a los notebooks

Esta web es la versión publicada de los notebooks del TFM, que acompañan a la memoria. Para leerlos no hace falta ejecutar nada.

## Qué es un notebook aquí

Cada notebook es un paso del análisis, desde la exploración de los datos hasta el contraste de las hipótesis. Tiene su código, sus salidas y sus conclusiones, y se lee de arriba abajo.

## Cómo leerlos

Siguen el orden de la numeración. Esta tabla los agrupa por fase.

| Fase | Notebooks |
|---|---|
| Limpieza y análisis exploratorio | [0.01 Algeciras](notebooks/0.01-exploratory-analysis-algeciras.ipynb), [0.02 Albacete](notebooks/0.02-exploratory-analysis-albacete.ipynb) |
| Geoespacial | [0.03 Algeciras](notebooks/0.03-geospatial-algeciras.ipynb), [0.04 Albacete](notebooks/0.04-geospatial-albacete.ipynb), [0.05 Comparación](notebooks/0.05-comparison-algeciras-albacete.ipynb) |
| Correlaciones y partición | [0.06 Correlaciones](notebooks/0.06-correlation-analysis.ipynb), [0.07 Partición](notebooks/0.07-split-analysis.ipynb) |
| Modelos | [0.08 Modelos base](notebooks/0.08-baseline-models.ipynb), [0.09 Modelos de árboles](notebooks/0.09-tree-models.ipynb) |
| Ajuste y experimentos | [0.10 Matriz de experimentos](notebooks/0.10-experiment-matrix.ipynb), [0.11 Ajuste de hiperparámetros](notebooks/0.11-hyperparameter-tuning.ipynb), [0.12 Matriz ajustada](notebooks/0.12-tuned-experiment-matrix.ipynb), [0.13 Variantes del ajuste](notebooks/0.13-tuning-variants.ipynb) |
| Sensibilidad | [0.14 Umbral](notebooks/0.14-threshold-sensitivity.ipynb) |
| Hipótesis | [0.15 Contraste](notebooks/0.15-hypothesis-testing.ipynb), [0.16 Transferencia entre ciudades](notebooks/0.16-city-transfer.ipynb) |
| Interpretabilidad | [0.17 Importancia por perfil](notebooks/0.17-feature-importance-by-profile.ipynb) |
| Ruido | [0.18 Sensibilidad al ruido](notebooks/0.18-noise-sensitivity.ipynb) |
| Pendiente del MDT02 (OS2, H7) | [0.19 Pendiente de Albacete](notebooks/0.19-os2-pendiente-albacete.ipynb), [0.20 Frente al inventario](notebooks/0.20-os2-comparacion-inventario.ipynb), [0.21 H7 con el MDT02](notebooks/0.21-os2-h7-sustituir-pendiente.ipynb), [0.22 H7 con la pendiente total](notebooks/0.22-os2-h7-porcentaje-incumplimiento.ipynb) |
| Casos depende | [0.23 Por tipo de modelo](notebooks/0.23-depende-por-causa.ipynb) |

## Relación con el código

Los notebooks llaman al paquete `urban_accessibility_ml/`, y los resultados que guardan salen en `reports/`.

Los notebooks `0.01` a `0.06` forman parte del pipeline de datos, y `make unified` los ejecuta en orden. Los mapas de `0.03` y `0.04` no entran en el pipeline. El resto de notebooks son solo de análisis y leen el resultado del pipeline.

## Cómo reproducirlos

Los datos en bruto están en [Zenodo](https://zenodo.org/records/23168998), con acceso restringido. Los pasos están en el [README](https://github.com/vicpari89/tfm-urban-accessibility-ml#reproducing-the-unified-dataset), en las secciones *Reproducing the unified dataset* y siguientes.

## Memoria

La memoria y su repositorio están en [tfm-urban-accessibility-ml-thesis](https://github.com/vicpari89/tfm-urban-accessibility-ml-thesis/).
