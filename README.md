# Urban Accessibility ML

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Código, resultados y notebooks del Trabajo Fin de Máster *Modelo de clasificación de la accesibilidad de las vías urbanas a partir de parámetros extraíbles de imágenes* (Máster en Ciencia de Datos, UOC), de Víctor Pariente González.

El objetivo general del trabajo es el **diseño e implementación de un modelo de clasificación de la accesibilidad del viario urbano** basado en técnicas de *machine learning*, a partir de conjuntos de datos de estudios de accesibilidad de dos ciudades (Albacete y Algeciras). Se trata de evaluar la viabilidad de clasificar la accesibilidad de las calles, a partir de un subconjunto de aquellos parámetros que se puedan obtener a partir de imágenes aéreas de alta resolución, o imágenes a pie de calle; y con qué fiabilidad. Además, se evalúa si parte de los parámetros se pueden obtener a partir de fuentes públicas cartográficas, sin necesidad de procesar las imágenes.

## Hipótesis de investigación

| | Hipótesis | Se refuta si… |
|---|---|---|
| **H1** | Utilizando únicamente variables que se puedan obtener potencialmente a partir de fuentes cartográficas públicas o de imágenes aéreas, se clasifica la accesibilidad con un rendimiento suficiente, similar a cuando se evalúa con todos los parámetros | El rendimiento es claramente inferior al del modelo con todas las variables |
| **H2** | Utilizando únicamente variables que se puedan obtener potencialmente a partir de imágenes a pie de calle, se clasifica la accesibilidad con un rendimiento suficiente, similar a cuando se evalúa con todos los parámetros | El rendimiento es claramente inferior al del modelo con todas las variables |
| **H3** | Combinar las variables cartográficas y aéreas con las de imágenes a pie de calle mejora el rendimiento de los modelos que utilizan únicamente uno de los dos conjuntos | No se aprecia mejora suficiente |
| **H4** | El entrenamiento del modelo con los datos de una ciudad es transferible a otra ciudad (es decir, tiene un rendimiento similar) | El rendimiento en la otra ciudad es claramente inferior |
| **H5** | Las dimensiones que exigen traslado in situ no son necesarias para obtener un modelo de calidad suficiente | Al excluir las dimensiones in situ el rendimiento es claramente inferior |
| **H6** | La importancia de las variables para clasificar la accesibilidad es distinta según el perfil de diversidad funcional | Las variables más importantes coinciden en todos los perfiles |
| **H7** | (Secundaria, OS2) Las variables obtenidas de fuentes cartográficas públicas confirman que son viables para sustituir a las medidas in situ sin una pérdida significativa de rendimiento | Los valores reales no confirman la estimación o el rendimiento es claramente inferior |

En los notebooks, «claramente inferior» significa una F1 macro por debajo del 80 % de la referencia (el conjunto completo en H1, H2 y H5, y el resultado dentro de la misma ciudad en H4). Cada notebook explica el criterio y los resultados con detalle.

## Requisitos

* Python 3.10 y [uv](https://docs.astral.sh/uv/).
* Los datos originales, archivados en [Zenodo](https://zenodo.org/records/23168998) con acceso restringido (evaluación académica del TFM). Solicita el acceso, descarga los archivos y colócalos en `data/raw/albacete/` (`albacete_1.sql`, `zz_gis_e.sql`, `zz_gis_v.sql`) y en `data/raw/algeciras/` (`260518_Tabla_resultados_Edificios_Algeciras.xlsx`, `260522_Tabla_resultados_Viario_Algeciras.xlsx`).

```bash
uv sync
uv run python -m urban_accessibility_ml.data.dataset   # comprueba que los archivos están en su sitio
```

## Inicio rápido

Los resultados de las ejecuciones largas están guardados en `reports/results/`, así que los notebooks se pueden leer sin ejecutar nada largo. Para reproducirlos desde los datos originales:

| Comando | Qué hace |
|---|---|
| `make data` | Comprueba, limpia, unifica y valida los datos originales. Escribe `data/processed/streets_unified.csv`. |
| `make unified` | Mismo resultado, ejecutando los notebooks `0.01` a `0.06` sobre copias temporales. |
| `make tune` | Ajusta los hiperparámetros de los cuatro modelos en cada una de las 17 particiones. Se puede reanudar. |
| `make tune-variants` | Repite el ajuste con otra semilla y más candidatos (varias horas). |
| `make experiments` | Ejecuta la matriz de experimentos con hiperparámetros por defecto y ajustados (unos 8 minutos). |
| `make sensitivity` | Sensibilidad de las hipótesis al umbral de dimensiones. |
| `make shap` | Importancia de las variables por perfil (permutación, Gini y SHAP) para H6. |
| `make noise` | Añade ruido al test de los conjuntos de variables de imágenes o mapas (varios minutos). |
| `make test` | Tests unitarios y comprobaciones de calidad del dataset unificado. |
| `make lint` / `make format` | Revisa o formatea el código con ruff. |
| `make docs` | Construye los notebooks como página web en `docs/site/` (con `EXECUTE=0` no los ejecuta). |

`make help` lista todos los comandos. Ejecútalos con `uv run make ...` si el entorno virtual no está activado.

## Notebooks

Están numerados en el orden del trabajo y también se publican como página web (mkdocs-material).

| Notebooks | Contenido |
|---|---|
| `0.01` a `0.06` | Análisis exploratorio, geoespacial y de correlaciones de ambas ciudades, y dataset unificado. |
| `0.07` a `0.13` | Particiones de entrenamiento y test, modelos base y de árboles, matriz de experimentos, ajuste de hiperparámetros y sus variantes. |
| `0.14` a `0.16` | Sensibilidad al umbral, contraste de hipótesis (H1 a H5) y transferencia entre ciudades (H4). |
| `0.17` | Importancia de las variables por perfil (H6). |
| `0.18` | Sensibilidad al ruido en las variables de imágenes y mapas. |
| `0.19` a `0.22` | Objetivo secundario OS2 y H7, con la pendiente real de las calles de Albacete obtenida del modelo digital del terreno (MDT02). |
| `0.23` | Los casos cuyo veredicto depende del modelo, por tipo de modelo. |

## Organización del proyecto

```
├── Makefile                <- Comandos del proyecto (`make help`)
├── data                    <- raw (Zenodo), interim, processed (`streets_unified.csv`) y external
├── docs                    <- Configuración de mkdocs de la web de notebooks
├── notebooks               <- Notebooks numerados (`0.01` a `0.23`)
├── reports
│   ├── figures             <- Figuras de la memoria
│   └── results             <- CSV y JSON con los resultados del ajuste, experimentos, hipótesis, ruido y H6
├── scripts                 <- `build_docs.sh` y `download_raw.py` (datos originales desde Zenodo)
├── tests                   <- Tests unitarios, una carpeta por paquete
└── urban_accessibility_ml  <- Código fuente
    ├── data                <- Pipeline de los datos originales a `streets_unified.csv`
    ├── preprocessing       <- Conjuntos de variables, perfiles y las 17 particiones agrupadas
    ├── modeling            <- Modelos, ajuste, matriz de experimentos, sensibilidad y ruido
    ├── hypotheses          <- Criterio de refutación y análisis de cada hipótesis
    ├── explain             <- Importancia de variables (permutación, Gini y SHAP)
    ├── slope               <- Pendiente real de las calles desde el modelo de elevaciones (OS2)
    └── plotting            <- Paletas de colores y estilo de las figuras
```

## Documentación

`make docs` construye los notebooks como página web. Se publica en GitHub Pages con `.github/workflows/docs.yml` al subir un «tag», o a mano desde la pestaña Actions. Los notebooks se guardan sin salidas (`nbstripout`), así que en cada clon hay que ejecutar `uv run nbstripout --install`. El workflow necesita el «secret» `ZENODO_TOKEN` para descargar los datos originales.

## Generación y configuración del proyecto

La estructura del repositorio se generó con [Cookiecutter Data Science v2 (CCDS)](https://cookiecutter-data-science.drivendata.org/) mediante `uvx`.

### Comando de generación

`uvx --from cookiecutter-data-science ccds`

### Opciones de Cookiecutter y decisiones de arquitectura

* **project_name:** `Urban Accessibility ML` — Título legible del proyecto.
* **repository_name:** `urban_accessibility_ml` — Nombre del directorio raíz del repositorio.
* **module_name:** `urban_accessibility_ml` — Nombre del paquete de Python dentro de `urban_accessibility_ml/`.
* **author_name:** `Víctor Pariente González` — Autor y responsable.
* **environment_manager:** `uv` — Gestor de paquetes y entornos virtuales rápido, escrito en Rust.
* **dependency_file:** `pyproject.toml` — Metadatos y dependencias del proyecto en un único archivo estándar.
* **pydata_packages:** `none` — Se parte de cero y las dependencias se añaden con `uv add`.
* **testing_framework:** `pytest` — Framework de tests con `assert` nativo y fixtures.
* **linting_and_formatting:** `ruff` — Linter y formateador muy rápido que sustituye a `flake8`, `black` e `isort`.
* **open_source_license:** `MIT` — Licencia permisiva de código abierto.
* **docs:** `mkdocs` — Documentación en Markdown con soporte de `mkdocs-material`.
* **include_code_scaffold:** `Yes` — Incluye plantillas iniciales de módulos (`dataset.py`, `features.py`, etc.) y estructura básica de tests.

## Licencia

[MIT](LICENSE).
