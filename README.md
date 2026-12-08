# SuniAI · Alerta Temprana de Heladas Agrícolas (Cordillera Blanca)

**Equipo PapitaSz · Hackathon IA PUCP 2026 (DSC PUCP × IA-PUCP)**

**SuniAI** (desarrollado por el equipo **PapitaSz**) transforma pronósticos meteorológicos globales de baja resolución (GFS, grilla `17×13`, ~27 km) en campos de alta resolución espacial (grilla WRF `70×35`, ~3 km) para **humedad relativa (`RH`, %)**, **temperatura (`T`, K)** y **viento (`U`, `V`, m/s)** en la Cordillera Blanca, orientados a la **detección temprana de riesgo de heladas agrícolas** en zonas altoandinas.

## ¿Para quién es y qué problema resuelve?

- **Público objetivo:** Pequeños y medianos agricultores altoandinos, asociaciones productoras, comités de gestión de riesgo de desastres y técnicos agrarios en zonas de ladera y valle de la Cordillera Blanca.
- **Problema:** Los pronósticos globales (~27 km) promedian el relieve andino y subestiman o difuminan las caídas térmicas localizadas que dañan cultivos sensibles (como papa, cultivos andinos o pasturas) durante la madrugada y primeras horas de la mañana.
- **Solución:** Un ensamble neuronal de *downscaling* que incorpora información topográfica (`DEM`), gradientes del terreno, coordenadas espaciales y dinámica temporal para estimar condiciones a ~3 km y facilitar la lectura de zonas críticas de temperatura y humedad.

## Resultados y rendimiento

- **Validación local (corte temporal):** `0.3573` con el ensamble final `0.40 * base + 0.60 * phys_skip` (selección top-2 por semilla).
- **Kaggle Public Leaderboard (`submission12.csv`):** `0.44947`.
- **Arquitecturas del ensamble:**
  - **`base` (peso `0.40`):** `BaseNet` entrenada con pérdida MSE, elevación normalizada (`dem1`), codificación cíclica horaria (`sin`/`cos` de hora UTC), muestreo espacial hacia la grilla WRF (`70×35`) y parámetro estático aprendido.
  - **`phys_skip` (peso `0.60`):** `PhysSkipNet` entrenada con pérdida métrica, 5 canales topográficos/espaciales (`dem5`: relieve normalizado, gradientes `dy`/`dx` y coordenadas normalizadas `LAT`/`LON`), diferencias temporales (`t - (t-1)` y `t - (t-2)`), conexión *skip* del campo actual interpolado y muestreo hacia la grilla WRF (`70×35`).
- **Postprocesamiento:** Recorte físico de `RH` al rango `[0.0, 100.0]`.

## Estructura del repositorio

```text
├── README.md                    ← documentación principal del producto SuniAI
├── REPORTE_PRODUCTO.md          ← respuestas a las 6 preguntas clave para el jurado
├── ejemplo_producto.py          ← ejecución de prueba y generación de salidas para alerta agrícola
├── requirements.txt             ← dependencias del entorno Python
├── data/                        ← datos oficiales de Kaggle (no se suben a GitHub)
├── train/
│   ├── starter_notebook.ipynb   ← notebook base de la competencia
│   └── programm_notebook.ipynb  ← entrenamiento del ensamble final y generación de submission
├── models/                      ← artefactos.npz y 60 checkpoints .pt del ensamble final
└── app/
    └── gfs_forecast.py          ← descarga/procesamiento GFS y motor de inferencia de SuniAI
