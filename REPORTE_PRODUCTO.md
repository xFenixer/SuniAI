# Reporte de Producto · SuniAI

**Equipo:** PapitaSz (Jhohan Huaranga y Rosa Briceño)  
**Competencia:** Hackathon IA PUCP 2026 · DSC PUCP × IA-PUCP  
**Repositorio público:** https://github.com/xFenixer/PapitaSz  
**Video pitch:** [Pegar enlace del video pitch]

---

## 1. ¿Cuál es el problema real que resuelve el producto y quiénes son sus usuarios?

En la Cordillera Blanca, las heladas radiativas y advectivas nocturnas provocan pérdidas severas en cultivos altoandinos (como papa, tubérculos andinos, hortalizas de altura y pasturas) cuando la temperatura desciende bruscamente durante la madrugada. Los pronósticos meteorológicos globales de libre acceso (como GFS, con resolución aproximada de ~27 km, grilla `17×13`) promedian la compleja topografía andina y no distinguen microclimas entre fondos de valle, laderas expuestas y zonas altas.

**SuniAI** resuelve esta brecha generando pronósticos meteorológicos de alta resolución espacial (~3 km, grilla WRF `70×35`) para humedad relativa (`RH`), temperatura (`T`) y viento (`U`, `V`). Sus usuarios principales son asociaciones de productores agrícolas, técnicos agrarios locales, municipalidades distritales y comités de gestión de riesgo de desastres en la sierra de Áncash.

## 2. ¿Cómo funciona la solución y qué rol cumple el modelo de IA?

El núcleo de **SuniAI** es un ensamble neuronal de *downscaling* estadístico-físico que transforma campos atmosféricos de baja resolución (`17×13`) en campos detallados (`70×35`) guiados por el relieve topográfico y la evolución temporal:

- **Familia `BaseNet` (peso `0.40`):** Red entrenada con pérdida MSE que combina las 4 variables meteorológicas, la elevación normalizada (`dem1`), codificación cíclica horaria (`sin` y `cos` de la hora UTC), muestreo espacial hacia la grilla WRF y un parámetro estático aprendido.
- **Familia `PhysSkipNet` (peso `0.60`):** Red entrenada directamente con la métrica de evaluación que incorpora 5 canales topográficos/espaciales (`dem5`: elevación normalizada, gradientes espaciales `dy`/`dx` y coordenadas normalizadas `LAT`/`LON`), diferencias temporales (`t - (t-1)` y `t - (t-2)`), conexión *skip* sobre el campo base interpolado y muestreo hacia la grilla `70×35`.
- **Postprocesamiento físico:** Restricción de la humedad relativa estimada al rango físico válido `[0.0, 100.0] %`.

## 3. ¿Cómo se validó el rendimiento del modelo?

Para evitar fugas de información por autocorrelación entre horas consecutivas, se aplicó una validación con corte temporal reservando las últimas dos semanas de junio como conjunto de validación local. Sobre este esquema, la selección de los mejores checkpoints por semilla (top-2) y la combinación ponderada `0.40 * base + 0.60 * phys_skip` obtuvo un puntaje local de **`0.3573`** y **`0.44947`** en el *Public Leaderboard* de Kaggle (`submission12.csv`). El entrenamiento completo, la evaluación y la exportación de los 60 checkpoints junto con `artefactos.npz` son reproducibles desde `train/programm_notebook.ipynb`.

## 4. ¿Cómo se integra el modelo en un flujo funcional de producto?

La inferencia está encapsulada en `app/gfs_forecast.py` y ejemplificada en `ejemplo_producto.py`. El módulo carga `models/artefactos.npz` y los pesos del ensamble en `models/`, procesa secuencias temporales de entrada y entrega arreglos de dimensión `(N, 70, 35, 4)` listos para identificar celdas con temperatura crítica y condiciones favorables para heladas. Cuando se conecta a fuentes externas de pronóstico GFS (como Open-Meteo), el flujo contempla almacenamiento en caché local para evitar consultas redundantes y mantener respuestas rápidas.

## 5. ¿Qué limitaciones actuales tiene y qué consideraciones éticas o operativas se tomaron?

- **Dependencia de pronóstico base:** La precisión del *downscaling* depende de la calidad del pronóstico GFS de entrada y de la cobertura de eventos extremos históricos en el entrenamiento.
- **Uso responsable:** Las salidas de **SuniAI** están diseñadas como herramienta de apoyo preventivo para alerta temprana y planificación agronómica, complementando —y no reemplazando— los avisos oficiales del SENAMHI y el conocimiento local de los agricultores.
- **Integridad de datos:** El entrenamiento y la evaluación competitiva se ejecutaron exclusivamente con los conjuntos oficiales de la competencia.

## 6. ¿Cuáles son los próximos pasos para escalar el producto?

1. **Alertas geolocalizadas por parcela o comunidad:** Mapear coordenadas GPS de parcelas a celdas específicas de la grilla `70×35` y enviar alertas tempranas por WhatsApp o SMS cuando el pronóstico nocturno cruce umbrales de helada.
2. **Calibración con estaciones meteorológicas locales:** Incorporar registros históricos de estaciones automáticas en el Callejón de Huaylas para reducir sesgos locales.
3. **Panel visual ligero:** Desplegar un visor web con mapas de riesgo por horario para técnicos agrarios y gobiernos locales.
