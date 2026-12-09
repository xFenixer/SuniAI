# SuniAI — Alerta Temprana de Heladas (~3 km) en la Cordillera Blanca

**Equipo:** PapitaSz (Jhohan Huaranga & Rosa Briceño)  
**Competencia:** Hackathon IA PUCP 2026 (DSC PUCP × IA-PUCP)  
**Repositorio público:** [https://github.com/xFenixer/SuniAI](https://github.com/xFenixer/SuniAI)

---

## 1. Resumen Ejecutivo y Problema

En las zonas altoandinas de la **Cordillera Blanca (Áncash, Perú)**, las heladas nocturnas y de madrugada representan una amenaza crítica para cultivos de subsistencia y comerciales como papa, tubérculos andinos y pasturas.

Los modelos meteorológicos globales disponibles de forma abierta, como **GFS** (~27 km de resolución espacial, grilla `17×13`), suavizan la compleja topografía andina y promedian fondos de valle, laderas expuestas y cumbres. Como resultado, pierden caídas térmicas localizadas que sí impactan directamente a los productores agrarios y técnicos locales.

**SuniAI** resuelve esta brecha mediante *downscaling* estadístico-físico basado en aprendizaje profundo, proyectando pronósticos globales de baja resolución (`17×13`) hacia una grilla regional **WRF** de alta resolución (`70×35`, ~3 km) sobre cuatro variables clave:
- **`RH`**: Humedad relativa (`%`), acotada físicamente al rango $[0.0, 100.0]\%$.
- **`T`**: Temperatura del aire (`K` / `°C`).
- **`U, V`**: Componentes zonal y meridional del viento (`m/s`).

---

## 2. Instalación y Ejecución en Pocos Pasos

El producto está diseñado para ejecutarse de forma local, reproducible y ligera tanto en **CPU** como en **GPU** (`CUDA`).

### Paso 1: Clonar el repositorio
```bash
git clone https://github.com/xFenixer/SuniAI.git
cd SuniAI
```

### Paso 2: Instalar las dependencias
```bash
pip install torch numpy matplotlib
```

### Paso 3: Ejecutar el producto
```bash
python ejemplo_producto.py
```

### ¿Qué ocurre al ejecutar `python ejemplo_producto.py`?
1. **Carga del ensamble:** Inicializa `PapitaEnsembleForecaster` desde `app/gfs_forecast.py`, cargando los **60 checkpoints** entrenados (`models/*.pt`) y los parámetros estadísticos y topográficos desde `models/artefactos.npz`.
2. **Inferencia de alta resolución:** Proyecta ventanas temporales de entrada `(N, 3, 17, 13, 4)` hacia tensores de salida `(N, 70, 35, 4)` (~3 km), combinando las predicciones con pesos `[0.4, 0.6]`.
3. **Clasificación de riesgo agronómico:** Convierte la temperatura a grados Celsius ($T_{^\circ\text{C}} = T_{\text{K}} - 273.15$) y clasifica el dominio en cuatro niveles operativos:
   - `SIN RIESGO INMEDIATO` ($T_{\min} > 2.0\,^\circ\text{C}$)
   - `ALERTA PREVENTIVA` ($0.0\,^\circ\text{C} \le T_{\min} \le 2.0\,^\circ\text{C}$)
   - `HELADA` ($-3.0\,^\circ\text{C} \le T_{\min} < 0.0\,^\circ\text{C}$)
   - `HELADA SEVERA` ($T_{\min} < -3.0\,^\circ\text{C}$)
4. **Generación automática de mapas en `salidas/`:** Guarda y abre la imagen **`salidas/alerta_heladas.png`** con dos paneles comparativos:
   - **Panel izquierdo:** Campo continuo de temperatura mínima (`°C`) con el contorno de la isoterma de $0.0\,^\circ\text{C}$ y marcador (`×`) en el punto más frío.
   - **Panel derecho:** Modelo digital de elevación (`DEM`) en escala de grises con las celdas en riesgo de helada ($< 0\,^\circ\text{C}$) superpuestas y el punto crítico señalado.

---

## 3. Estructura del Repositorio

```text
SuniAI/
├── app/
│   └── gfs_forecast.py          # Motor modular de inferencia (PapitaEnsembleForecaster)
├── models/
│   ├── artefactos.npz           # Climatología horaria, media/desviación, grillas GFS/WRF y DEM
│   └── *.pt                     # 60 checkpoints del ensamble (BaseNet y PhysSkipNet)
├── salidas/
│   └── alerta_heladas.png       # Visualización de temperatura mínima y riesgo generada al ejecutar
├── train/
│   └── programm_notebook.ipynb  # Notebook reproducible de entrenamiento, validación y exportación
├── ejemplo_producto.py          # Script principal de inferencia, alertas y generación de mapas
└── README.md                    # Documentación técnica, guía de instalación y reporte del producto
```

---

## 4. Arquitectura Técnica del Ensamble

SuniAI modela anomalías respecto a la climatología horaria ($Y_{\text{pred}} = \text{Clim}(h) + \hat{A} \cdot \sigma_{\text{anom}}$) utilizando secuencias temporales de tres pasos ($t-2, t-1, t$) y codificación cíclica de la hora UTC ($\sin(2\pi h/24)$, $\cos(2\pi h/24)$):

1. **`BaseNet` (Peso `0.40`):**
   - Entrenada con función de pérdida MSE.
   - Realiza muestreo espacial bilineal (`grid_sample`) desde `17×13` hacia `70×35`, incorporando la elevación normalizada (`dem1`) y un tensor de parámetros espaciales estáticos aprendidos.

2. **`PhysSkipNet` (Peso `0.60`):**
   - Entrenada directamente optimizando la métrica objetivo de la competencia.
   - Integra **5 canales topográficos y geográficos (`dem5`)**: relieve normalizado, gradientes espaciales del terreno ($\partial z/\partial y$, $\partial z/\partial x$) y coordenadas normalizadas (`LAT`, `LON`).
   - Añade diferencias temporales explícitas ($X_t - X_{t-1}$ y $X_{t-1} - X_{t-2}$) y una conexión residual (*skip connection*) desde la entrada interpolada hacia la salida final.

3. **Postprocesamiento físico:**
   - Aplica recorte físico en la humedad relativa para garantizar consistencia meteorológica ($\text{RH} \in [0.0, 100.0]\%$).

---

## 5. Validación, Reproducibilidad y Resultados

- **Estrategia de validación sin fuga de datos (*data leakage*):** Se utilizó un corte temporal estricto reservando las últimas dos semanas de junio para validación local, evitando correlación artificial entre horas consecutivas.
- **Métricas obtenidas:**
  - **Validación local (corte temporal junio):** `0.3573`
  - **Kaggle Public Leaderboard (`submission12.csv`):** `0.44947` (ensamble con selección *top-2* por semilla entre `BaseNet` y `PhysSkipNet`, totalizando 60 modelos).
- **Reproducibilidad:** Todo el proceso de preprocesamiento, entrenamiento, validación y exportación de `models/artefactos.npz` y los 60 pesos `.pt` se encuentra documentado en `train/programm_notebook.ipynb`, utilizando exclusivamente datos oficiales de la competencia sobre la base metodológica de Carhuancho et al. (2025, *Artificial Intelligence in Geosciences*, 6, 100143).

---

## 6. Reporte del Producto y Hoja de Ruta

### Alcance operativo y uso responsable
- **Caché local y eficiencia:** El módulo de pronóstico contempla almacenamiento en caché local para reducir latencia y evitar consultas redundantes al consumir pronósticos GFS.
- **Complemento preventivo:** SuniAI está concebido como una herramienta de apoyo agronómico y alerta temprana a escala local que complementa —y no reemplaza— los avisos meteorológicos oficiales emitidos por el **SENAMHI**.

### Próximos pasos para despliegue en campo
1. **Fase 01 — Alertas geolocalizadas por parcela:** Mapear coordenadas GPS de parcelas agrícolas a las celdas `70×35` para enviar alertas tempranas automatizadas vía WhatsApp o SMS ante riesgo de helada nocturna.
2. **Fase 02 — Calibración con estaciones locales:** Incorporar registros históricos de estaciones meteorológicas del Callejón de Huaylas para corregir sesgos locales de fondo de valle.
3. **Fase 03 — Visor web ligero:** Desplegar una interfaz cartográfica ligera con pronósticos horarios de temperatura mínima y nivel de riesgo para asociaciones agrarias, técnicos y municipalidades de Áncash.
