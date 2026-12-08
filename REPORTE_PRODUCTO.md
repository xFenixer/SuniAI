# Reporte del producto · PapitaSz

**- Integrantes:** Jhohan Huaranga, Rosa Briceño
**- Producto:** se ejecuta en local, ver README
**- Video pitch:** [Pegar link del video pitch]

---

## 1. ¿Qué modelo o arquitectura usaron?

Implementamos un ensamble neuronal de *downscaling* espacio-temporal que transforma secuencias de 3 pasos horarios (`[t-2, t-1, t]`) del modelo global GFS (grilla `17×13`, ~27 km) a la grilla de alta resolución WRF (`70×35`, ~3 km) para `RH` (%), `T` (K), `U` (m/s) y `V` (m/s). El ensamble combina dos familias convolucionales complementarias tomando los *top-2 checkpoints* por semilla con ponderación final **`0.40 * base + 0.60 * phys_skip`**, prediciendo anomalías respecto a la climatología horaria y aplicando recorte físico de `RH` en `[0.0, 100.0]`:

- **`base` (`BaseNet`, peso `0.40`):** CNN entrenada con pérdida `mse_loss` que utiliza las 4 variables GFS en 3 tiempos (`12` canales), codificación cíclica de la hora UTC (`sin`/`cos`), proyección espacial mediante `grid_sample` hacia `70×35`, el relieve normalizado (`dem1`) y un parámetro estático aprendido.
- **`phys_skip` (`PhysSkipNet`, peso `0.60`):** CNN entrenada con pérdida métrica que incorpora, además de la secuencia GFS y la codificación horaria, diferencias temporales (`t - (t-1)` y `t - (t-2)`), una conexión *skip* del campo GFS actual interpolado a la grilla fina y 5 canales espaciales (`dem5`: elevación normalizada, gradientes topográficos `dy`/`dx` y coordenadas normalizadas `LAT`/`LON`). Validamos mediante corte temporal estricto para evitar fuga de datos entre periodos consecutivos.

| | |
|---|---|
| Arquitectura | Ensamble CNN dual (`0.40 * BaseNet [dem1, MSE] + 0.60 * PhysSkipNet [dem5, gradiente temporal, skip físico, Metric Loss]`, 60 checkpoints) |
| Parámetros / tamaño de los pesos | 60 checkpoints (`.pt`) + `artefactos.npz` (~34.1 MB comprimidos en `models/`) |
| Score en el leaderboard público | `0.44947` (`submission12.csv`) |
| Score en tu validación local | `0.3573` (corte temporal) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | ~1–3 s en GPU T4 / ~8–15 s en CPU local |

## 2. ¿Para quién es y qué problema le resuelve?

Nuestro usuario concreto son los **pequeños y medianos agricultores altoandinos, asociaciones de productores y comités agrarios** de la Cordillera Blanca cuyos cultivos (papa, quinua, maíz amiláceo y pastos) están expuestos a heladas radiativas nocturnas y de madrugada.

Hoy en día, sin información meteorológica localizada, el agricultor depende únicamente de pronósticos regionales gruesos (~27 km) o de la observación empírica de la tarde anterior, por lo que suele enterarse del descenso térmico cuando la helada ya dañó el cultivo o incurre en gastos innecesarios aplicando medidas de protección en noches sin riesgo real. Con **PapitaSz**, el agricultor o técnico agrario dispone de mapas de alta resolución (~3 km) que distinguen valles, quebradas y laderas, permitiéndole decidir con anticipación en qué parcelas y horas activar medidas preventivas (riego previo, cobertura, manejo de humo o cosecha adelantada).

## 3. ¿Cuál es la propuesta de valor del producto?

**PapitaSz** convierte pronósticos globales gratuitos de baja resolución (~27 km) en alertas tempranas de heladas agrícolas a ~3 km (`70×35`) en la Cordillera Blanca, ayudando a reducir pérdidas de cosecha por heladas inesperadas y a focalizar los recursos de protección únicamente en las zonas y ventanas horarias de riesgo real.

## 4. ¿Por qué tu producto es diferente a algo usual?

A diferencia de una aplicación de clima convencional—que entrega un único valor promedio para toda una provincia o distrito a ~27 km de resolución e ignora el microclima del relieve andino—, **PapitaSz** modela explícitamente la topografía (`dem5` con elevación y pendientes `dy`/`dx`), la ubicación geográfica (`LAT`/`LON`) y la evolución horaria reciente de temperatura, humedad y viento mediante un ensamble validado tanto en corte temporal como en Kaggle. Además, funciona de forma *standalone* cargando únicamente los pesos y `artefactos.npz`, sin requerir infraestructura pesada ni archivos de entrenamiento.

## 5. ¿Cómo usa el producto la salida de tu modelo?

El flujo de punta a punta parte de la descarga o lectura de las variables GFS (`RH`, `T`, `U`, `V` en grilla `17×13`, usando caché local de 1 a 6 horas cuando se consulta Open-Meteo), las cuales se organizan en ventanas de 3 pasos horarios (`[t-2, t-1, t]`). Luego, `PapitaEnsembleForecaster` normaliza las entradas con los parámetros de `artefactos.npz`, ejecuta los 60 modelos de `BaseNet` y `PhysSkipNet`, reconstruye cada variable sumando la climatología horaria y la anomalía escalada, pondera ambas familias (`0.40 / 0.60`) y recorta `RH` entre `0` y `100 %`.

Con los mapas resultantes de `70×35` (~3 km), el producto evalúa las celdas y horas críticas donde convergen descensos marcados de temperatura (`T`), condiciones de humedad relativa (`RH`) y baja velocidad de viento (`U`, `V`) propicias para heladas agrícolas, traduciendo la salida numérica en mapas de riesgo y alertas preventivas claras para campo.

## 6. Limitaciones y próximos pasos

- **Limitaciones:** El modelo hereda la incertidumbre del pronóstico sinóptico GFS de entrada en eventos atmosféricos extremos poco frecuentes y, al trabajar sobre una grilla de ~3 km, aún puede subestimar efectos hiperlocales en microquebradas muy estrechas o variaciones ligadas al tipo de suelo y cobertura vegetal específica de cada parcela.
- **Próximos pasos:** Con más tiempo incorporaríamos calibración agronómica por piso altitudinal y tipo de cultivo (ajustando umbrales de daño según etapa fenológica), integración de alertas automatizadas vía WhatsApp o SMS en español y quechua para comunidades rurales, y asimilación continua con estaciones meteorológicas locales de SENAMHI para reducir sesgos en tiempo real.
