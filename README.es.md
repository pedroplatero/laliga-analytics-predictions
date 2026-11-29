# LaLiga Analytics & Predictions 2026/27

**Inteligencia deportiva · Ingeniería de datos · Machine Learning · Predicción probabilística**

[English](README.md) | [Español](README.es.md)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B44?logo=streamlit&logoColor=white) ![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)

Proyecto independiente de análisis futbolístico de extremo a extremo que combina datos históricos, estimación de probabilidades prepartido, simulación de temporadas y un dashboard interactivo. Su objetivo es cuantificar la incertidumbre de los resultados y la clasificación final, en lugar de producir predicciones deterministas.

La versión local V9 contiene diez secciones y dispone de un pipeline de actualización validado en Windows. La interfaz está en español. El alojamiento público y la revisión de permisos de redistribución están pendientes.

## Resultados destacados

| Indicador | Resultado |
|---|---:|
| Partidos con resultado procesados (corte revisado: 28/11/2026) | 4.642 |
| Partidos históricos de Primera disponibles para entrenar en producción | 2.660 |
| Variables prepartido generadas / unión de variables del Ensemble final | 65 / 45 |
| Accuracy / Log Loss en test final | 51,84% / 0,97133 |
| Temporadas simuladas por actualización de producción | 50.000 |
| Simulaciones en backtesting histórico | 300.000 |
| Reducción del MAE medio de puntos finales frente al baseline PPG en seis escenarios | 24,82% |

## Dashboard

| Sección | Funcionalidad |
|---|---|
| Vista general | Resumen de temporada, líderes y encuentros destacados |
| Clasificación | Tabla y evolución animada de posiciones por fecha |
| Equipos | Fichas, forma reciente y comparación de clubes |
| Jugadores | Estadísticas individuales y comparador de futbolistas |
| Histórico | Rendimiento por temporada y análisis de ascensos |
| Predicciones | Probabilidades 1X2, marcadores y explicaciones SHAP agrupadas |
| Proyección | Clasificación final y probabilidades de campeón, Top 4 y descenso |
| Monte Carlo | Distribuciones de posiciones y puntos, estabilidad de simulación |
| Modelos | Validación, test, calibración e interpretabilidad |
| Backtesting | Evaluación histórica, resultados reales frente a previstos e incertidumbre |

La interfaz utiliza Streamlit y Plotly, con una identidad editorial roja y blanca, colores propios de los clubes y recursos gráficos locales. Las capturas y una demo pública se añadirán tras revisar los derechos de publicación correspondientes.

## Arquitectura

```mermaid
flowchart TD
    A[Fuentes CSV originales] --> B[ETL y validacion de datos]
    B --> C[Partidos historicos y actuales]
    C --> D[Feature Engineering temporal y Elo ajustado]
    D --> E[Seleccion de modelos y evaluacion temporal]
    E --> F[Configuracion de modelos congelada]
    D --> G[Predicciones de temporada actual]
    F --> G
    G --> H[Distribuciones de marcadores]
    H --> I[Simulacion Monte Carlo]
    D --> J[Backtesting historico]
    F --> J
    I --> K[Dashboard Streamlit]
    J --> K
    E --> K
```

El pipeline ejecuta las etapas sobre una copia aislada de los datos, realiza validaciones y conserva un respaldo antes de publicar los datasets nuevos. Los resultados del backtesting se mantienen separados de las predicciones de producción.

## Fuentes de datos y alcance

- **xGTables:** calendario, estadísticas de jugadores y clasificación de la temporada actual.
- **Football-Data.co.uk:** datos de encuentros actuales e históricos, incluidas cuatro temporadas completas de Segunda.
- **Dataset histórico (`matches_laliga.csv`):** registros de Primera y estadísticas avanzadas integrados con Football-Data. Queda por confirmar su procedencia original y los permisos de redistribución.
- **Sportmonks:** identificadores y recursos gráficos utilizados localmente; no se presupone permiso para redistribuir imágenes.

El corte revisado incluye 2.660 partidos históricos de Primera (2019/20–2025/26), 1.848 de Segunda (2022/23–2025/26), 134 partidos disputados de la temporada actual y 246 pendientes. La fecha de corte de resultados es el **28 de noviembre de 2026**, correspondiente a la actualización correcta del 29 de noviembre de 2026. Son resultados registrados del proyecto, no datos en directo.

El ETL normaliza identificadores, concilia marcadores coincidentes, separa encuentros jugados y pendientes, valida claves primarias y foráneas y reconstruye la clasificación. Las estadísticas avanzadas ausentes se conservan como valores nulos. Los proveedores pueden presentar desfases de actualización.

## Metodología predictiva

### Feature Engineering

Las estadísticas predictivas se construyen a partir de encuentros previos: ventanas de 3, 5 y 10 partidos, medias de temporada y por condición local/visitante, tiros y tiros a puerta, número de partidos previos, días de descanso del calendario liguero y ratings Elo. El Elo ajustado utiliza el rendimiento previo en Segunda para inicializar o ajustar a los ascendidos. Este ajuste es heurístico, no un efecto causal aprendido. Las variables retardadas de xG se evaluaron, pero se excluyeron del modelo final tras el estudio de ablación por no aportar una mejora robusta y tener cobertura histórica incompleta.

### Validación temporal

| Etapa | Temporadas | Partidos |
|---|---|---:|
| Entrenamiento inicial | 2019/20–2023/24 | 1.900 |
| Validación | 2024/25 | 380 |
| Test final | 2025/26 | 380 |
| Reentrenamiento para test final | 2019/20–2024/25 | 2.280 |
| Reentrenamiento para producción 2026/27 | 2019/20–2025/26 | 2.660 |

Se emplea validación cruzada con ventanas expansivas para seleccionar modelos. Las predicciones de validación y test utilizan únicamente partidos previos al construir las variables prepartido. La temporada de test no se utilizó para optimizar hiperparámetros, aunque se había inspeccionado durante el análisis exploratorio; por ello no constituye un test externo completamente ciego.

### Ensemble final

| Modelo | Peso | Variables |
|---|---:|---:|
| Regresión de goles Poisson (Elo ajustado) | 25% | 17 |
| Regresión logística multinomial | 25% | 17 |
| Clasificador XGBoost | 50% | 45 |
| Random Forest (evaluado, excluido) | 0% | — |

Para cada resultado $k$ (local, empate, visitante), la probabilidad final es

$$p_k = 0.25p_{k,\mathrm{Poisson}}+0.25p_{k,\mathrm{Logistica}}+0.50p_{k,\mathrm{XGB}}.$$

Se evaluó la calibración mediante temperature scaling; se conservaron las probabilidades originales (T = 1) porque la mejora en validación no alcanzó el umbral práctico predefinido. La interpretabilidad utiliza valores de Shapley agrupados e importancia por permutación; no son explicaciones causales.

### Marcadores y simulación de temporadas

La distribución de marcadores Poisson independiente se repondera dentro de cada resultado 1X2 para que sus probabilidades agregadas coincidan con el Ensemble. Se muestrean estas distribuciones para cada encuentro pendiente. Cada proyección de producción agrupa cinco lotes de 10.000 temporadas simuladas, obteniendo puntos esperados, distribuciones de posiciones, intervalos P05–P95 y probabilidades de eventos.

La fuerza y forma de los equipos permanecen congeladas en la fecha de corte; los días de descanso del calendario varían entre futuros encuentros. Los resultados simulados no se incorporan recursivamente al Elo. El desempate aproxima las reglas de la competición; Top 4/6/7 son eventos de clasificación, no plazas UEFA garantizadas.

## Evaluación de partidos

| Evaluación | Modelo | Accuracy | Log Loss | Brier multiclase |
|---|---|---:|---:|---:|
| Validación 2024/25 | Ensemble | 54,47% | 0,97144 | 0,57670 |
| Test 2025/26 | Ensemble | 51,84% | 0,97133 | 0,57596 |
| Test 2025/26 | Baseline frecuencias | 48,95% | 1,05040 | 0,63285 |
| 2026/27, 134 partidos jugados | Ensemble | 54,48% | 0,96416 | 0,56963 |
| 2026/27, 134 partidos jugados | Baseline frecuencias | 42,54% | 1,07975 | 0,65394 |

Cuanto menores sean Log Loss y Brier Score, mejor. El Brier multiclase suma los errores cuadráticos de probabilidad de los tres resultados antes de promediar partidos. El Ensemble mejora el Log Loss de test frente a las frecuencias históricas, aunque los empates siguen siendo difíciles de acertar como clase más probable. Las métricas de temporada actual corresponden a una evaluación retrospectiva secuencial al corte revisado, no a predicciones en directo archivadas independientemente.

## Backtesting de temporadas

Se reconstruyen dos temporadas históricas en tres cortes por fecha cercanos a las jornadas 10, 20 y 30. El entrenamiento se restringe a las temporadas anteriores a la evaluada y se ejecutan 50.000 simulaciones por corte. Los resultados de 2024/25 son exploratorios porque esa temporada participó en la selección del modelo. Los de 2025/26 son la evaluación retrospectiva principal.

| Temporada | Corte | MAE puntos Ensemble | MAE baseline PPG | MAE posiciones Ensemble | Cobertura P05–P95 |
|---|---|---:|---:|---:|---:|
| 2024/25 | J10 | 5,37 | 7,17 | 1,90 | 90% |
| 2024/25 | J20 | 6,48 | 7,69 | 3,20 | 65% |
| 2024/25 | J30 | 3,34 | 3,10 | 0,90 | 85% |
| 2025/26 | J10 | 4,30 | 8,46 | 2,50 | 95% |
| 2025/26 | J20 | 4,20 | 5,69 | 2,90 | 90% |
| 2025/26 | J30 | 3,21 | 3,66 | 2,40 | 85% |
| **Media** | **6 cortes** | **4,48** | **5,96** | **2,30** | **85%** |

El baseline extrapola los puntos por partido a 38 encuentros. El Ensemble reduce el MAE medio de puntos un 24,82% en los seis escenarios y un 34,28% en 2025/26. Supera al baseline en cinco de seis comparaciones de MAE de puntos, pero la mejora media en posiciones es pequeña (2,30 frente a 2,37). La cobertura de intervalos es inferior al 90% nominal; las probabilidades de descenso en 2025/26 empeoran entre cortes. El Brier de eventos todavía no se ha comparado con un baseline probabilístico equivalente.

Los seis escenarios comparten equipos y temporadas y no deben considerarse observaciones independientes. Los calendarios históricos contienen las fechas definitivas, no las que se conocían en cada corte. La clasificación real se reconstruye con el mismo desempate aproximado que la simulación. Estos resultados no demuestran rentabilidad en apuestas ni garantizan rendimiento futuro.

## Estructura del repositorio

Rutas principales de la implementación local (pendiente de auditar el repositorio completo):

```text
├── app.py                       # Navegacion Streamlit
├── main.py                      # Entrada ETL del proyecto operativo
├── actualizar_laliga.py          # Orquestacion de actualizacion controlada
├── actualizar_laliga.cmd         # Lanzador Windows
├── requirements.txt             # Dependencias (pendiente de verificar)
├── .streamlit/                  # Configuracion visual
├── assets/                      # CSS y recursos graficos locales
├── notebooks/                   # Analisis exploratorio
├── pages/                       # 10 paginas del dashboard
├── src/                         # Procesamiento, modelos y auxiliares
│   ├── features.py
│   ├── prediction.py
│   ├── optimization.py
│   ├── ablation.py
│   ├── ensemble.py
│   ├── calibration.py
│   ├── explainability.py
│   ├── final_evaluation.py
│   ├── forecast.py
│   ├── simulation.py
│   ├── simulation_stability.py
│   ├── backtesting.py
│   └── update_status.py
├── data/
│   ├── raw/                     # Datasets originales (locales)
│   ├── processed/               # Variables, configuracion y resultados
│   └── backtesting/             # Evaluacion historica
└── logs/actualizacion/          # Estado, registros y respaldos
```

## Instalación y ejecución local

Tecnologías principales: Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, Streamlit y Plotly. Antes de publicar se registrarán las versiones exactas de Python y dependencias del entorno operativo.

Desde la raíz del proyecto completo, en PowerShell de Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Abre `http://localhost:8501`. Estos comandos presuponen que están disponibles los datasets autorizados, los CSV procesados y la configuración congelada. Un clon público nuevo todavía no es una distribución autónoma y reproducible. Entre las entradas de configuración esenciales están `best_hyperparameters.csv`, `ensemble_selected_weights.csv` y `calibration_selected.csv`, en `data/processed/`. No deben eliminarse sin regenerar o restaurar la configuración seleccionada.

Prueba local sin descargar ni publicar datos:

```powershell
python actualizar_laliga.py --sin-descarga --no-publicar --batches 2 --simulations 1000
```

Actualización completa (50.000 simulaciones agrupadas):

```powershell
python actualizar_laliga.py
```

La tarea del Programador de tareas de Windows está configurada a las 07:00, hora local, con el entorno virtual existente y sesión interactiva iniciada. Requiere que el equipo y la red estén disponibles. El proyecto se encuentra fuera de OneDrive para evitar el bloqueo de archivos observado. Se recomienda cerrar Streamlit durante la publicación manual para evitar lecturas durante el reemplazo de datos. Los fallos de validación detienen la publicación; los fallos del sistema de archivos o del registro posterior pueden requerir recuperación manual. Los registros y respaldos están en `logs/actualizacion/`.

Para reproducir la evaluación histórica sin sustituir las predicciones de producción:

```powershell
python -m src.backtesting --seasons 2024/25 2025/26 --cuts 10 20 30 --simulations 50000
```

## Limitaciones y trabajo futuro

- Las previsiones están condicionadas al estado fijo de los clubes, la calidad de datos y el modelo; la precisión Monte Carlo no representa toda la incertidumbre del modelo.
- No se modelan explícitamente lesiones, alineaciones, fichajes ni información táctica. Los días de descanso se refieren a encuentros ligueros, no a todas las competiciones.
- Los desfases entre proveedores y aplazamientos pueden impedir una actualización segura. El motor actual exige partidos disputados y pendientes y un corte de fechas estrictamente ordenado.
- Más temporadas fuera de muestra, simulación dinámica de fuerza y baselines probabilísticos reforzarían la evaluación.
- La producción está ligada a la temporada 2026/27. El despliegue público, las versiones exactas de dependencias, la procedencia de datos y los derechos de redistribución siguen pendientes.

## Atribución y uso

Proyecto independiente con finalidad educativa y de portfolio. No está afiliado ni respaldado por LaLiga, EA Sports, clubes o proveedores. Los datasets, logotipos, escudos y fotografías de terceros están sujetos a sus respectivos derechos y condiciones. El acceso local o la descarga correcta no implican permiso de redistribución. Todavía no se ha seleccionado una licencia de código para el conjunto del proyecto. Antes de publicar, deben revisarse los permisos de cada fuente y sustituirse u omitirse los recursos restringidos.
