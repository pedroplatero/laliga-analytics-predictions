# LaLiga Analytics & Predictions 2026/27

**Inteligencia deportiva · Ingeniería de datos · Machine Learning · Predicción probabilística**

[English](README.md) | [Español](README.es.md)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B44?logo=streamlit&logoColor=white) ![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)

Proyecto independiente de análisis futbolístico de extremo a extremo que combina datos históricos, estimación de probabilidades prepartido, simulación de temporadas y un dashboard interactivo. Su objetivo es cuantificar la incertidumbre de los resultados y la clasificación final, en lugar de producir predicciones deterministas.

Proyecto independiente de portfolio desarrollado en el contexto de un máster en Big Data, Data Science y Business Analytics. La V9 original contiene diez secciones interactivas en español. La aplicación está desplegada en Streamlit Community Cloud y el pipeline de actualización controlada se ha validado en Windows y Linux (GitHub Actions).

**[Dashboard interactivo V9](https://laliga-analytics-v9.streamlit.app/)** · [Código público](https://github.com/pedroplatero/laliga-analytics-predictions)

> **Fecha de corte: 2 de diciembre de 2026.** Se trata de una fotografía fija de la temporada, no de datos en directo. Las predicciones están condicionadas a la información disponible en ese corte. Las futuras actualizaciones serán manuales, al finalizar una jornada y cuando se disponga de datos compatibles y autorizados. El acceso público a la aplicación queda sujeto a la revisión de los derechos de terceros pendientes.

## Resultados destacados

| Indicador | Resultado |
|---|---:|
| Partidos con resultado procesados (corte: 02/12/2026) | 4.649 |
| Partidos históricos de Primera disponibles para entrenar en producción | 2.660 |
| Variables prepartido generadas / unión de variables del Ensemble final | 65 / 45 |
| Accuracy / Log Loss en test final | 51,84% / 0,97133 |
| Accuracy / Log Loss retrospectivos secuenciales 2026/27 (141 partidos) | 54,61% / 0,95848 |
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

La interfaz utiliza Streamlit y Plotly, con una identidad editorial roja y blanca, colores propios de los clubes y recursos gráficos. La V9 está desplegada de forma independiente del repositorio público de código. El repositorio de despliegue es privado; esta condición no concede por sí misma derechos de uso o redistribución de datos ni imágenes de terceros.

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

- **[xGTables](https://www.xgtables.io/):** calendario, estadísticas de jugadores y clasificación de la temporada actual. El 2 de diciembre de 2026 se recibió autorización para el proyecto gratuito y no comercial de portfolio descrito, con atribución a xGTables y Sportmonks. Esta autorización no constituye una licencia general de redistribución ni garantiza la continuidad del acceso a los CSV.
- **[Football-Data.co.uk](https://www.football-data.co.uk/):** datos de encuentros actuales e históricos, incluidas cuatro temporadas completas de Segunda.
- **Dataset histórico (`matches_laliga.csv`):** registros de Primera y estadísticas avanzadas integrados con Football-Data. Queda por confirmar su procedencia original y los permisos de redistribución.
- **[Sportmonks](https://www.sportmonks.com/):** proveedor de datos acreditado junto con xGTables; identificadores y recursos gráficos utilizados en la interfaz. No se presupone permiso para redistribuir imágenes.

El corte revisado incluye 2.660 partidos históricos de Primera (2019/20–2025/26), 1.848 de Segunda (2022/23–2025/26), 141 partidos disputados de la temporada actual y 239 pendientes. La fecha de corte de resultados es el **2 de diciembre de 2026**, correspondiente a la actualización correcta de datos del 3 de diciembre de 2026. Son resultados registrados del proyecto, no datos en directo.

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
| 2026/27, 141 partidos jugados | Ensemble | 54,61% | 0,95848 | 0,56599 |
| 2026/27, 141 partidos jugados | Baseline frecuencias | 41,13% | 1,08650 | 0,65877 |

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

Rutas principales de la implementación completa (no todos los datos y recursos locales forman parte del repositorio público):

```text
├── app.py                       # Navegacion Streamlit
├── main.py                      # Entrada ETL del proyecto operativo
├── actualizar_laliga.py          # Orquestacion de actualizacion controlada
├── requirements.txt             # Dependencias directas con versiones fijadas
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

Tecnologías principales: Python 3.15, pandas, NumPy, SciPy, scikit-learn, XGBoost, Streamlit y Plotly. Las versiones de las dependencias directas están registradas en `requirements.txt`. El pipeline completo superó una prueba de integración sin descargas ni publicación en Windows y GitHub Actions (Linux); la reproducibilidad de las dependencias transitivas no está garantizada.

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

### Actualización manual por jornada

La tarea programada de Windows y el workflow diario de GitHub Actions están desactivados. Las solicitudes automatizadas a los CSV de xGTables devolvieron HTTP 404 durante la ejecución en la nube del 5 de diciembre de 2026. Se conserva el corte desplegado hasta disponer de nuevos datasets compatibles y autorizados.

1. Obtener los CSV compatibles y autorizados al finalizar una jornada y colocarlos en las rutas previstas de `data/raw/`. Respetar las condiciones de acceso y descarga de cada proveedor.
2. Cerrar Streamlit y ejecutar el pipeline controlado (50.000 simulaciones agrupadas, sin descargas por red):

```powershell
python actualizar_laliga.py --sin-descarga
```

3. Comprobar `logs/actualizacion/ultima_correcta.json`: estado `success`, fecha real `snapshot_date` y número de partidos disputados. Sin nuevos datos de entrada, este comando solo recalcula el corte existente.
4. Trasladar únicamente los resultados validados y autorizados al repositorio privado de despliegue y comprobar el corte mostrado por Streamlit. No publicar datos brutos ni credenciales en el repositorio público de código.

Los fallos de validación detienen la publicación; los fallos del sistema de archivos o del registro posterior pueden requerir recuperación manual. Los registros y respaldos están en `logs/actualizacion/`. La sincronización de OneDrive puede causar bloqueos; se recomienda trabajar fuera de carpetas sincronizadas.

Para reproducir la evaluación histórica sin sustituir las predicciones de producción:

```powershell
python -m src.backtesting --seasons 2024/25 2025/26 --cuts 10 20 30 --simulations 50000
```

## Limitaciones y trabajo futuro

- Las previsiones están condicionadas al estado fijo de los clubes, la calidad de datos y el modelo; la precisión Monte Carlo no representa toda la incertidumbre del modelo.
- No se modelan explícitamente lesiones, alineaciones, fichajes ni información táctica. Los días de descanso se refieren a encuentros ligueros, no a todas las competiciones.
- Los desfases entre proveedores y aplazamientos pueden impedir una actualización segura. El motor actual exige partidos disputados y pendientes y un corte de fechas estrictamente ordenado.
- Más temporadas fuera de muestra, simulación dinámica de fuerza y baselines probabilísticos reforzarían la evaluación.
- La producción está ligada a la temporada 2026/27 y al corte del 2 de diciembre de 2026. Siguen pendientes el acceso autorizado a datos nuevos, el bloqueo completo de dependencias, la procedencia del dataset histórico y los derechos de terceros restantes.

## Atribución y uso

Proyecto independiente con finalidad educativa y de portfolio. No está afiliado ni respaldado por LaLiga, EA Sports, clubes o proveedores. Los datasets, logotipos, escudos y fotografías de terceros están sujetos a sus respectivos derechos y condiciones. El acceso local o la descarga correcta no implican permiso de redistribución. Todavía no se ha seleccionado una licencia de código para el conjunto del proyecto. La autorización de xGTables se limita al uso no comercial de portfolio descrito y no cubre automáticamente otros proveedores o recursos gráficos de terceros. Deben revisarse los permisos restantes antes de habilitar el acceso público sin restricciones.
