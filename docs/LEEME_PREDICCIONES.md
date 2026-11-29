# LaLiga Analytics · Dashboard predictivo

Actualización incremental para la versión previa con páginas 01–05. No sustituye el proyecto entero. Conserva tus scripts de ETL, modelos, datos, imágenes, CSS y tema original.

## Instalación

1. Haz copia de `app.py`, `pages/01_inicio.py` y `pages/04_jugadores.py` si los modificaste desde la última versión que compartimos.
2. Extrae el ZIP en la raíz `Laliga_Analytics`, fusionando `src/` y `pages/`. Sustituye solo los tres archivos anteriores si conservas la versión entregada; si personalizaste app.py, añade las cuatro llamadas st.Page al menú existente y la llamada opcional asset_status() en el sidebar.
3. Desde el entorno virtual ejecuta `python -m streamlit run app.py`.
4. Se necesitan los CSV ya creados por forecast, simulation_stability, ensemble, final_evaluation, calibration y explainability. No se incluyen CSV ficticios ni se vuelven a entrenar modelos al abrir el dashboard. La explicación futura sí entrena el modelo de producción bajo demanda, en caché, y comprueba que reproduce las probabilidades del CSV.

## Páginas

- 06 Predicciones: filtro visual por club, partido, escudos, marcador modal, 1X2, puntos esperados, matriz de resultados y Shapley bajo demanda.
- 07 Proyección: tabla de 50.000 simulaciones (o total disponible en metadata), escudos, probabilidades, ficha por equipo.
- 08 Monte Carlo: mapa de calor 20×20, distribución de puntos, percentiles, estabilidad por lote.
- 09 Modelos: comparación de candidatos, test, matriz de confusión, fiabilidad e interpretabilidad.
- 01 y 04: fotos de goleadores en inicio y selección por escudos en jugadores; se mantienen fichas y fotos de jugadores existentes.

## Imágenes

Se utiliza el mismo sistema que en la versión anterior: `assets/clubs/<club_id>.png`, `assets/players/<player_id>.png` (también .webp, .jpg, .jpeg). No se incluyen imágenes nuevas, ni se cambian las que ya tengas. En el menú lateral, «Recursos gráficos» muestra la cobertura del inventario anterior. Si faltan recursos, rellena `assets/image_sources.csv` con URLs directas autorizadas y ejecuta `python descargar_recursos.py`, o guarda los archivos localmente con el identificador correcto. Consulta `assets/LEEME_IMAGENES.md` para los derechos de uso. No se descargan imágenes de terceros sin URLs verificadas. Las fotos y los escudos se muestran al disponer de archivos; de otro modo se muestran iniciales o celdas vacías.

## Actualización del pronóstico

Tras actualizar y limpiar datos con tu pipeline existente, ejecuta `python -m src.features`, `python -m src.forecast` y `python -m src.simulation_stability --batches 5 --simulations 10000 --seed 42` (en ese orden). Las páginas detectan cambios de fecha de corte y de calendario y advierten si los CSV de simulación son anteriores al pronóstico. No es un control criptográfico de versiones. Se muestra siempre el corte de datos. No cambies los modelos a partir del test.

## Límites

El pronóstico es estático y los partidos se simulan de manera independiente. El desempate es aproximado y Top 4/6/7 no garantiza plazas UEFA. Las bandas de Monte Carlo son condicionales al modelo. El análisis SHAP agrupado depende de su fondo de referencia. Los resultados históricos se etiquetan por separado. Sin datos procesados locales ni Streamlit instalado en el entorno de creación no se ha verificado la interfaz en navegador.
