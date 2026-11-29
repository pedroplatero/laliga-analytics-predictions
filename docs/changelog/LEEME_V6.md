# LaLiga Analytics — V6 (parche sobre V5)

1. Detén Streamlit con Ctrl+C. Conserva una copia de los archivos que se reemplazan.
2. Extrae este ZIP en la raíz del proyecto. Mantén los recursos descargados de V4/V5.
3. Ejecuta `python -m streamlit run app.py` desde el entorno virtual.

No cambia modelos, predicciones, datos, simulaciones, app.py ni imágenes locales.

Cambios:
- Predicciones: matriz, marcadores y contexto en una fila; comparación por colores del club; fotos de protagonistas en paralelo. Las variables de entrada no son explicaciones SHAP; se conserva el cálculo bajo demanda.
- Proyección: gráficos independientes para título y descenso antes de la tabla, gráfico completo con clave por indicador y trazas Bar explícitas. Se elimina la transición Plotly para evitar posibles problemas de renderizado, conservando las transiciones CSS. No se ha reproducido el fallo del navegador.
- Monte Carlo: escala de color no lineal con valores reales intactos, etiquetas desde 5% y hover con valores exactos.
- Jugadores: comparador con fotos, radar de percentiles de métricas ofensivas por 90 minutos y gráfico de valores reales. La referencia es toda la liga con datos completos y el mínimo de minutos seleccionado; no se ajusta por posición. El filtro por club no restringe el comparador.

Validación: sintaxis Python y lógica de las páginas mediante un doble de Streamlit, datos brutos disponibles y datos de predicción/simulación sintéticos. No se ha ejecutado Streamlit en navegador ni probado con los CSV procesados locales. Revisa las cuatro páginas tras instalar. No se requieren nuevas dependencias.
