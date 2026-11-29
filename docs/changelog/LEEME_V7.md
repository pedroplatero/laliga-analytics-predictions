# LaLiga Analytics — V7
Parche incremental para V6. Detén Streamlit, haz copia de los archivos afectados y extrae el ZIP en la raíz del proyecto. Ejecuta `python -m streamlit run app.py`.

- Predicciones: corrige `Series.reset_index(names=...)` y permite representar las contribuciones de Shapley ya calculadas.
- Equipos: comparador de clubes, radar de percentiles y tasas por partido. GC y xGA invierten el sentido en el radar.
- Vista general: calendario por fecha de encuentros pendientes en el corte, con escudos locales y enlace a Predicciones.
- Histórico: desglose de ascensos con escudos, colores y variación de puntos por partido.
- CSS: tarjetas y estilos correspondientes; conserva los recursos gráficos de V6.

No cambia datos, imágenes locales, modelos ni simulaciones. No se precisa instalar dependencias adicionales. Validaciones: sintaxis Python, conversión de Series de SHAP con datos sintéticos, tasas y percentiles con standings.csv y agrupación de fechas con fixtures.csv. No se ha ejecutado Streamlit con el proyecto local completo. Los escudos de clubes históricos pueden faltar en el inventario; se utiliza el fallback existente. Las métricas de xG y xPTS del comparador son descriptivas, no entradas del Ensemble. El calendario es una fotografía de datos, no un calendario en directo.
