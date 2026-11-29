# LaLiga Analytics — V5 | Sports editorial

Parche incremental para V4. No modifica los modelos, los CSV, las imágenes ya descargadas, la configuración, la navegación ni los ficheros de simulación. Haz copia de los archivos de interfaz que hayas personalizado. Detén Streamlit, extrae el ZIP en la raíz de tu proyecto y acepta reemplazar los archivos incluidos. Ejecuta `python -m streamlit run app.py` en el entorno virtual existente. No requiere dependencias adicionales ni volver a descargar imágenes.

## Cambios
- Inicio: protagonistas con fotos, clasificación compacta de los diez primeros (enlace a la tabla completa) y distribución circular de resultados.
- Clasificación: forma de los cinco últimos partidos según la fuente, V/E/D, manteniendo el resto de métricas.
- Equipos: ficha editorial personalizada, escudo grande, forma, gráficos en paralelo, últimos cinco encuentros y goleadores del equipo.
- Jugadores: pestañas ranking/ficha, tres protagonistas según el filtro, foto grande y estadísticas por 90 minutos; no inventa posiciones ni imágenes.
- Predicciones: selector plegado por defecto, mayor espacio para los marcadores, contexto deportivo con valores reales de features, protagonistas y SHAP bajo demanda conservado. El contexto no es una atribución causal; xG no se utiliza en el Ensemble.
- Proyección: tarjetas con escudos y probabilidades destacadas, tabla con más filas visibles.
- Monte Carlo: separadores y etiquetas superiores de posiciones, altura ajustada.
- Modelos: comparación frente al baseline, etiquetas de la matriz de confusión en español y tabla de test más compacta.
- Estilo común: jerarquía tipográfica, tarjetas con color de club, animaciones suaves (respeta reduced motion), logo y campaña de V4 preservados.

## Pruebas y límites
Sintaxis de los Python del parche comprobada. Se ejecutó la lógica de Inicio, Equipos y Jugadores con los CSV brutos disponibles adaptados al esquema, y la de Predicciones, Proyección y Monte Carlo con datos sintéticos, utilizando un sustituto de Streamlit para comprobar los gráficos de Plotly y la lógica, no la representación web. Modelos: comprobación sintáctica, sin ejecución integral. No se ha abierto el dashboard real en un navegador ni se ha probado SHAP bajo demanda con los módulos locales. Histórico mantiene su implementación actual y recibe solo los estilos compartidos. Las fotos y escudos se leen de assets existentes; no se incluyen recursos gráficos nuevos. Mantén la indicación de proyecto independiente y verifica los permisos de marca e imágenes antes de publicar.
