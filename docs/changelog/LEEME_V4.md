# LaLiga Analytics — actualización visual V4

Parche incremental para el proyecto V3. No contiene ni sustituye datos procesados, modelos, configuración de entrenamiento, simulaciones ni las páginas históricas. Antes de extraerlo, guarda una copia de los archivos de interfaz si has editado alguno.

## Instalación (PowerShell en la raíz del proyecto, con .venv activado)

1. Detén Streamlit con Ctrl+C. Extrae el ZIP en la raíz de Laliga_Analytics, aceptando sustituir los archivos de interfaz incluidos.
2. Si falta Pillow: `python -m pip install pillow requests`.
3. Descarga primero los 20 escudos: `python descargar_imagenes_laliga.py`.
4. Después descarga las fotos: `python descargar_imagenes_laliga.py --players`. Alternativamente `python descargar_imagenes_laliga.py --all` descarga ambos tipos. Reutiliza imágenes locales existentes. Los IDs se leen de los CSV de temporada procesados o, si no están, de los datos brutos o el inventario existente. El informe `assets/image_download_report.csv` registra los resultados de la última ejecución; algunas fotos pueden faltar o ser siluetas del proveedor.
5. Inicia `python -m streamlit run app.py` y revisa el menú Recursos gráficos. Si la descarga falla, puedes importar imágenes autorizadas con el descargador anterior `descargar_recursos.py` o colocar manualmente los PNG con su ID numérico en assets/clubs o assets/players.

El patrón CDN se deduce de las rutas `image_path` documentadas por Sportmonks y se comprobaron visualmente las URLs de los escudos FC Barcelona (83) y Real Madrid (3468). No se garantiza el resto de URLs o su acceso. No se han descargado los 20 escudos ni las fotos en este entorno (sin red directa). El script verifica tipo y validez de la imagen, pero no puede verificar automáticamente la identidad de cada jugador o distinguir todas las siluetas. Revisa los recursos y sus permisos antes de publicarlos. No incluye credenciales. Referencias: https://docs.sportmonks.com/v3/endpoints-and-entities/entities/team-player-squad-coach-and-referee y https://www.sportmonks.com/soccer-api/.

## Cambios
- Logotipo y fotografía de campaña procedentes de las imágenes compartidas por el usuario, con recorte para encajar en la interfaz; no son imágenes generadas. Mantén la indicación de proyecto independiente y sustituye los recursos de marca si no tienes autorización para su uso público.
- Cabecera editorial para Inicio y Predicciones; marca común en el resto de páginas; barra lateral con identidad visual; tarjetas y estilos compartidos.
- Selector de equipos compacto de 10 columnas y dos filas en pantalla de escritorio, usando el escudo local y un botón con el nombre debajo. En pantallas pequeñas puede requerir más ajuste.
- Predicciones: marcador modal y probabilidades en un bloque compacto, colores de equipos, matriz de resultados y marcadores, tarjetas de máximos goleadores de los dos clubes, SHAP bajo demanda. Los jugadores se extraen de players_clean.csv; no son alineaciones previstas, y el xG es descriptivo, no una variable del modelo.
- Proyección: etiquetas de métricas de campeonato y descenso más claras.
- Modelos: gráfico de puntos para distinguir diferencias pequeñas en Log Loss y las demás métricas.
- Se conservan las comprobaciones de fecha de corte y de correspondencia entre simulaciones/predicciones de V3.

## Comprobaciones y límites
Se ha comprobado la sintaxis Python de todos los archivos modificados y la descarga, guardado y reutilización de imágenes con una respuesta sintética. No se ha ejecutado Streamlit con tus CSV procesados reales ni se ha probado visualmente el parche en tu navegador. No se han modificado los modelos ni reentrenado algoritmos. Esta versión se aproxima a la maqueta de referencia, no es una reproducción exacta. La maqueta no es fuente de estadísticas.
