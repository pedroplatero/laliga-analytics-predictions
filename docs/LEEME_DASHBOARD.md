# LaLiga Analytics — Dashboard v2

Copia el contenido de este paquete sobre la raíz de tu proyecto, conservando tus carpetas y archivos existentes. Solo se sustituye `app.py` (y el tema de Streamlit si ya existía). No incluye ni modifica tus CSV, main.py, ETL o notebook.

1. Guarda una copia de tu app.py actual.
2. Activa .venv y ejecuta `python -m pip install "streamlit>=1.56" "plotly>=6.0" pillow`.
3. Ejecuta `python -m streamlit run app.py` desde la raíz.
4. Si el tema se ve oscuro, detén y reinicia el servidor y selecciona el tema de la aplicación en Settings.

Páginas disponibles: vista general, clasificación, equipos y jugadores. Histórico, predicciones y simulación quedan pendientes.

La selección de clubes usa una cuadrícula con botones debajo de los escudos (o iniciales provisionales). Las fichas y tablas cargan imágenes locales; consulta assets/LEEME_IMAGENES.md. Las paletas son propuestas gráficas inspiradas en los clubes, no una reproducción exacta de sus manuales de marca. El encabezado usa Impact / Arial Narrow si está disponible, sin copiar fuentes oficiales.

Las animaciones CSS son de entrada y hover; las transiciones Plotly se solicitan al gráfico pero no se garantiza interpolación al cambiar filtros en Streamlit. Proyecto independiente, no afiliado a LaLiga.
