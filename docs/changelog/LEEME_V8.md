# LaLiga Analytics — V8

Parche incremental para la V7, que debe estar instalada previamente.

1. Detén Streamlit (Ctrl+C) y guarda una copia de los archivos que vas a sustituir.
2. Extrae este ZIP en la raíz de Laliga_Analytics, conservando las rutas.
3. Ejecuta `python -m streamlit run app.py` en el entorno virtual habitual.

No se incluyen ni modifican datos, fotografías, escudos, modelos, predicciones o simulaciones.
No se requiere instalar dependencias nuevas. Las fichas de jugadores existentes se conservan; no se introducen tarjetas de videojuego.

## Cambios
- Portada: indicadores editoriales con escudos, favorito al título, riesgo de descenso y encuentro destacado según los archivos de predicción y simulación agrupada. Solo aparece el bloque predictivo si los cortes, calendario, recuentos y orden temporal de escritura coinciden. El resto de la portada sigue disponible sin esos archivos.
- Clasificación: evolución de posición, selección de clubes, reproducción, pausa y deslizador. Se usan fechas reales y semanas, no jornadas oficiales (el CSV no contiene ese campo). Desempate descriptivo por puntos, diferencia de goles, goles a favor e identificador. Los equipos con cero partidos también figuran; los empates iniciales pueden ser arbitrarios. Los gráficos no modifican la clasificación oficial mostrada en la tabla. El gráfico de ataque/defensa permite mostrar u ocultar los escudos locales.
- Proyección: escudos y colores de club en los gráficos de barras; si falta un archivo de imagen, se conserva el nombre y la barra.
- Estilo compartido: superficies, espaciado y transiciones discretas; preferencias de movimiento reducido en CSS. La animación de clasificación solo se reproduce por acción del usuario.

## Verificación
Sintaxis de los módulos cambiados; pruebas de lógica con fixtures y clasificación brutos disponibles, reconciliando puntos y partidos de los 20 equipos, serialización Plotly de ambos modos de animación, prueba de portada/proyección con CSV predictivos sintéticos y una imagen de prueba. Streamlit no está instalado en el entorno de verificación, por lo que las páginas se probaron con un sustituto de sus llamadas; no se ha verificado el renderizado ni la interacción en un navegador real. Revisar especialmente reproducción/pausa, etiquetas, tamaño de escudos y el bloque de portada en la instalación local.
