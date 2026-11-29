# Adaptación pública de la V9

Sustituye exclusivamente `src/public_openfootball.py` en el proyecto `Laliga_Analytics`. El `app.py` actual ya llama a `render()` si no encuentra `data/processed/matches_current.csv`; no debe modificarse. Si los CSV locales están disponibles, se conserva íntegramente la V9 original.

La variante pública reutiliza los componentes de diseño y CSS de la V9 y ofrece ocho páginas accesibles mediante navegación superior. No copia los CSV locales ni las imágenes de Sportmonks. No incluye predicciones interactivas, xG, rankings de jugadores ni Monte Carlo interactivo de la V9. Modelos y Backtesting visualizan exclusivamente las métricas agregadas publicadas en el README del proyecto original, claramente etiquetadas.

## Fuentes

- Calendario y marcadores: https://github.com/openfootball/football.json (dedicación al dominio público declarada por el proyecto).
- Cinco empates 0–0 en formato antiguo verificados en la edición textual: https://github.com/openfootball/espana/blob/master/2026-27/1-liga.txt (CC0). Otros marcadores ambiguos se omiten.
- Corte comprobado: 20/09/2026. 69 marcadores verificables de 380 encuentros. La fuente puede cambiar; la aplicación calcula el corte y cobertura al cargar. La clasificación es parcial y el desempate es provisional.
- Histórico 2019/20–2025/26: solo resultados inequívocos; se indica la cobertura de cada temporada.
- Raphinha.jpg: Rccousins, CC BY-SA 4.0, https://commons.wikimedia.org/wiki/File:Raphinha.jpg
- Lamine Yamal Argentina v Spain 19 July 2026-214.jpg: Bryan Berlin / WikiPortraits, CC BY-SA 4.0, https://commons.wikimedia.org/wiki/File:Lamine_Yamal_Argentina_v_Spain_19_July_2026-214.jpg
- Kylian Mbappe France v Norway 26 June 26-041.jpg: Bryan Berlin / WikiPortraits, CC BY-SA 4.0, https://commons.wikimedia.org/wiki/File:Kylian_Mbappe_France_v_Norway_26_June_26-041.jpg
- Licencia de las fotografías: https://creativecommons.org/licenses/by-sa/4.0/. Se muestran sin modificación editorial, en tamaños de visualización reducidos. No se incluyen los archivos binarios. Los créditos están visibles junto a cada foto. Otros derechos, como imagen y marcas, pueden seguir siendo aplicables; uso editorial independiente, sin sugerir afiliación o patrocinio.

## Validación

Se verificó la sintaxis y se ejecutaron las ocho funciones de página y la navegación con una interfaz de prueba, los componentes visuales originales y datos de prueba (no distribuidos). Se comprobaron invariantes de clasificación y serialización de seis gráficos. El contenido y cobertura de OpenFootball se verificaron por separado; no se ha probado la ejecución real de Streamlit Cloud ni la carga de las imágenes en su navegador. No se modifica GitHub automáticamente.
