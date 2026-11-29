# Recursos visuales

Las imágenes no forman parte de este paquete. Utiliza únicamente archivos o URLs para los que dispongas de derechos de uso y conserva las atribuciones correspondientes.

- `clubs/83.png`: FC Barcelona.
- `clubs/3468.png`: Real Madrid.
- `players/160258.png`: Raphinha.
- `players/96611.png`: Kylian Mbappé.

Se admiten PNG, WEBP, JPG y JPEG. El número es el identificador de Sportmonks del CSV, no el nombre del archivo original. `inventario_imagenes.csv` contiene los IDs de tu captura de datos (20 clubes y 494 jugadores). Cuando falte una imagen, se mostrarán iniciales en las fichas y la celda vacía en las tablas.

Si dispones de URLs directas autorizadas (por ejemplo, el campo `image_path` de tu proveedor), crea `assets/image_sources.csv` con encabezado `kind,id,url`; valores de kind: `clubs` o `players`. Introduce las URLs reales y ejecuta `python descargar_recursos.py`. El script valida y guarda las imágenes en PNG. No necesita token para URLs públicas autorizadas y no inventa enlaces.

No publiques escudos o retratos sin comprobar su licencia o permiso. Para GitHub, excluye `assets/clubs/` y `assets/players/` si aún no has comprobado derechos. Conserva este archivo y el inventario.
