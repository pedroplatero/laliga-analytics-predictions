# LaLiga Analytics — actualización controlada (Fase 10)

Parche compatible con la estructura V8. Añade tres archivos, sin reemplazar la interfaz ni los modelos. Extrae el ZIP en la raíz de tu proyecto, junto a `main.py` y `app.py`.

## Primera prueba (sin red ni publicación)

1. Detén Streamlit con Ctrl+C. Conserva una copia independiente del proyecto.
2. Desde la raíz y con `.venv` activo:

```powershell
python actualizar_laliga.py --sin-descarga --no-publicar --batches 2 --simulations 1000
```

Esta prueba recorre todo el flujo en una copia de `src`, `main.py` y `data`, realiza 2.000 simulaciones agrupadas y descarta los CSV de prueba. No sustituye los resultados V8 de 50.000 simulaciones. Presupone que `python main.py` utiliza los CSV locales y que los módulos construyen las rutas desde la raíz del proyecto (no desde una ruta absoluta externa).

## Actualización real

```powershell
python actualizar_laliga.py
```

Equivalente desde Windows sin activar manualmente el entorno:

```powershell
.\actualizar_laliga.cmd
```

Orden de ejecución en una copia temporal:

1. `python main.py --actualizar` (extracción, limpieza, integración y validaciones).
2. `python -m src.features`.
3. `python -m src.forecast`.
4. `python -m src.simulation --simulations 10000 --seed 42`.
5. `python -m src.simulation_stability --batches 5 --simulations 10000 --seed 42`.
6. Verificación de CSV, coherencia, calendario, clasificación, probabilidades y configuración congelada; publicación de `data/`.

El primer lote de 10.000 se calcula también en la simulación base para mantener actualizados los archivos originales. Las 50.000 agrupadas son las utilizadas en V8. No se repite la búsqueda de hiperparámetros ni se evalúa de nuevo el test. `forecast` reentrena con el histórico y parámetros congelados.

### Registros y recuperación

`logs/actualizacion/` contiene un `.log` por intento, `ultimo_intento.json`, `ultima_correcta.json` (solo tras una publicación correcta) y `backups/<id>/data/` con la versión anterior completa. Los intentos fallidos no sustituyen los datos activos en las etapas normales. Si se interrumpe el equipo durante el intercambio de directorios, consulta el registro y restaura la carpeta `data` desde el respaldo si falta. No borres `ejecucion.lock` sin comprobar que no queda ningún proceso ejecutando el pipeline. No ejecutar dos actualizaciones a la vez ni editar datos mientras corre el pipeline. Los respaldos se conservan; controla el espacio ocupado y elimina manualmente los antiguos cuando ya no los necesites. La publicación consiste en dos renombrados de carpetas, no una transacción de base de datos. Detén Streamlit durante la actualización, especialmente en Windows.

Se exige que los cuatro CSV de `data/raw/actual/` (fixtures, players, standings, SP1) hayan sido reescritos o modificados al descargar. Si el proveedor no responde, los archivos no cambian de firma, desaparecen resultados o la clasificación no coincide con los marcadores, se detiene el flujo. Una fecha parcial con encuentros pendientes el mismo día o anteriores al último resultado conocido también se rechaza por las restricciones del forecast actual. No se inventan resultados para superar esos controles. La fecha de corte no equivale a garantía de frescura del proveedor.

## Indicador opcional en V8

En `app.py`, añade al principio:

```python
from src.update_status import mostrar_estado_actualizacion
```

Dentro de `with st.sidebar:`, inmediatamente después de `asset_status()`, añade (con cuatro espacios):

```python
    mostrar_estado_actualizacion()
```

No se modifica automáticamente `app.py` para conservar tus cambios locales. El indicador lee los JSON al cargar la página; no lanza actualizaciones desde el navegador.

## Programación diaria en Windows (después de validar la actualización real)

Abre Programador de tareas > Crear tarea básica. Usa un desencadenador diario a las 07:00 (hora local). En Iniciar un programa elige `C:\Windows\System32\cmd.exe`. Argumentos: `/c "C:\Users\pedro\OneDrive\Escritorio\Laliga_Analytics\actualizar_laliga.cmd"`. En Iniciar en introduce la raíz de tu proyecto sin comillas. Ajusta la ruta si la cambias. Habilita iniciar lo antes posible tras una ejecución omitida si lo deseas. Configura no iniciar una nueva instancia cuando ya se está ejecutando. Requiere que el ordenador esté disponible, los CSV locales de OneDrive descargados y conexión a internet para actualizar. No se crea ninguna tarea automáticamente con este ZIP. Evita programar en un momento en que estés utilizando Streamlit; si la temporada termina, hay que adaptar forecast.

Para publicar posteriormente en GitHub, excluye `logs/actualizacion/`, `.env` y `.venv/` en `.gitignore`; no publiques respaldos ni credenciales.

## Pruebas y alcance

Se verificó la sintaxis y se ejecutaron pruebas sintéticas con un calendario de 380 encuentros, ETL/features/forecast de prueba y los módulos reales de simulación. Se comprobó una prueba sin publicación, una publicación correcta y un fallo simulado que conserva la versión activa y el registro de la última publicación correcta. Falta ejecutar con el `main.py` y los módulos de tu instalación real, y con los proveedores externos. No se han modificado los modelos, la V8 ni los CSV reales.
