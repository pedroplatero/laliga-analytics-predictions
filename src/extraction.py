
import pandas as pd
from pathlib import Path
import requests
from io import BytesIO
from datetime import datetime

# Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def cargar_datos():

    datasets = {
        "fixtures": RAW_DIR / "actual" / "fixtures.csv",
        "players": RAW_DIR / "actual" / "players.csv",
        "standings": RAW_DIR / "actual" / "standings.csv",
        "sp1": RAW_DIR / "actual" / "SP1.csv",

        "historico_primera": RAW_DIR / "primera" / "matches_laliga.csv",
        "primera_2526": RAW_DIR / "primera" / "Temp_2025_26.csv",

        "segunda_2223": RAW_DIR / "segunda" / "Segunda_22_23.csv",
        "segunda_2324": RAW_DIR / "segunda" / "Segunda_23_24.csv",
        "segunda_2425": RAW_DIR / "segunda" / "Segunda_24_25.csv",
        "segunda_2526": RAW_DIR / "segunda" / "Segunda_25_26.csv"
    }

    datos = {}

    for nombre, ruta in datasets.items():

        if ruta.exists():

            df = pd.read_csv(ruta)
            datos[nombre] = df

            print(f"[OK] {nombre}: {df.shape[0]} filas, "
                  f"{df.shape[1]} columnas")

        else:

            print(f"[ERROR] No se encuentra {ruta}")

    return datos


def actualizar_datos():

    url_base = "https://www.xgtables.io/data/v1/la-liga/2026/"

    fuentes = {
        "fixtures.csv": url_base + "fixtures.csv",
        "players.csv": url_base + "players.csv",
        "standings.csv": url_base + "standings.csv",
        "SP1.csv": "https://www.football-data.co.uk/mmz4281/2627/SP1.csv"
    }

    columnas_obligatorias = {
        "fixtures.csv": ["fixture_id", "home", "away",
                         "home_goals", "away_goals", "status"],

        "players.csv": ["player_id", "player", "club_id",
                        "minutes", "goals", "assists"],

        "standings.csv": ["club_id", "club", "rank",
                          "played", "points"],

        "SP1.csv": ["Date", "HomeTeam", "AwayTeam",
                    "FTHG", "FTAG", "FTR"]
    }

    carpeta_actual = RAW_DIR / "actual"
    carpeta_actual.mkdir(parents=True, exist_ok=True)

    for nombre, url in fuentes.items():

        ruta = carpeta_actual / nombre
        temporal = carpeta_actual / (nombre + ".tmp")

        try:

            print(f"Descargando {nombre}...")

            respuesta = requests.get(url, timeout=30)
            respuesta.raise_for_status()

            df = pd.read_csv(BytesIO(respuesta.content))

            # Comprobar que contiene datos
            if df.empty:
                raise ValueError("El dataset está vacío")

            # Validar columnas
            faltantes = [
                columna
                for columna in columnas_obligatorias[nombre]
                if columna not in df.columns
            ]

            if faltantes:
                raise ValueError(f"Faltan columnas: {faltantes}")

            # Validar número de equipos y partidos
            if nombre == "fixtures.csv" and len(df) != 380:
                raise ValueError("Calendario incompleto")

            if nombre == "standings.csv" and len(df) != 20:
                raise ValueError("Clasificación incompleta")

            # Evitar sustituir resultados por datos antiguos
            if ruta.exists():

                anterior = pd.read_csv(ruta)

                if nombre == "fixtures.csv":
                    nuevos = df["home_goals"].notna().sum()
                    antiguos = anterior["home_goals"].notna().sum()

                    if nuevos < antiguos:
                        raise ValueError("Hay menos resultados que antes")

                if nombre == "SP1.csv" and len(df) < len(anterior):
                    raise ValueError("El archivo tiene menos partidos")

                if nombre == "standings.csv":
                    if df["played"].sum() < anterior["played"].sum():
                        raise ValueError("Clasificación desactualizada")

            # Guardar y reemplazar el archivo original
            temporal.write_bytes(respuesta.content)
            temporal.replace(ruta)

            print(f"[OK] {nombre} actualizado: "
                  f"{df.shape[0]} filas, "
                  f"{df.shape[1]} columnas")

        except (requests.RequestException, ValueError, OSError) as error:

            print(f"[ERROR] {nombre}: {error}")
            print("Se conserva el archivo anterior.")

        finally:

            if temporal.exists():
                temporal.unlink()

    print("\nProceso de actualización finalizado:")
    print(datetime.now().strftime("%d/%m/%Y %H:%M:%S"))
