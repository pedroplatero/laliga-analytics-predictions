import pandas as pd
import unicodedata
from src.extraction import PROCESSED_DIR
from src.metrics import calcular_clasificacion

ALIASES_EQUIPOS = {
    "alaves": "deportivo alaves",
    "ath bilbao": "athletic club",
    "ath madrid": "atletico de madrid",
    "atletico madrid": "atletico de madrid",
    "barcelona": "fc barcelona",
    "betis": "real betis",
    "celta": "celta de vigo",
    "celta vigo": "celta de vigo",
    "espanol": "espanyol",
    "la coruna": "deportivo a coruna",
    "santander": "racing santander",
    "sociedad": "real sociedad",
    "vallecano": "rayo vallecano",
    "sp gijon": "sporting de gijon",
    "ferrol": "racing de ferrol",
    "sociedad b": "real sociedad b",
    "oviedo": "real oviedo"
}

CLAVE_PARTIDO = [
    "season",
    "date",
    "home_team_id",
    "away_team_id"
]

METRICAS_AVANZADAS = [
    "home_xg",
    "away_xg",
    "home_possession",
    "away_possession"
]

def auditar_datos(datos):

    resumen = []

    for nombre, df in datos.items():

        resumen.append({
            "dataset": nombre,
            "filas": df.shape[0],
            "columnas": df.shape[1],
            "duplicados": df.duplicated().sum(),
            "valores_nulos": df.isna().sum().sum(),
            "porcentaje_nulos": round(
                df.isna().sum().sum() / df.size * 100, 2
            ) if df.size else 0
        })

    auditoria = pd.DataFrame(resumen)

    print("\n--- AUDITORIA DE DATOS ---\n")
    print(auditoria.to_string(index=False))

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    auditoria.to_csv(
        PROCESSED_DIR / "auditoria_datos.csv",
        index=False
    )

    return auditoria


def limpiar_fixtures(df):

    # 1. Seleccionar las columnas relevantes

    columnas = [
        "fixture_id",
        "date",
        "kickoff_utc",
        "status",
        "home_id",
        "home",
        "away_id",
        "away",
        "home_goals",
        "away_goals",
        "home_xg",
        "away_xg",
        "home_xpts",
        "away_xpts",
        "home_shots",
        "away_shots",
        "home_shots_on_target",
        "away_shots_on_target",
        "source",
        "team_xg_source"
    ]

    df = df[columnas].copy()

    # 2. Convertir las fechas

    df["date"] = pd.to_datetime(
        df["date"],
        format="%Y-%m-%d"
    )

    df["kickoff_utc"] = pd.to_datetime(
        df["kickoff_utc"],
        utc=True
    )

    # 3. Limpiar variables de texto

    for columna in ["home", "away", "status"]:

        df[columna] = df[columna].str.strip()

    # 4. Convertir variables enteras

    columnas_enteras = [
        "fixture_id",
        "home_id",
        "away_id",
        "home_goals",
        "away_goals",
        "home_shots",
        "away_shots",
        "home_shots_on_target",
        "away_shots_on_target"
    ]

    for columna in columnas_enteras:

        df[columna] = pd.to_numeric(
            df[columna],
            errors="raise"
        ).astype("Int64")

    # 5. Convertir variables decimales

    columnas_decimales = [
        "home_xg",
        "away_xg",
        "home_xpts",
        "away_xpts"
    ]

    for columna in columnas_decimales:

        df[columna] = pd.to_numeric(
            df[columna],
            errors="raise"
        )

    # 6. Validar identificadores

    columnas_clave = [
        "fixture_id", "home_id", "away_id",
        "date", "status", "home", "away"
    ]

    if df[columnas_clave].isna().any().any():
        raise ValueError("Faltan datos identificativos")

    if df["fixture_id"].duplicated().any():
        raise ValueError("Existen identificadores duplicados")

    if (df["home_id"] == df["away_id"]).any():
        raise ValueError("Un equipo juega contra sí mismo")

    # 7. Identificar los partidos finalizados

    df["played"] = df["status"] == "full_time"

    if df.loc[df["played"], [
        "home_goals", "away_goals"
    ]].isna().any().any():

        raise ValueError("Hay partidos finalizados sin goles registrados")

    # 8. Crear la variable resultado

    df["result"] = pd.Series(
        pd.NA,
        index=df.index,
        dtype="string"
    )

    df.loc[
        df["played"] &
        (df["home_goals"] > df["away_goals"]),
        "result"
    ] = "H"

    df.loc[
        df["played"] &
        (df["home_goals"] == df["away_goals"]),
        "result"
    ] = "D"

    df.loc[
        df["played"] &
        (df["home_goals"] < df["away_goals"]),
        "result"
    ] = "A"

    # 9. Añadir la temporada

    df["season"] = "2026/27"

    # 10. Ordenar cronológicamente

    df = df.sort_values(
        ["date", "kickoff_utc"]
    ).reset_index(drop=True)

    # 11. Guardar los datos procesados

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        PROCESSED_DIR / "fixtures_clean.csv",
        index=False
    )

    # 12. Mostrar resumen

    print("\n--- LIMPIEZA DE FIXTURES ---\n")

    print(f"Partidos totales: {len(df)}")
    print(f"Partidos disputados: {df['played'].sum()}")
    print(f"Partidos sin finalizar: {(~df['played']).sum()}")
    print(f"Columnas finales: {df.shape[1]}")

    print("\nDistribucion de resultados:")
    print(df["result"].value_counts(dropna=False))

    return df

def limpiar_players(df):

    df = df.copy()

    # 1. Limpiar variables de texto

    for columna in ["player", "club", "clubs", "scope", "source"]:

        df[columna] = df[columna].str.strip()

    # 2. Validar identificadores

    claves = ["player_id", "club_id"]

    if df[claves].isna().any().any():
        raise ValueError("Hay jugadores sin identificador")

    if df.duplicated(subset=claves).any():
        raise ValueError("Hay jugadores duplicados dentro de un club")

    # 3. Convertir variables numericas

    columnas_enteras = [
        "player_id",
        "club_id",
        "appearances",
        "minutes",
        "goals",
        "assists",
        "shots"
    ]

    for columna in columnas_enteras:

        df[columna] = pd.to_numeric(
            df[columna],
            errors="raise"
        ).astype("Int64")

    for columna in ["xg", "xg_per_90"]:

        df[columna] = pd.to_numeric(
            df[columna],
            errors="raise"
        )

    # 4. Validar valores numericos

    estadisticas = [
        "appearances", "minutes", "goals",
        "assists", "shots"
    ]

    if df[estadisticas].isna().any().any():
        raise ValueError("Faltan estadisticas basicas de jugadores")

    if (df[estadisticas] < 0).any().any():
        raise ValueError("Existen estadisticas negativas")

    # 5. Crear nuevas metricas

    minutos = df["minutes"].where(df["minutes"] > 0)

    tiros = df["shots"].where(df["shots"] > 0)

    df["goals_per_90"] = (
        df["goals"] / minutos * 90
    ).round(2)

    df["assists_per_90"] = (
        df["assists"] / minutos * 90
    ).round(2)

    df["goal_contributions"] = (
        df["goals"] + df["assists"]
    )

    df["shot_conversion_pct"] = (
        df["goals"] / tiros * 100
    ).round(2)

    df["goals_minus_xg"] = (
        df["goals"] - df["xg"]
    ).round(2)

    # 6. Añadir la temporada

    df["season"] = "2026/27"

    # 7. Ordenar por goles y asistencias

    df = df.sort_values(
        ["goals", "assists"],
        ascending=False
    ).reset_index(drop=True)

    # 8. Guardar CSV procesado

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        PROCESSED_DIR / "players_clean.csv",
        index=False
    )

    # 9. Mostrar resumen

    print("\n--- LIMPIEZA DE PLAYERS ---\n")

    print(f"Registros totales: {len(df)}")
    print(f"Jugadores unicos: {df['player_id'].nunique()}")
    print(f"Equipos: {df['club_id'].nunique()}")
    print(f"Columnas finales: {df.shape[1]}")

    print("\nTop 5 goleadores:")

    print(
        df[[
            "player",
            "club",
            "goals",
            "goals_per_90"
        ]].head(5).to_string(index=False)
    )

    return df

def limpiar_standings(df):

    df = df.copy()

    # 1. Limpiar variables de texto

    columnas_texto = [
        "club",
        "scope",
        "standings_source",
        "xg_source",
        "form_last5"
    ]

    for columna in columnas_texto:

        df[columna] = df[columna].str.strip()

    # 2. Convertir variables numericas

    columnas_enteras = [
        "rank",
        "club_id",
        "played",
        "won",
        "drawn",
        "lost",
        "goals_for",
        "goals_against",
        "goal_difference",
        "points"
    ]

    for columna in columnas_enteras:

        df[columna] = pd.to_numeric(
            df[columna],
            errors="raise"
        ).astype("Int64")

    for columna in ["xg", "xga", "xgd", "xpts"]:

        df[columna] = pd.to_numeric(
            df[columna],
            errors="raise"
        )

    # 3. Validar identificadores

    if df[columnas_enteras].isna().any().any():
        raise ValueError("Faltan datos basicos de clasificacion")

    if df["club_id"].duplicated().any():
        raise ValueError("Existen equipos duplicados")

    if len(df) != 20:
        raise ValueError("La clasificacion no contiene 20 equipos")

    # 4. Validar partidos jugados

    partidos_calculados = (
        df["won"] + df["drawn"] + df["lost"]
    )

    if (df["played"] != partidos_calculados).any():

        raise ValueError(
            "Inconsistencia en los partidos jugados"
        )

    # 5. Validar puntos

    puntos_calculados = (
        df["won"] * 3 + df["drawn"]
    )

    if (df["points"] != puntos_calculados).any():

        print("[AVISO] Revisar puntos o posibles sanciones")

    # 6. Validar diferencia de goles

    diferencia_calculada = (
        df["goals_for"] - df["goals_against"]
    )

    if (df["goal_difference"] != diferencia_calculada).any():

        raise ValueError(
            "Inconsistencia en la diferencia de goles"
        )

    # 7. Crear nuevas metricas

    partidos = df["played"].where(df["played"] > 0)

    df["points_per_game"] = (
        df["points"] / partidos
    ).round(2)

    df["win_pct"] = (
        df["won"] / partidos * 100
    ).round(2)

    df["goals_for_per_game"] = (
        df["goals_for"] / partidos
    ).round(2)

    df["goals_against_per_game"] = (
        df["goals_against"] / partidos
    ).round(2)

    df["points_minus_xpts"] = (
        df["points"] - df["xpts"]
    ).round(2)

    # 8. Añadir la temporada

    df["season"] = "2026/27"

    # 9. Ordenar por clasificacion

    df = df.sort_values(
        "rank"
    ).reset_index(drop=True)

    # 10. Guardar CSV procesado

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        PROCESSED_DIR / "standings_clean.csv",
        index=False
    )

    # 11. Mostrar resumen

    print("\n--- LIMPIEZA DE STANDINGS ---\n")

    print(f"Equipos totales: {len(df)}")
    print(f"Columnas finales: {df.shape[1]}")

    print("\nTop 5 equipos:")

    print(
        df[[
            "rank",
            "club",
            "points",
            "points_per_game",
            "win_pct"
        ]].head(5).to_string(index=False)
    )

    return df

def validar_relaciones(fixtures, players, standings):

    equipos = set(standings["club_id"])

    equipos_locales = set(fixtures["home_id"])

    equipos_visitantes = set(fixtures["away_id"])

    equipos_jugadores = set(players["club_id"])

    print("\n--- VALIDACION DE RELACIONES ---\n")

    relaciones = {
        "Equipos locales": equipos_locales,
        "Equipos visitantes": equipos_visitantes,
        "Equipos de jugadores": equipos_jugadores
    }

    for nombre, ids in relaciones.items():

        desconocidos = ids - equipos

        if desconocidos:

            raise ValueError(
                f"{nombre}: IDs desconocidos {desconocidos}"
            )

        else:

            print(
                f"[OK] {nombre}: "
                f"{len(ids)} equipos reconocidos"
            )

    print("\n[OK] Relaciones entre datasets correctas")

def normalizar_equipo(nombre):

    # 1. Normalizar caracteres
    texto = unicodedata.normalize("NFKD", nombre)

    # 2. Eliminar tildes
    texto = "".join(
        c for c in texto
        if not unicodedata.combining(c)
    )

    # 3. Convertir a minusculas y eliminar espacios sobrantes
    texto = " ".join(texto.lower().split())

    # 4. Aplicar diccionario de equivalencias
    texto = ALIASES_EQUIPOS.get(texto, texto)

    # 5. Crear identificador
    return texto.replace(" ", "_")

def crear_teams(datos, standings):

    # 1. Identificar las columnas de cada dataset

    columnas = {
        "fixtures": ["home", "away"],
        "players": ["club"],
        "standings": ["club"],
        "historico_primera": ["team", "opponent"]
    }

    registros = []

    # 2. Extraer los nombres de todos los equipos

    for nombre, df in datos.items():

        campos = columnas.get(
            nombre,
            ["HomeTeam", "AwayTeam"]
        )

        nombres = pd.concat(
            [df[c] for c in campos],
            ignore_index=True
        )

        if nombres.isna().any():

            raise ValueError(
                f"Hay equipos sin nombre en {nombre}"
            )

        for original in nombres.drop_duplicates():

            registros.append({
                "dataset": nombre,
                "original_name": original,
                "team_id": normalizar_equipo(original)
            })

    # 3. Crear la tabla de equivalencias

    aliases = pd.DataFrame(registros)

    aliases = aliases.sort_values(
        ["dataset", "team_id", "original_name"]
    ).reset_index(drop=True)

    # 4. Obtener identificadores de los equipos actuales

    actuales = standings[["club_id", "club"]].copy()

    actuales["team_id"] = (
        actuales["club"].apply(normalizar_equipo)
    )

    if actuales["team_id"].duplicated().any():

        raise ValueError(
            "Dos clubes actuales tienen el mismo team_id"
        )

    nombres_actuales = (
        actuales.set_index("team_id")["club"].to_dict()
    )

    ids_actuales = (
        actuales.set_index("team_id")["club_id"].to_dict()
    )

    # 5. Crear la tabla de equipos unicos

    teams = aliases[["team_id"]].drop_duplicates()

    teams = teams.sort_values(
        "team_id"
    ).reset_index(drop=True)

    # 6. Formatear los nombres historicos

    nombres_historicos = {
        "almeria": "Almería",
        "alcorcon": "Alcorcón",
        "cadiz": "Cádiz",
        "cordoba": "Córdoba",
        "castellon": "Castellón",
        "leganes": "Leganés",
        "mirandes": "Mirandés",
        "sporting_de_gijon": "Sporting de Gijón",
        "racing_de_ferrol": "Racing de Ferrol",
        "real_sociedad_b": "Real Sociedad B",
        "villarreal_b": "Villarreal B",
        "real_oviedo": "Real Oviedo",
        "las_palmas": "Las Palmas"
    }

    teams["team_name"] = teams["team_id"].apply(
        lambda x: nombres_actuales.get(
            x,
            nombres_historicos.get(
                x,
                x.replace("_", " ").title()
            )
        )
    )

    # 7. Asignar identificadores del proveedor

    teams["sportmonks_id"] = (
        teams["team_id"].map(ids_actuales).astype("Int64")
    )

    # 8. Identificar los equipos de LaLiga actual

    teams["current_laliga"] = (
        teams["team_id"].isin(ids_actuales)
    )

    # 9. Validar equipos actuales

    for fuente in ["fixtures", "sp1", "players"]:

        ids = set(
            aliases.loc[
                aliases["dataset"] == fuente,
                "team_id"
            ]
        )

        desconocidos = ids - set(ids_actuales)

        if desconocidos:

            raise ValueError(
                f"{fuente}: equipos no reconocidos "
                f"{desconocidos}"
            )

        if fuente == "fixtures" and ids != set(ids_actuales):

            raise ValueError(
                "El calendario no contiene todos los equipos"
            )

    # 10. Guardar los CSV procesados

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    teams.to_csv(
        PROCESSED_DIR / "teams.csv",
        index=False
    )

    aliases.to_csv(
        PROCESSED_DIR / "team_aliases.csv",
        index=False
    )

    # 11. Mostrar resumen

    print("\n--- NORMALIZACION DE EQUIPOS ---\n")

    print(
        f"Nombres originales diferentes: "
        f"{aliases['original_name'].nunique()}"
    )

    print(f"Equipos unicos: {len(teams)}")

    print(
        f"Equipos de LaLiga actual: "
        f"{teams['current_laliga'].sum()}"
    )

    print(
        f"Resto de equipos historicos: "
        f"{(~teams['current_laliga']).sum()}"
    )

    print(f"Registros de equivalencias: {len(aliases)}")

    print("\nPrimeros 10 equipos:")

    print(teams.head(10).to_string(index=False))

    return teams, aliases

def preparar_historico_primera(df):

    df = df.copy()

    # 1. Homogeneizar las fechas y temporadas

    df["date"] = pd.to_datetime(
        df["date"],
        format="%Y-%m-%d"
    )

    df["season"] = df["season"].apply(
        lambda x: f"{int(x)}/{(int(x) + 1) % 100:02d}"
    )

    # 2. Normalizar los nombres de equipos

    df["team"] = df["team"].apply(normalizar_equipo)

    df["opponent"] = df["opponent"].apply(
        normalizar_equipo
    )

    # 3. Separar las perspectivas local y visitante

    local = df[df["venue"] == "Home"].copy()

    visitante = df[df["venue"] == "Away"].copy()

    # 4. Renombrar columnas del equipo local

    local = local.rename(columns={
        "team": "home_team_id",
        "opponent": "away_team_id",
        "gf": "home_goals",
        "ga": "away_goals",
        "xg": "home_xg",
        "xga": "away_xg",
        "sh": "home_shots",
        "sot": "home_shots_on_target",
        "poss": "home_possession"
    })

    # 5. Renombrar columnas del visitante

    visitante = visitante.rename(columns={
        "opponent": "home_team_id",
        "team": "away_team_id",
        "gf": "away_goals_check",
        "ga": "home_goals_check",
        "sh": "away_shots",
        "sot": "away_shots_on_target",
        "poss": "away_possession"
    })

    # 6. Seleccionar las variables necesarias

    local = local[CLAVE_PARTIDO + [
        "home_goals",
        "away_goals",
        "home_xg",
        "away_xg",
        "home_shots",
        "home_shots_on_target",
        "home_possession"
    ]]

    visitante = visitante[CLAVE_PARTIDO + [
        "away_goals_check",
        "home_goals_check",
        "away_shots",
        "away_shots_on_target",
        "away_possession"
    ]]

    # 7. Unir las dos perspectivas

    historico = local.merge(
        visitante,
        on=CLAVE_PARTIDO,
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    # 8. Comprobar que todos los partidos coinciden

    if (historico["_merge"] != "both").any():

        raise ValueError(
            "Hay partidos sin perspectiva local o visitante"
        )

    if len(historico) * 2 != len(df):

        raise ValueError(
            "El numero de registros no es consistente"
        )

    # 9. Validar los marcadores

    if (
        historico["home_goals"] !=
        historico["home_goals_check"]
    ).any():

        raise ValueError("Inconsistencia en goles locales")

    if (
        historico["away_goals"] !=
        historico["away_goals_check"]
    ).any():

        raise ValueError("Inconsistencia en goles visitantes")

    # 10. Eliminar columnas auxiliares

    historico = historico.drop(columns=[
        "_merge",
        "home_goals_check",
        "away_goals_check"
    ])

    # 11. Registrar la procedencia

    historico["source"] = "matches_laliga"

    historico["advanced_source"] = "matches_laliga"

    print("\n--- PREPARACION DEL HISTORICO ---\n")

    print(f"Registros originales: {len(df)}")
    print(f"Perspectivas locales: {len(local)}")
    print(f"Perspectivas visitantes: {len(visitante)}")
    print(f"Partidos unicos: {len(historico)}")

    return historico

def preparar_football_data(df, temporada):

    # 1. Diccionario de equivalencias

    equivalencias = {
        "Date": "date",
        "HomeTeam": "home_team_id",
        "AwayTeam": "away_team_id",
        "FTHG": "home_goals",
        "FTAG": "away_goals",
        "HS": "home_shots",
        "AS": "away_shots",
        "HST": "home_shots_on_target",
        "AST": "away_shots_on_target"
    }

    # 2. Seleccionar y renombrar columnas

    df = df[list(equivalencias)].copy()

    df = df.rename(columns=equivalencias)

    # 3. Convertir las fechas

    df["date"] = pd.to_datetime(
        df["date"],
        format="%d/%m/%Y"
    )

    # 4. Normalizar equipos

    for columna in ["home_team_id", "away_team_id"]:

        df[columna] = df[columna].apply(
            normalizar_equipo
        )

    # 5. Añadir la temporada

    df["season"] = temporada

    # 6. Registrar la fuente de datos

    df["source"] = "football_data"

    return df

def integrar_historico_primera(datos, teams):

    # 1. Preparar ambos datasets

    historico = preparar_historico_primera(
        datos["historico_primera"]
    )

    completa = preparar_football_data(
        datos["primera_2526"],
        "2025/26"
    )

    # 2. Separar la temporada incompleta

    parcial = historico[
        historico["season"] == "2025/26"
    ].copy()

    anteriores = historico[
        historico["season"] != "2025/26"
    ].copy()

    # 3. Enriquecer la temporada 2025/26

    enriquecida = completa.merge(
        parcial[CLAVE_PARTIDO + [
            "home_goals",
            "away_goals",
            "advanced_source"
        ] + METRICAS_AVANZADAS],
        on=CLAVE_PARTIDO,
        how="outer",
        suffixes=("", "_hist"),
        validate="one_to_one",
        indicator=True
    )

    # 4. Comprobar el solapamiento

    if (enriquecida["_merge"] == "right_only").any():

        raise ValueError(
            "Hay partidos historicos que no aparecen "
            "en la temporada completa"
        )

    comunes = enriquecida["_merge"] == "both"

    nuevos = enriquecida["_merge"] == "left_only"

    # 5. Validar marcadores entre proveedores

    for columna in ["home_goals", "away_goals"]:

        if (
            enriquecida.loc[comunes, columna] !=
            enriquecida.loc[comunes, columna + "_hist"]
        ).any():

            raise ValueError(
                f"Marcadores diferentes en {columna}"
            )

    print("\n--- INTEGRACION TEMPORADA 2025/26 ---\n")

    print(f"Partidos comunes: {comunes.sum()}")
    print(f"Partidos nuevos: {nuevos.sum()}")

    # 6. Eliminar columnas auxiliares

    enriquecida = enriquecida.drop(columns=[
        "_merge",
        "home_goals_hist",
        "away_goals_hist"
    ])

    # 7. Concatenar las temporadas

    final = pd.concat(
        [anteriores, enriquecida],
        ignore_index=True
    )

    # 8. Convertir variables numericas

    columnas_enteras = [
        "home_goals",
        "away_goals",
        "home_shots",
        "away_shots",
        "home_shots_on_target",
        "away_shots_on_target"
    ]

    for columna in columnas_enteras:

        final[columna] = pd.to_numeric(
            final[columna],
            errors="raise"
        ).astype("Int64")

    # 9. Validar los datos fundamentales

    obligatorias = CLAVE_PARTIDO + [
        "home_goals",
        "away_goals"
    ]

    if final[obligatorias].isna().any().any():

        raise ValueError("Faltan datos fundamentales")

    if (final[columnas_enteras] < 0).any().any():

        raise ValueError("Existen estadisticas negativas")

    # 10. Validar duplicados

    if final.duplicated(subset=[
        "season",
        "home_team_id",
        "away_team_id"
    ]).any():

        raise ValueError("Existen partidos duplicados")

    if (
        final["home_team_id"] ==
        final["away_team_id"]
    ).any():

        raise ValueError("Un equipo juega contra si mismo")

    # 11. Validar identificadores de equipos

    equipos_validos = set(teams["team_id"])

    equipos_historicos = (
        set(final["home_team_id"]) |
        set(final["away_team_id"])
    )

    desconocidos = equipos_historicos - equipos_validos

    if desconocidos:

        raise ValueError(
            f"Equipos no reconocidos: {desconocidos}"
        )

    # 12. Crear variable resultado

    final["result"] = "D"

    final.loc[
        final["home_goals"] > final["away_goals"],
        "result"
    ] = "H"

    final.loc[
        final["home_goals"] < final["away_goals"],
        "result"
    ] = "A"

    # 13. Validar temporadas completas

    partidos_temporada = final.groupby("season").size()

    if (
        len(partidos_temporada) != 7 or
        (partidos_temporada != 380).any()
    ):

        raise ValueError(
            "El historico contiene temporadas incompletas"
        )

    # 14. Ordenar cronologicamente

    final = final.sort_values([
        "date",
        "home_team_id"
    ]).reset_index(drop=True)

    # 15. Guardar CSV procesado

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    final.to_csv(
        PROCESSED_DIR / "historical_primera.csv",
        index=False
    )

    # 16. Mostrar resumen

    print("\n--- HISTORICO DE PRIMERA DIVISION ---\n")

    print(f"Partidos totales: {len(final)}")
    print(f"Temporadas: {final['season'].nunique()}")
    print(f"Equipos historicos: {len(equipos_historicos)}")
    print(f"Columnas finales: {final.shape[1]}")

    print("\nPartidos por temporada:")
    print(partidos_temporada)

    print("\nDistribucion de resultados:")
    print(final["result"].value_counts())

    print(
        f"\nPartidos con xG: "
        f"{final['home_xg'].notna().sum()}"
    )

    print(
        f"Partidos sin xG: "
        f"{final['home_xg'].isna().sum()}"
    )

    return final

def integrar_historico_segunda(datos, teams):

    # 1. Definir las temporadas disponibles

    temporadas = {
        "segunda_2223": "2022/23",
        "segunda_2324": "2023/24",
        "segunda_2425": "2024/25",
        "segunda_2526": "2025/26"
    }

    tablas = []

    columnas_numericas = [
        "home_goals",
        "away_goals",
        "home_shots",
        "away_shots",
        "home_shots_on_target",
        "away_shots_on_target"
    ]

    print("\n--- INTEGRACION HISTORICA DE SEGUNDA ---\n")

    # 2. Recorrer las cuatro temporadas

    for nombre, temporada in temporadas.items():

        # Reutilizar la funcion de Football-Data

        df = preparar_football_data(
            datos[nombre],
            temporada
        )

        # 3. Convertir variables numericas

        for columna in columnas_numericas:

            df[columna] = pd.to_numeric(
                df[columna],
                errors="raise"
            ).astype("Int64")

        # 4. Validar valores nulos

        obligatorias = [
            "date",
            "home_team_id",
            "away_team_id"
        ] + columnas_numericas

        if df[obligatorias].isna().any().any():

            raise ValueError(
                f"{temporada}: faltan datos fundamentales"
            )

        # 5. Validar valores negativos

        if (df[columnas_numericas] < 0).any().any():

            raise ValueError(
                f"{temporada}: estadisticas negativas"
            )

        # 6. Validar el calendario de cada temporada

        locales = df["home_team_id"].value_counts()

        visitantes = df["away_team_id"].value_counts()

        if (
            len(df) != 462 or
            len(locales) != 22 or
            set(locales.index) != set(visitantes.index) or
            (locales != 21).any() or
            (visitantes != 21).any()
        ):

            raise ValueError(
                f"{temporada}: calendario incompleto"
            )

        # 7. Validar duplicados y enfrentamientos

        if df.duplicated(subset=[
            "home_team_id",
            "away_team_id"
        ]).any():

            raise ValueError(
                f"{temporada}: partidos duplicados"
            )

        if (
            df["home_team_id"] == df["away_team_id"]
        ).any():

            raise ValueError(
                "Un equipo juega contra si mismo"
            )

        # 8. Crear la variable resultado

        df["result"] = "D"

        df.loc[
            df["home_goals"] > df["away_goals"],
            "result"
        ] = "H"

        df.loc[
            df["home_goals"] < df["away_goals"],
            "result"
        ] = "A"

        # 9. Comparar con el resultado original

        resultado_original = (
            datos[nombre]["FTR"].reset_index(drop=True)
        )

        resultado_calculado = (
            df["result"].reset_index(drop=True)
        )

        if not resultado_calculado.eq(
            resultado_original
        ).fillna(False).all():

            raise ValueError(
                f"{temporada}: resultados inconsistentes"
            )

        # 10. Guardar la temporada en la lista

        tablas.append(df)

        print(
            f"[OK] {temporada}: "
            f"{len(df)} partidos, "
            f"{len(locales)} equipos"
        )

    # 11. Concatenar las cuatro temporadas

    final = pd.concat(
        tablas,
        ignore_index=True
    )

    # 12. Validar identificadores de equipos

    equipos_historicos = (
        set(final["home_team_id"]) |
        set(final["away_team_id"])
    )

    equipos_validos = set(teams["team_id"])

    desconocidos = (
        equipos_historicos - equipos_validos
    )

    if desconocidos:

        raise ValueError(
            f"Equipos no reconocidos: {desconocidos}"
        )

    # 13. Ordenar cronologicamente

    final = final.sort_values([
        "date",
        "home_team_id"
    ]).reset_index(drop=True)

    # 14. Guardar el dataset procesado

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    final.to_csv(
        PROCESSED_DIR / "historical_segunda.csv",
        index=False
    )

    # 15. Mostrar resumen

    print("\n--- HISTORICO DE SEGUNDA DIVISION ---\n")

    print(f"Partidos totales: {len(final)}")
    print(f"Temporadas: {final['season'].nunique()}")
    print(f"Equipos historicos: {len(equipos_historicos)}")
    print(f"Columnas finales: {final.shape[1]}")

    print("\nPartidos por temporada:")
    print(final.groupby("season").size())

    print("\nDistribucion de resultados:")
    print(final["result"].value_counts())

    return final

def asignar_team_id(df, teams, columna_origen, columna_destino):

    df = df.copy()

    # Obtener los identificadores disponibles

    equivalencias = (
        teams.dropna(subset=["sportmonks_id"])
        .set_index("sportmonks_id")["team_id"]
        .to_dict()
    )

    # Asignar nuestro identificador comun

    df[columna_destino] = (
        df[columna_origen].map(equivalencias)
    )

    # Validar identificadores

    if df[columna_destino].isna().any():

        raise ValueError(
            f"Identificadores desconocidos en {columna_origen}"
        )

    return df

def integrar_temporada_actual(fixtures, sp1, players, standings, teams):

    # 1. Incorporar identificadores comunes

    fixtures = asignar_team_id(
        fixtures, teams, "home_id", "home_team_id"
    )

    fixtures = asignar_team_id(
        fixtures, teams, "away_id", "away_team_id"
    )

    players = asignar_team_id(
        players, teams, "club_id", "team_id"
    )

    standings = asignar_team_id(
        standings, teams, "club_id", "team_id"
    )

    # 2. Definir equivalencias de Football-Data

    equivalencias = {
        "Date": "date",
        "HomeTeam": "home_team_id",
        "AwayTeam": "away_team_id",
        "FTHG": "home_goals_check",
        "FTAG": "away_goals_check",
        "HTHG": "home_goals_ht",
        "HTAG": "away_goals_ht",
        "HTR": "result_ht",
        "HF": "home_fouls",
        "AF": "away_fouls",
        "HC": "home_corners",
        "AC": "away_corners",
        "HY": "home_yellow_cards",
        "AY": "away_yellow_cards",
        "HR": "home_red_cards",
        "AR": "away_red_cards",
        "HxG": "home_xg_fd",
        "AxG": "away_xg_fd"
    }

    # 3. Seleccionar y renombrar columnas

    football_data = sp1[list(equivalencias)].copy()

    football_data = football_data.rename(
        columns=equivalencias
    )

    # 4. Homogeneizar las fechas

    football_data["date"] = pd.to_datetime(
        football_data["date"],
        format="%d/%m/%Y"
    )

    # 5. Normalizar equipos

    for columna in ["home_team_id", "away_team_id"]:

        football_data[columna] = (
            football_data[columna].apply(normalizar_equipo)
        )

    football_data["season"] = "2026/27"

    # 6. Integrar ambos proveedores

    final = fixtures.merge(
        football_data,
        on=CLAVE_PARTIDO,
        how="left",
        validate="one_to_one",
        indicator=True
    )

    # 7. Identificar partidos coincidentes

    comunes = final["_merge"] == "both"

    if comunes.sum() != len(football_data):

        raise ValueError(
            "Hay partidos de Football-Data sin correspondencia"
        )

    final["football_data_available"] = (
        comunes & final["played"]
    )

    disponibles = final["football_data_available"]

    # 8. Validar marcadores

    for columna in ["home_goals", "away_goals"]:

        coinciden = final.loc[
            disponibles, columna
        ].eq(
            final.loc[
                disponibles, columna + "_check"
            ]
        )

        if not coinciden.fillna(False).all():

            raise ValueError(
                f"Marcadores inconsistentes en {columna}"
            )

    # 9. Identificar las estadisticas adicionales

    adicionales = [
        "home_goals_ht",
        "away_goals_ht",
        "result_ht",
        "home_fouls",
        "away_fouls",
        "home_corners",
        "away_corners",
        "home_yellow_cards",
        "away_yellow_cards",
        "home_red_cards",
        "away_red_cards",
        "home_xg_fd",
        "away_xg_fd"
    ]

    # No incorporar estadisticas a partidos sin finalizar

    final.loc[
        ~disponibles, adicionales
    ] = pd.NA

    # 10. Convertir variables numericas

    for columna in adicionales:

        if columna == "result_ht":

            final[columna] = final[columna].astype("string")

        elif columna in ["home_xg_fd", "away_xg_fd"]:

            final[columna] = pd.to_numeric(
                final[columna],
                errors="raise"
            )

        else:

            final[columna] = pd.to_numeric(
                final[columna],
                errors="raise"
            ).astype("Int64")

    # 11. Eliminar columnas auxiliares

    final = final.drop(columns=[
        "_merge",
        "home_goals_check",
        "away_goals_check"
    ])

    # 12. Validar el calendario final

    if len(final) != 380:

        raise ValueError("El calendario no contiene 380 partidos")

    if final["fixture_id"].duplicated().any():

        raise ValueError("Existen partidos duplicados")

    if final["played"].sum() != fixtures["played"].sum():

        raise ValueError("Ha cambiado el numero de partidos disputados")

    # 13. Ordenar cronologicamente

    final = final.sort_values([
        "date",
        "kickoff_utc"
    ]).reset_index(drop=True)

    # 14. Guardar archivos procesados

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    final.to_csv(
        PROCESSED_DIR / "matches_current.csv",
        index=False
    )

    players.to_csv(
        PROCESSED_DIR / "players_clean.csv",
        index=False
    )

    standings.to_csv(
        PROCESSED_DIR / "standings_clean.csv",
        index=False
    )

    # 15. Mostrar resumen

    print("\n--- INTEGRACION TEMPORADA ACTUAL ---\n")

    print(f"Partidos totales: {len(final)}")

    print(
        f"Partidos disputados: "
        f"{final['played'].sum()}"
    )

    print(
        f"Partidos pendientes: "
        f"{(~final['played']).sum()}"
    )

    print(
        f"Partidos coincidentes entre proveedores: "
        f"{comunes.sum()}"
    )

    print(
        f"Partidos con datos adicionales: "
        f"{disponibles.sum()}"
    )

    print(
        f"Partidos disputados sin Football-Data: "
        f"{(final['played'] & ~disponibles).sum()}"
    )

    print(f"Columnas finales: {final.shape[1]}")

    if (comunes & ~final["played"]).any():

        print(
            "[AVISO] Football-Data contiene resultados "
            "todavia no confirmados en xGTables"
        )

    print("\n[OK] Marcadores coincidentes")
    print("[OK] Identificadores comunes incorporados")
    print("[OK] matches_current.csv generado")

    return final, players, standings

def validar_modelo_final(
    teams,
    matches,
    players,
    standings,
    primera,
    segunda
):

    print("\n--- VALIDACION FINAL DEL MODELO ---\n")

    # 1. Validar claves primarias

    tablas = {
        "teams": (teams, ["team_id"]),
        "matches_current": (matches, ["fixture_id"]),
        "players": (players, ["player_id", "team_id"]),
        "standings": (standings, ["team_id"]),
        "historical_primera": (
            primera,
            ["season", "home_team_id", "away_team_id"]
        ),
        "historical_segunda": (
            segunda,
            ["season", "home_team_id", "away_team_id"]
        )
    }

    for nombre, (df, claves) in tablas.items():

        if df[claves].isna().any().any():
            raise ValueError(f"{nombre}: claves nulas")

        if df.duplicated(subset=claves).any():
            raise ValueError(f"{nombre}: claves duplicadas")

        print(f"[OK] {nombre}: claves primarias correctas")

    # 2. Validar claves foraneas

    equipos_validos = set(teams["team_id"])

    referencias = {
        "matches_current": (
            matches, ["home_team_id", "away_team_id"]
        ),
        "players": (players, ["team_id"]),
        "standings": (standings, ["team_id"]),
        "historical_primera": (
            primera, ["home_team_id", "away_team_id"]
        ),
        "historical_segunda": (
            segunda, ["home_team_id", "away_team_id"]
        )
    }

    for nombre, (df, columnas) in referencias.items():

        for columna in columnas:

            desconocidos = (
                set(df[columna]) - equipos_validos
            )

            if desconocidos:

                raise ValueError(
                    f"{nombre}: equipos desconocidos "
                    f"{desconocidos}"
                )

    print("[OK] Todas las claves foraneas son validas")

    # 3. Validar calendarios

    competiciones = {
        "Primera historica": (primera, 20),
        "Segunda historica": (segunda, 22),
        "Temporada actual": (matches, 20)
    }

    for nombre, (df, numero_equipos) in competiciones.items():

        for temporada, grupo in df.groupby("season"):

            locales = grupo["home_team_id"].value_counts()
            visitantes = grupo["away_team_id"].value_counts()

            partidos_esperados = (
                numero_equipos * (numero_equipos - 1)
            )

            if (
                len(grupo) != partidos_esperados or
                len(locales) != numero_equipos or
                set(locales.index) != set(visitantes.index) or
                (locales != numero_equipos - 1).any() or
                (visitantes != numero_equipos - 1).any() or
                grupo.duplicated(subset=[
                    "home_team_id", "away_team_id"
                ]).any() or
                (grupo["home_team_id"] ==
                 grupo["away_team_id"]).any()
            ):

                raise ValueError(
                    f"Calendario incorrecto: {nombre} {temporada}"
                )

        print(f"[OK] {nombre}: calendarios completos")

    # 4. Validar partidos disputados y pendientes

    disputados = matches[matches["played"]]

    pendientes = matches[~matches["played"]]

    if disputados[
        ["home_goals", "away_goals", "result"]
    ].isna().any().any():

        raise ValueError(
            "Hay partidos disputados sin resultado"
        )

    if pendientes["result"].notna().any():

        raise ValueError(
            "Hay partidos pendientes con resultado final"
        )

    print("[OK] Partidos disputados y pendientes separados")

    # 5. Validar resultados de los partidos

    for nombre, df in {
        "Actual": disputados,
        "Primera": primera,
        "Segunda": segunda
    }.items():

        if df[["home_goals", "away_goals"]].isna().any().any():
            raise ValueError(f"{nombre}: goles ausentes")

        resultado = pd.Series(
            "D",
            index=df.index
        )

        resultado.loc[
            df["home_goals"] > df["away_goals"]
        ] = "H"

        resultado.loc[
            df["home_goals"] < df["away_goals"]
        ] = "A"

        if not resultado.eq(
            df["result"]
        ).fillna(False).all():

            raise ValueError(
                f"{nombre}: resultados inconsistentes"
            )

    print("[OK] Todos los marcadores y resultados coinciden")

    # 6. Recalcular la clasificacion

    equipos_actuales = standings["team_id"]

    if set(equipos_actuales) != (
        set(matches["home_team_id"]) |
        set(matches["away_team_id"])
    ):
        raise ValueError("Equipos actuales inconsistentes")

    calculada = calcular_clasificacion(
        matches,
        equipos_actuales
    )

    columnas = [
        "played",
        "won",
        "drawn",
        "lost",
        "goals_for",
        "goals_against",
        "goal_difference",
        "points"
    ]

    comparacion = standings[
        ["team_id"] + columnas
    ].merge(
        calculada,
        on="team_id",
        suffixes=("_publicado", "_calculado"),
        validate="one_to_one"
    )

    # 7. Comparar las estadisticas

    for columna in columnas:

        coinciden = comparacion[
            columna + "_publicado"
        ].eq(
            comparacion[columna + "_calculado"]
        ).fillna(False)

        if not coinciden.all():

            afectados = comparacion.loc[
                ~coinciden, "team_id"
            ].tolist()

            raise ValueError(
                f"Diferencias en {columna}: {afectados}"
            )

        print(
            f"[OK] Clasificacion: {columna} coincide"
        )

    # 8. Incorporar nombres de equipos

    calculada = calculada.merge(
        teams[["team_id", "team_name"]],
        on="team_id",
        how="left",
        validate="one_to_one"
    )

    # 9. Guardar la clasificacion calculada

    calculada.to_csv(
        PROCESSED_DIR / "standings_calculated.csv",
        index=False
    )

    # 10. Mostrar resumen final  

    print("\n--- RESUMEN FINAL DE DATOS ---\n")

    print(f"Equipos totales: {len(teams)}")
    print(f"Jugadores unicos: {players['player_id'].nunique()}")
    print(f"Partidos historicos Primera: {len(primera)}")
    print(f"Partidos historicos Segunda: {len(segunda)}")
    print(f"Partidos actuales disputados: {len(disputados)}")
    print(f"Partidos actuales pendientes: {len(pendientes)}")

    total_disputados = (
        len(primera) + len(segunda) + len(disputados)
    )

    print(f"Total partidos con resultado: {total_disputados}")

    print("\n[OK] MODELO DE DATOS VALIDADO")

    return calculada
 