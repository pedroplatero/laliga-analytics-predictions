ELO_ASCENSO_BASE = 1400
ELO_ASCENSO_PENDIENTE = 100
ELO_ASCENSO_PPG_REF = 1.75
ELO_ASCENSO_PESO_PREVIO = 0.5
ELO_ASCENSO_PESO_PRIOR = 3
VENTANAS_AVANZADAS = [5, 10]

VARIABLES_AVANZADAS = [
    "xg",
    "xga",
    "shots",
    "shots_on_target"
]
ELO_INICIAL = 1500
ELO_K = 20
ELO_VENTAJA_LOCAL = 65
import pandas as pd
import numpy as np

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"

VENTANAS = [3, 5, 10]

VARIABLES_BASE = [
    "goals",
    "goals_against",
    "points"
]

FEATURES_FORMA = [
    f"{variable}_last{ventana}"
    for variable in VARIABLES_BASE
    for ventana in VENTANAS
]

FEATURES_ACUMULADAS = [
    f"{variable}_{tipo}"
    for variable in VARIABLES_BASE
    for tipo in ["season", "venue"]
]

FEATURES_CONTEO = [
    "previous_matches",
    "previous_venue_matches"
]

FEATURES_AVANZADAS = [
    f"{variable}_last{ventana}"
    for variable in VARIABLES_AVANZADAS
    for ventana in VENTANAS_AVANZADAS
]

FEATURES_DESCANSO = [
    "days_rest"
]

FEATURES_EQUIPO = (
    FEATURES_FORMA +
    FEATURES_ACUMULADAS +
    FEATURES_CONTEO +
    FEATURES_AVANZADAS +
    FEATURES_DESCANSO
)

FEATURES_ELO = [
    "home_elo",
    "away_elo",
    "elo_diff"
]

FEATURES_ELO_AJUSTADO = [
    "home_elo_adjusted",
    "away_elo_adjusted",
    "elo_diff_adjusted"
]

VARIABLES_DIFERENCIA = [
    "goals_last5",
    "goals_against_last5",
    "points_last5",
    "points_season",
    "xg_last5",
    "shots_on_target_last5",
    "days_rest"
]

FEATURES_DIFERENCIAS = [
    f"diff_{variable}"
    for variable in VARIABLES_DIFERENCIA
]

FEATURE_COLUMNS = [
    f"{lado}_{variable}"
    for lado in ["home", "away"]
    for variable in FEATURES_EQUIPO
] + (
    FEATURES_ELO +
    FEATURES_ELO_AJUSTADO +
    FEATURES_DIFERENCIAS
)

def preparar_partidos_equipos(partidos):

    df = partidos.copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise"
    )

    df = df.sort_values([
        "date",
        "home_team_id",
        "away_team_id"
    ]).reset_index(drop=True)

    # Identificador interno del partido

    df["match_id"] = np.arange(len(df))

    # Perspectiva local

    locales = pd.DataFrame({
        "match_id": df["match_id"],
        "season": df["season"],
        "date": df["date"],
        "team_id": df["home_team_id"],
        "opponent_id": df["away_team_id"],
        "venue": "Home",
        "goals": df["home_goals"],
        "goals_against": df["away_goals"],
        "xg": df["home_xg"],
        "xga": df["away_xg"],
        "shots": df["home_shots"],
        "shots_on_target": df["home_shots_on_target"]
    })

    # Perspectiva visitante

    visitantes = pd.DataFrame({
        "match_id": df["match_id"],
        "season": df["season"],
        "date": df["date"],
        "team_id": df["away_team_id"],
        "opponent_id": df["home_team_id"],
        "venue": "Away",
        "goals": df["away_goals"],
        "goals_against": df["home_goals"],
        "xg": df["away_xg"],
        "xga": df["home_xg"],
        "shots": df["away_shots"],
        "shots_on_target": df["away_shots_on_target"]
    })

    equipos = pd.concat(
        [locales, visitantes],
        ignore_index=True
    )

    # Validaciones

    if equipos[["goals", "goals_against"]].isna().any().any():
        raise ValueError("Existen partidos sin marcador")

    if equipos.duplicated(["team_id", "date"]).any():
        raise ValueError("Un equipo tiene varios partidos en una fecha")

    # Calcular puntos

    equipos["points"] = np.where(
        equipos["goals"] > equipos["goals_against"],
        3,
        np.where(
            equipos["goals"] == equipos["goals_against"],
            1,
            0
        )
    )

    equipos = equipos.sort_values([
        "team_id",
        "season",
        "date"
    ]).reset_index(drop=True)

    return df, equipos

def calcular_forma_reciente(equipos):

    df = equipos.copy()

    grupos = ["team_id", "season"]

    df["previous_matches"] = (
        df.groupby(grupos).cumcount()
    )

    for ventana in VENTANAS:

        for variable in VARIABLES_BASE:

            nombre = f"{variable}_last{ventana}"

            df[nombre] = (
                df.groupby(grupos)[variable]
                .transform(
                    lambda x: (
                        x.shift(1)
                        .rolling(
                            window=ventana,
                            min_periods=ventana
                        )
                        .mean()
                    )
                )
            )

    return df

def calcular_rendimiento_acumulado(equipos):

    df = equipos.sort_values(
        ["team_id", "season", "date"]
    ).copy()

    grupos_temporada = ["team_id", "season"]

    grupos_campo = [
        "team_id",
        "season",
        "venue"
    ]

    # Partidos anteriores en la misma condicion

    df["previous_venue_matches"] = (
        df.groupby(grupos_campo).cumcount()
    )

    for variable in VARIABLES_BASE:

        # Rendimiento acumulado de temporada

        df[f"{variable}_season"] = (
            df.groupby(grupos_temporada)[variable]
            .transform(
                lambda x: (
                    x.shift(1)
                    .expanding(min_periods=1)
                    .mean()
                )
            )
        )

        # Rendimiento especifico local o visitante

        df[f"{variable}_venue"] = (
            df.groupby(grupos_campo)[variable]
            .transform(
                lambda x: (
                    x.shift(1)
                    .expanding(min_periods=1)
                    .mean()
                )
            )
        )

    return df

def calcular_estadisticas_avanzadas(equipos):

    df = equipos.sort_values(
        ["team_id", "season", "date"]
    ).copy()

    grupos = ["team_id", "season"]

    for variable in VARIABLES_AVANZADAS:

        df[variable] = pd.to_numeric(
            df[variable],
            errors="raise"
        )

        for ventana in VENTANAS_AVANZADAS:

            nombre = f"{variable}_last{ventana}"

            df[nombre] = (
                df.groupby(grupos)[variable]
                .transform(
                    lambda x: (
                        x.shift(1)
                        .rolling(
                            window=ventana,
                            min_periods=ventana
                        )
                        .mean()
                    )
                )
            )

    return df

def calcular_descanso(equipos):

    df = equipos.sort_values(
        ["team_id", "season", "date"]
    ).copy()

    df["days_rest"] = (
        df.groupby(["team_id", "season"])["date"]
        .diff()
        .dt.days
    )

    if (df["days_rest"].dropna() <= 0).any():

        raise ValueError(
            "Existen periodos de descanso incorrectos"
        )

    return df

def preparar_referencias_segunda(segunda):

    df = segunda.copy()

    df["date"] = pd.to_datetime(df["date"])

    locales = pd.DataFrame({
        "season": df["season"],
        "date": df["date"],
        "team_id": df["home_team_id"],
        "points": np.select(
            [
                df["result"] == "H",
                df["result"] == "D"
            ],
            [3, 1],
            default=0
        )
    })

    visitantes = pd.DataFrame({
        "season": df["season"],
        "date": df["date"],
        "team_id": df["away_team_id"],
        "points": np.select(
            [
                df["result"] == "A",
                df["result"] == "D"
            ],
            [3, 1],
            default=0
        )
    })

    equipos = pd.concat(
        [locales, visitantes],
        ignore_index=True
    )

    referencias = {}

    for temporada, grupo in equipos.groupby("season"):

        resumen = grupo.groupby("team_id").agg(
            partidos=("points", "count"),
            puntos=("points", "sum")
        )

        # Utilizar solo temporadas completas

        if len(resumen) != 22:
            continue

        if not resumen["partidos"].eq(42).all():
            continue

        resumen["puntos_pp"] = (
            resumen["puntos"] /
            resumen["partidos"]
        )

        inicio = int(temporada.split("/")[0]) + 1

        siguiente = f"{inicio}/{(inicio + 1) % 100:02d}"

        fecha_fin = grupo["date"].max().normalize()

        for equipo, fila in resumen.iterrows():

            referencias[(siguiente, equipo)] = {
                "puntos_pp": fila["puntos_pp"],
                "fecha_fin": fecha_fin
            }

    return referencias

def calcular_elo(partidos, segunda=None):

    df = partidos.sort_values("date").copy()

    if df["date"].isna().any():
        raise ValueError("Existen partidos sin fecha")

    referencias = (
        preparar_referencias_segunda(segunda)
        if segunda is not None
        else {}
    )

    ratings = {}
    registros = []

    temporada_actual = None

    promovidos_temporada = set()
    partidos_temporada = {}

    historial_ascensos = []

    for fecha, grupo in df.groupby(
        df["date"].dt.normalize(),
        sort=True
    ):

        temporadas = grupo["season"].unique()

        if len(temporadas) != 1:
            raise ValueError("Varias temporadas en una fecha")

        temporada = temporadas[0]

        # Detectar cambio de temporada

        if temporada != temporada_actual:

            # Recuperar los ratings finales de los
            # ascendidos de la temporada anterior

            for equipo in sorted(promovidos_temporada):

                if partidos_temporada.get(equipo) == 38:

                    historial_ascensos.append(
                        ratings[equipo]
                    )

            # Referencia de ascenso actualizada
            # exclusivamente con temporadas anteriores

            ancla_ascenso = (
                ELO_ASCENSO_BASE *
                ELO_ASCENSO_PESO_PRIOR +
                sum(historial_ascensos)
            ) / (
                ELO_ASCENSO_PESO_PRIOR +
                len(historial_ascensos)
            )

            promovidos_temporada = set()
            partidos_temporada = {}

            temporada_actual = temporada

        actualizaciones = {}

        for partido in grupo.itertuples(index=False):

            local = partido.home_team_id
            visitante = partido.away_team_id

            # Inicializar equipos al comenzar
            # su participacion en la temporada

            for equipo in [local, visitante]:

                if equipo not in partidos_temporada:

                    referencia = referencias.get(
                        (temporada, equipo)
                    )

                    if (
                        referencia is not None
                        and referencia["fecha_fin"] < fecha
                    ):

                        elo_estimado = (
                            ancla_ascenso +
                            ELO_ASCENSO_PENDIENTE * (
                                referencia["puntos_pp"] -
                                ELO_ASCENSO_PPG_REF
                            )
                        )

                        elo_estimado = float(
                            np.clip(
                                elo_estimado,
                                1300,
                                1550
                            )
                        )

                        if equipo in ratings:

                            peso = ELO_ASCENSO_PESO_PREVIO

                            ratings[equipo] = (
                                peso * ratings[equipo] +
                                (1 - peso) * elo_estimado
                            )

                        else:

                            ratings[equipo] = elo_estimado

                        promovidos_temporada.add(equipo)

                partidos_temporada[equipo] = (
                    partidos_temporada.get(equipo, 0) + 1
                )

            # Ratings anteriores al encuentro

            elo_local = ratings.get(
                local, ELO_INICIAL
            )

            elo_visitante = ratings.get(
                visitante, ELO_INICIAL
            )

            esperado_local = 1 / (
                1 + 10 ** (
                    (
                        elo_visitante -
                        elo_local -
                        ELO_VENTAJA_LOCAL
                    ) / 400
                )
            )

            registros.append({
                "match_id": partido.match_id,
                "home_elo": elo_local,
                "away_elo": elo_visitante,
                "elo_diff": elo_local - elo_visitante
            })

            valores_resultado = {
                "H": 1,
                "D": 0.5,
                "A": 0
            }

            if partido.result not in valores_resultado:
                raise ValueError("Resultado no valido")

            resultado_local = valores_resultado[
                partido.result
            ]

            cambio = ELO_K * (
                resultado_local - esperado_local
            )

            actualizaciones[local] = (
                actualizaciones.get(local, 0) +
                cambio
            )

            actualizaciones[visitante] = (
                actualizaciones.get(visitante, 0) -
                cambio
            )

        # Actualizar Elo al finalizar la fecha

        for equipo, cambio in actualizaciones.items():

            ratings[equipo] = (
                ratings.get(equipo, ELO_INICIAL) +
                cambio
            )

    return pd.DataFrame(registros), ratings

def calcular_diferencias(dataset):

    df = dataset.copy()

    for variable in VARIABLES_DIFERENCIA:

        df[f"diff_{variable}"] = (
            df[f"home_{variable}"] -
            df[f"away_{variable}"]
        )

    return df

def construir_dataset_features(partidos, segunda):

    partidos, equipos = preparar_partidos_equipos(
        partidos
    )

    # Variables de rendimiento

    equipos = calcular_forma_reciente(equipos)

    equipos = calcular_rendimiento_acumulado(
        equipos
    )

    equipos = calcular_estadisticas_avanzadas(
        equipos
    )

    equipos = calcular_descanso(equipos)

    # Elo convencional

    elo_partidos, _ = calcular_elo(
        partidos
    )

    # Elo ajustado por ascenso

    elo_ajustado, _ = calcular_elo(
        partidos, segunda
    )

    elo_ajustado = elo_ajustado.rename(columns={
        "home_elo": "home_elo_adjusted",
        "away_elo": "away_elo_adjusted",
        "elo_diff": "elo_diff_adjusted"
    })

    # Separar perspectivas

    locales = equipos[
        equipos["venue"] == "Home"
    ][["match_id"] + FEATURES_EQUIPO].copy()

    visitantes = equipos[
        equipos["venue"] == "Away"
    ][["match_id"] + FEATURES_EQUIPO].copy()

    locales = locales.rename(columns={
        columna: f"home_{columna}"
        for columna in FEATURES_EQUIPO
    })

    visitantes = visitantes.rename(columns={
        columna: f"away_{columna}"
        for columna in FEATURES_EQUIPO
    })

    # Informacion original

    dataset = partidos[[
        "match_id",
        "season",
        "date",
        "home_team_id",
        "away_team_id",
        "home_goals",
        "away_goals",
        "result"
    ]].copy()

    # Integrar todas las variables

    for tabla in [
        locales,
        visitantes,
        elo_partidos,
        elo_ajustado
    ]:

        dataset = dataset.merge(
            tabla,
            on="match_id",
            how="left",
            validate="one_to_one"
        )

    dataset = calcular_diferencias(dataset)

    # Validaciones

    if len(dataset) != len(partidos):
        raise ValueError("Ha cambiado el numero de partidos")

    columnas_elo = (
        FEATURES_ELO + FEATURES_ELO_AJUSTADO
    )

    if dataset[columnas_elo].isna().any().any():
        raise ValueError("Existen ratings Elo nulos")

    return dataset, equipos

def validar_ausencia_leakage(partidos, segunda):

    original, _ = construir_dataset_features(
        partidos, segunda
    )

    modificados = partidos.copy().reset_index(
        drop=True
    )

    # 1. Seleccionar un partido del historico

    indice = len(modificados) // 2

    fecha = pd.Timestamp(
        modificados.loc[indice, "date"]
    ).normalize()

    # 2. Cambiar artificialmente su resultado

    if modificados.loc[indice, "result"] == "H":

        modificados.loc[indice, "home_goals"] = 0
        modificados.loc[indice, "away_goals"] = 1
        modificados.loc[indice, "result"] = "A"

    else:

        modificados.loc[indice, "home_goals"] = 1
        modificados.loc[indice, "away_goals"] = 0
        modificados.loc[indice, "result"] = "H"

    # 3. Modificar las estadisticas avanzadas

    columnas_modificar = [
        "home_xg",
        "away_xg",
        "home_shots",
        "away_shots",
        "home_shots_on_target",
        "away_shots_on_target"
    ]

    for columna in columnas_modificar:

        valor = modificados.loc[indice, columna]

        if pd.isna(valor):

            modificados.loc[indice, columna] = 1

        else:

            modificados.loc[indice, columna] = valor + 1

    # 4. Reconstruir el dataset predictivo

    nuevo, _ = construir_dataset_features(
        modificados, segunda
    )

    # 5. Seleccionar los partidos hasta esa fecha

    mascara = (
        original["date"].dt.normalize() <= fecha
    )

    # 6. Comprobar que las features no han cambiado

    pd.testing.assert_frame_equal(
        original.loc[mascara, FEATURE_COLUMNS],
        nuevo.loc[mascara, FEATURE_COLUMNS]
    )

    print("[OK] Prueba de ausencia de data leakage")

def integrar_temporada_actual(
    historical,
    segunda,
    dataset_historico
):

    current = pd.read_csv(
        PROCESSED_DIR / "matches_current.csv",
        parse_dates=["date"]
    )

    jugados = current[
        current["played"] == True
    ].copy()

    pendientes = current[
        current["played"] == False
    ].copy()

    if len(jugados) + len(pendientes) != len(current):
        raise ValueError("Estados de partido incorrectos")

    columnas = [
        "season",
        "date",
        "home_team_id",
        "away_team_id",
        "home_goals",
        "away_goals",
        "result",
        "home_xg",
        "away_xg",
        "home_shots",
        "away_shots",
        "home_shots_on_target",
        "away_shots_on_target"
    ]

    # Unir partidos con resultado conocido

    combinado = pd.concat(
        [
            historical[columnas],
            jugados[columnas]
        ],
        ignore_index=True
    )

    dataset_total, _ = construir_dataset_features(
        combinado, segunda
    )

    temporadas_actuales = current["season"].unique()

    if len(temporadas_actuales) != 1:
        raise ValueError("Temporada actual incorrecta")

    temporada_actual = temporadas_actuales[0]

    mascara_actual = (
        dataset_total["season"] == temporada_actual
    )

    features_actuales = dataset_total[
        mascara_actual
    ].copy()

    historico_recalculado = dataset_total[
        ~mascara_actual
    ].copy()

    # Verificar que incorporar la temporada actual
    # no altera ninguna variable del historico

    pd.testing.assert_frame_equal(
        dataset_historico[FEATURE_COLUMNS]
        .reset_index(drop=True),

        historico_recalculado[FEATURE_COLUMNS]
        .reset_index(drop=True),

        check_dtype=False
    )

    print("\n--- INTEGRACION TEMPORADA ACTUAL ---\n")

    print(f"Partidos historicos: {len(historical)}")
    print(f"Partidos actuales jugados: {len(jugados)}")
    print(f"Partidos pendientes: {len(pendientes)}")
    print(f"Total partidos conocidos: {len(dataset_total)}")

    print(
        "[OK] La temporada actual no altera "
        "las features historicas"
    )

    features_actuales.to_csv(
        PROCESSED_DIR / "features_current_played.csv",
        index=False
    )

    print("[OK] features_current_played.csv generado")

    return dataset_total, current

def guardar_ranking_elo_actual(
    dataset_total,
    segunda,
    current
):

    _, ratings_base = calcular_elo(
        dataset_total
    )

    _, ratings_ajustados = calcular_elo(
        dataset_total, segunda
    )

    equipos_actuales = (
        set(current["home_team_id"]) |
        set(current["away_team_id"])
    )

    registros = []

    for equipo in sorted(equipos_actuales):

        elo = ratings_base.get(
            equipo, ELO_INICIAL
        )

        elo_ajustado = ratings_ajustados.get(
            equipo, ELO_INICIAL
        )

        registros.append({
            "team_id": equipo,
            "elo": elo,
            "elo_adjusted": elo_ajustado,
            "elo_adjustment": elo_ajustado - elo
        })

    ranking = pd.DataFrame(registros)

    teams = pd.read_csv(
        PROCESSED_DIR / "teams.csv"
    )

    ranking = ranking.merge(
        teams[["team_id", "team_name"]],
        on="team_id",
        how="left",
        validate="one_to_one"
    )

    ranking = ranking.sort_values(
        "elo_adjusted",
        ascending=False
    ).reset_index(drop=True)

    ranking["rank"] = ranking.index + 1

    print("\n--- RANKING ELO ACTUAL ---\n")

    print(ranking[[
        "rank",
        "team_name",
        "elo",
        "elo_adjusted",
        "elo_adjustment"
    ]].round(2).to_string(index=False))

    ranking.to_csv(
        PROCESSED_DIR / "ratings_elo_current.csv",
        index=False
    )

    print("\n[OK] ratings_elo_current.csv generado")

    return ranking

def main():

    print("=" * 60)
    print("LALIGA - FEATURE ENGINEERING")
    print("=" * 60)

    historical = pd.read_csv(
        PROCESSED_DIR / "historical_primera.csv",
        parse_dates=["date"]
    )

    segunda = pd.read_csv(
        PROCESSED_DIR / "historical_segunda.csv",
        parse_dates=["date"]
    )

    dataset, equipos = construir_dataset_features(
        historical, segunda
    )

    print("\n--- DATASET DE FEATURES ---\n")

    print(f"Partidos originales: {len(historical)}")
    print(f"Observaciones de equipos: {len(equipos)}")
    print(f"Partidos finales: {len(dataset)}")
    print(f"Columnas totales: {dataset.shape[1]}")
    print(f"Variables predictivas: {len(FEATURE_COLUMNS)}")

    print("\n--- VALIDACION TEMPORAL ---\n")

    for ventana in VENTANAS:

        columnas = [
            f"{variable}_last{ventana}"
            for variable in VARIABLES_BASE
        ]

        insuficientes = (
            equipos["previous_matches"] < ventana
        )

        if not equipos.loc[
            insuficientes, columnas
        ].isna().all().all():

            raise ValueError(
                f"Posible data leakage: ventana {ventana}"
            )

        if equipos.loc[
            ~insuficientes, columnas
        ].isna().any().any():

            raise ValueError(
                f"Valores ausentes inesperados: ventana {ventana}"
            )

        print(f"[OK] Ventana de {ventana} partidos")

        # Validar dias de descanso

    primeros_partidos = equipos["previous_matches"] == 0

    if not equipos.loc[
        primeros_partidos, "days_rest"
    ].isna().all():

        raise ValueError(
            "Descanso incorrecto en primeros partidos"
        )

    if equipos.loc[
        ~primeros_partidos, "days_rest"
    ].isna().any():

        raise ValueError(
            "Faltan dias de descanso"
        )

    print("[OK] Dias de descanso validados")

    validar_ausencia_leakage(historical, segunda)

    # Cobertura de las variables

    print("\n--- COBERTURA DE FEATURES ---\n")

    cobertura = pd.DataFrame({
        "Disponibles": dataset[FEATURE_COLUMNS].count(),
        "Nulos": dataset[FEATURE_COLUMNS].isna().sum(),
        "Cobertura (%)": (
            dataset[FEATURE_COLUMNS].notna().mean() * 100
        ).round(2)
    })

    print(cobertura.to_string())

    # Comprobar un equipo concreto

    ejemplo = equipos[
        (equipos["team_id"] == "fc_barcelona") &
        (equipos["season"] == "2025/26")
    ].head(12)

    print("\n--- EJEMPLO FC BARCELONA ---\n")

    print(ejemplo[[
        "date",
        "previous_matches",
        "goals",
        "points",
        "goals_last5",
        "points_last5"
    ]].to_string(index=False))

    print("\n--- ESTADISTICAS AVANZADAS FC BARCELONA ---\n")

    print(ejemplo[[
        "date",
        "previous_matches",
        "days_rest",
        "xg",
        "xg_last5",
        "xga_last5",
        "shots_last5",
        "shots_on_target_last5"
    ]].to_string(
    index=False,
    float_format=lambda x: f"{x:.2f}"
))

    # Calcular ranking Elo al finalizar el historico

    partidos_elo, ratings = calcular_elo(
        dataset
    )

    ranking_elo = pd.DataFrame(
        list(ratings.items()),
        columns=["team_id", "elo"]
    )

    teams = pd.read_csv(
        PROCESSED_DIR / "teams.csv"
    )

    ranking_elo = ranking_elo.merge(
        teams[[
            "team_id",
            "team_name",
            "current_laliga"
        ]],
        on="team_id",
        how="left",
        validate="one_to_one"
    )

    ranking_elo = ranking_elo.sort_values(
        "elo",
        ascending=False
    ).reset_index(drop=True)

    ranking_elo["rank"] = (
        ranking_elo.index + 1
    )

    print("\n--- RANKING ELO HISTORICO ---\n")

    print(ranking_elo[[
        "rank",
        "team_name",
        "elo",
        "current_laliga"
    ]].round(2).to_string(index=False))

    ranking_elo.to_csv(
        PROCESSED_DIR / "ratings_elo.csv",
        index=False
    )

    print("\n[OK] ratings_elo.csv generado")

    # Guardar dataset

    dataset.to_csv(
        PROCESSED_DIR / "features_matches.csv",
        index=False
    )

    print("\n[OK] features_matches.csv generado")

    dataset_total, current = integrar_temporada_actual(
        historical,
        segunda,
        dataset
    )

    guardar_ranking_elo_actual(
        dataset_total,
        segunda,
        current
    )



if __name__ == "__main__":
    main()