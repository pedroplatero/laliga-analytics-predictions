import pandas as pd


def calcular_clasificacion(partidos, equipos):

    # 1. Conservar solamente los partidos finalizados

    df = partidos[partidos["played"]].copy()

    if df[["home_goals", "away_goals"]].isna().any().any():
        raise ValueError("Hay partidos finalizados sin marcador")

    # 2. Calcular estadisticas de los equipos locales

    locales = pd.DataFrame({
        "team_id": df["home_team_id"],
        "played": 1,
        "won": (df["home_goals"] > df["away_goals"]).astype(int),
        "drawn": (df["home_goals"] == df["away_goals"]).astype(int),
        "lost": (df["home_goals"] < df["away_goals"]).astype(int),
        "goals_for": df["home_goals"],
        "goals_against": df["away_goals"]
    })

    # 3. Calcular estadisticas de los equipos visitantes

    visitantes = pd.DataFrame({
        "team_id": df["away_team_id"],
        "played": 1,
        "won": (df["away_goals"] > df["home_goals"]).astype(int),
        "drawn": (df["away_goals"] == df["home_goals"]).astype(int),
        "lost": (df["away_goals"] < df["home_goals"]).astype(int),
        "goals_for": df["away_goals"],
        "goals_against": df["home_goals"]
    })

    # 4. Concatenar locales y visitantes

    clasificacion = pd.concat(
        [locales, visitantes],
        ignore_index=True
    )

    # 5. Agrupar las estadisticas por equipo

    clasificacion = (
        clasificacion.groupby("team_id")
        .sum()
        .reindex(list(equipos), fill_value=0)
        .reset_index()
    )

    # 6. Calcular puntos y diferencia de goles

    clasificacion["points"] = (
        clasificacion["won"] * 3 +
        clasificacion["drawn"]
    )

    clasificacion["goal_difference"] = (
        clasificacion["goals_for"] -
        clasificacion["goals_against"]
    )

    # 7. Ordenar provisionalmente la clasificacion

    clasificacion = clasificacion.sort_values(
        ["points", "goal_difference", "goals_for", "team_id"],
        ascending=[False, False, False, True]
    ).reset_index(drop=True)

    return clasificacion
