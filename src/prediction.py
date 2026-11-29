from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier 
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from src.features import FEATURES_EQUIPO

import pandas as pd
import numpy as np

from pathlib import Path
from scipy.stats import poisson, skellam

from sklearn.metrics import accuracy_score, log_loss
from sklearn.metrics import mean_absolute_error
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline

from src.features import FEATURE_COLUMNS


BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"

TRAIN_SEASONS = [
    "2019/20",
    "2020/21",
    "2021/22",
    "2022/23",
    "2023/24"
]

VALIDATION_SEASON = "2024/25"

TEST_SEASON = "2025/26"

CLASSES = ["A", "D", "H"]

def cargar_dataset():

    dataset = pd.read_csv(
        PROCESSED_DIR / "features_matches.csv",
        parse_dates=["date"]
    )

    dataset = dataset.sort_values(
        "date"
    ).reset_index(drop=True)

    faltantes = set(FEATURE_COLUMNS) - set(dataset.columns)

    if faltantes:
        raise ValueError(f"Faltan features: {faltantes}")

    if not dataset["result"].isin(CLASSES).all():
        raise ValueError("Resultados incorrectos")

    if dataset[["home_goals", "away_goals"]].isna().any().any():
        raise ValueError("Existen marcadores ausentes")

    return dataset


def dividir_dataset(dataset):

    train = dataset[
        dataset["season"].isin(TRAIN_SEASONS)
    ].copy()

    validation = dataset[
        dataset["season"] == VALIDATION_SEASON
    ].copy()

    test = dataset[
        dataset["season"] == TEST_SEASON
    ].copy()

    if any(df.empty for df in [train, validation, test]):
        raise ValueError("Alguna particion esta vacia")

    if not train["date"].max() < validation["date"].min():
        raise ValueError("Solapamiento entrenamiento-validacion")

    if not validation["date"].max() < test["date"].min():
        raise ValueError("Solapamiento validacion-test")

    if len(train) + len(validation) + len(test) != len(dataset):
        raise ValueError("Partidos sin asignar")

    return train, validation, test

def predecir_baseline(train, datos):

    frecuencias = (
        train["result"]
        .value_counts(normalize=True)
        .reindex(CLASSES, fill_value=0)
    )

    probabilidades = np.tile(
        frecuencias.to_numpy(),
        (len(datos), 1)
    )

    return pd.DataFrame(
        probabilidades,
        columns=CLASSES,
        index=datos.index
    )

def probabilidades_poisson(
    lambda_home,
    lambda_away,
    index=None
):

    lambda_home = np.asarray(lambda_home, dtype=float)
    lambda_away = np.asarray(lambda_away, dtype=float)

    prob_away = skellam.cdf(
        -1, lambda_home, lambda_away
    )

    prob_draw = skellam.pmf(
        0, lambda_home, lambda_away
    )

    prob_home = skellam.sf(
        0, lambda_home, lambda_away
    )

    probabilidades = np.column_stack([
        prob_away,
        prob_draw,
        prob_home
    ])

    if not np.isfinite(probabilidades).all():
        raise ValueError("Probabilidades no validas")

    if (probabilidades < 0).any():
        raise ValueError("Probabilidades negativas")

    if not np.allclose(probabilidades.sum(axis=1), 1):
        raise ValueError("Las probabilidades no suman 1")

    return pd.DataFrame(
        probabilidades,
        columns=CLASSES,
        index=index
    )

def predecir_poisson_global(train, datos):

    media_local = train["home_goals"].mean()

    media_visitante = train["away_goals"].mean()

    lambda_home = np.full(
        len(datos), media_local
    )

    lambda_away = np.full(
        len(datos), media_visitante
    )

    probabilidades = probabilidades_poisson(
        lambda_home,
        lambda_away,
        index=datos.index
    )

    return probabilidades, lambda_home, lambda_away

def predecir_poisson_global(train, datos):

    media_local = train["home_goals"].mean()

    media_visitante = train["away_goals"].mean()

    lambda_home = np.full(
        len(datos), media_local
    )

    lambda_away = np.full(
        len(datos), media_visitante
    )

    probabilidades = probabilidades_poisson(
        lambda_home,
        lambda_away,
        index=datos.index
    )

    return probabilidades, lambda_home, lambda_away

POISSON_VARIABLES = [
    "goals_last5",
    "goals_against_last5",
    "goals_season",
    "goals_against_season",
    "goals_venue",
    "goals_against_venue",
    "previous_matches",
    "previous_venue_matches"
]

POISSON_FEATURES = [
    f"{lado}_{variable}"
    for lado in ["home", "away"]
    for variable in POISSON_VARIABLES
]


def seleccionar_features_poisson(ajustado=False):

    columna_elo = (
        "elo_diff_adjusted"
        if ajustado
        else "elo_diff"
    )

    return POISSON_FEATURES + [columna_elo]

def crear_pipeline_poisson(alpha=0.1):

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            PoissonRegressor(
                alpha=alpha,
                max_iter=1000
            )
        )
    ])

def entrenar_poisson(
    train,
    ajustado=False,
    alpha=0.1
):

    features = seleccionar_features_poisson(
        ajustado
    )

    X_train = train[features]

    y_home = train["home_goals"]

    y_away = train["away_goals"]

    modelo_home = crear_pipeline_poisson(alpha)

    modelo_away = crear_pipeline_poisson(alpha)

    modelo_home.fit(X_train, y_home)

    modelo_away.fit(X_train, y_away)

    return {
        "home": modelo_home,
        "away": modelo_away,
        "features": features
    }


def predecir_poisson(modelos, datos):

    X = datos[modelos["features"]]

    lambda_home = modelos["home"].predict(X)

    lambda_away = modelos["away"].predict(X)

    probabilidades = probabilidades_poisson(
        lambda_home,
        lambda_away,
        index=datos.index
    )

    return probabilidades, lambda_home, lambda_away

def evaluar_modelo(
    nombre,
    datos,
    probabilidades,
    lambda_home=None,
    lambda_away=None
):

    y_real = datos["result"]

    probabilidades = probabilidades[CLASSES]

    y_pred = probabilidades.idxmax(axis=1)

    accuracy = accuracy_score(
        y_real,
        y_pred
    )

    loss = log_loss(
        y_real,
        probabilidades,
        labels=CLASSES
    )

    # Brier Score multiclase

    y_onehot = np.column_stack([
        (y_real == clase).astype(int)
        for clase in CLASSES
    ])

    brier = np.mean(
        np.sum(
            (probabilidades.to_numpy() - y_onehot) ** 2,
            axis=1
        )
    )

    resultado = {
        "Modelo": nombre,
        "Accuracy (%)": accuracy * 100,
        "Log Loss": loss,
        "Brier Score": brier,
        "MAE Local": np.nan,
        "MAE Visitante": np.nan
    }

    if lambda_home is not None:

        resultado["MAE Local"] = mean_absolute_error(
            datos["home_goals"],
            lambda_home
        )

    if lambda_away is not None:

        resultado["MAE Visitante"] = mean_absolute_error(
            datos["away_goals"],
            lambda_away
        )

    return resultado

def seleccionar_features_logistica(
    ampliado=True,
    ajustado=True
):

    if not ampliado:
        return seleccionar_features_poisson(
            ajustado=ajustado
        )

    variables = [
        variable
        for variable in FEATURES_EQUIPO
        if not variable.startswith(("xg_", "xga_"))
    ]

    features = [
        f"{lado}_{variable}"
        for lado in ["home", "away"]
        for variable in variables
    ]

    columna_elo = (
        "elo_diff_adjusted"
        if ajustado
        else "elo_diff"
    )

    return features + [columna_elo]


def crear_pipeline_logistica(C=1.0):

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            LogisticRegression(
                C=C,
                solver="lbfgs",
                max_iter=2000,
                random_state=42
            )
        )
    ])


def entrenar_logistica(
    train,
    ampliado=True,
    ajustado=True,
    C=1.0
):

    features = seleccionar_features_logistica(
        ampliado=ampliado,
        ajustado=ajustado
    )

    X_train = train[features]

    y_train = train["result"]

    modelo = crear_pipeline_logistica(C)

    modelo.fit(X_train, y_train)

    return {
        "model": modelo,
        "features": features
    }


def predecir_logistica(modelos, datos):

    X = datos[modelos["features"]]

    modelo = modelos["model"]

    probabilidades = modelo.predict_proba(X)

    probabilidades = pd.DataFrame(
        probabilidades,
        columns=modelo.classes_,
        index=datos.index
    )

    probabilidades = probabilidades[CLASSES]

    if not np.isfinite(probabilidades).all().all():
        raise ValueError("Probabilidades no validas")

    if not np.allclose(
        probabilidades.sum(axis=1), 1
    ):
        raise ValueError("Las probabilidades no suman 1")

    return probabilidades

def evaluar_clases(nombre, datos, probabilidades):

    y_real = datos["result"]

    y_pred = probabilidades.idxmax(axis=1)

    # Matriz de confusion

    matriz = pd.crosstab(
        y_real,
        y_pred,
        rownames=["Real"],
        colnames=["Prediccion"]
    ).reindex(
        index=["H", "D", "A"],
        columns=["H", "D", "A"],
        fill_value=0
    )

    print(f"\n--- MATRIZ DE CONFUSION: {nombre} ---\n")

    print(matriz.to_string())

    # Metricas por clase

    print(f"\n--- METRICAS POR CLASE: {nombre} ---\n")

    print(classification_report(
        y_real,
        y_pred,
        labels=["H", "D", "A"],
        target_names=[
            "Victoria local",
            "Empate",
            "Victoria visitante"
        ],
        digits=4,
        zero_division=0
    ))

    # Comparacion de probabilidades y frecuencias

    print("\n--- DISTRIBUCION DE PROBABILIDADES ---\n")

    resumen = pd.DataFrame({
        "Frecuencia real (%)": (
            y_real.value_counts(normalize=True)
            .reindex(CLASSES, fill_value=0) * 100
        ),
        "Probabilidad media (%)": (
            probabilidades[CLASSES].mean() * 100
        ),
        "Predicciones (%)": (
            y_pred.value_counts(normalize=True)
            .reindex(CLASSES, fill_value=0) * 100
        )
    })

    print(resumen.round(2).to_string())

    return matriz

def crear_random_forest():

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),
        (
            "model",
            RandomForestClassifier(
                n_estimators=400,
                max_depth=6,
                min_samples_leaf=15,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1
            )
        )
    ])

def crear_xgboost():

    return XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        n_estimators=250,
        max_depth=3,
        learning_rate=0.03,
        min_child_weight=10,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2,
        tree_method="hist",
        random_state=42,
        n_jobs=4
    )

def entrenar_modelo_arboles(
    train,
    algoritmo,
    ampliado=True
):

    features = seleccionar_features_logistica(
        ampliado=ampliado,
        ajustado=True
    )

    X_train = train[features]

    # Codificar resultados como numeros

    mapa_clases = {
        clase: indice
        for indice, clase in enumerate(CLASSES)
    }

    y_train = train["result"].map(
        mapa_clases
    ).astype(int)

    # Seleccionar algoritmo

    if algoritmo == "random_forest":

        modelo = crear_random_forest()

    elif algoritmo == "xgboost":

        modelo = crear_xgboost()

    else:

        raise ValueError("Algoritmo desconocido")

    # Entrenamiento

    modelo.fit(X_train, y_train)

    return {
        "model": modelo,
        "features": features,
        "algorithm": algoritmo
    }

def predecir_modelo_arboles(modelos, datos):

    modelo = modelos["model"]

    X = datos[modelos["features"]]

    probabilidades = modelo.predict_proba(X)

    columnas = [
        CLASSES[int(clase)]
        for clase in modelo.classes_
    ]

    probabilidades = pd.DataFrame(
        probabilidades,
        columns=columnas,
        index=datos.index
    )

    probabilidades = probabilidades[CLASSES]

    valores = probabilidades.to_numpy()

    if not np.isfinite(valores).all():
        raise ValueError("Probabilidades no validas")

    if (valores < 0).any():
        raise ValueError("Probabilidades negativas")

    if not np.allclose(
        valores.sum(axis=1), 1
    ):
        raise ValueError("Las probabilidades no suman 1")

    return probabilidades


def main():

    print("=" * 60)
    print("LALIGA - MODELOS PREDICTIVOS")
    print("=" * 60)

    dataset = cargar_dataset()

    train, validation, test = dividir_dataset(
        dataset
    )

    print("\n--- DIVISION TEMPORAL ---\n")

    print(f"Entrenamiento: {len(train)}")
    print(f"Validacion: {len(validation)}")
    print(f"Test reservado: {len(test)}")

    resultados = []

    # 1. Baseline de frecuencias

    prob_baseline = predecir_baseline(
        train, validation
    )

    resultados.append(
        evaluar_modelo(
            "Baseline frecuencias",
            validation,
            prob_baseline
        )
    )

    # 2. Poisson global

    prob, lh, la = predecir_poisson_global(
        train, validation
    )

    resultados.append(
        evaluar_modelo(
            "Poisson global",
            validation,
            prob,
            lh,
            la
        )
    )

    # 3. Poisson con Elo convencional

    modelos_base = entrenar_poisson(
        train,
        ajustado=False
    )

    prob, lh, la = predecir_poisson(
        modelos_base,
        validation
    )

    resultados.append(
        evaluar_modelo(
            "Poisson dinamico Elo",
            validation,
            prob,
            lh,
            la
        )
    )

    # 4. Poisson con Elo ajustado

    modelos_ajustados = entrenar_poisson(
        train,
        ajustado=True
    )

    prob, lh, la = predecir_poisson(
        modelos_ajustados,
        validation
    )

    resultados.append(
        evaluar_modelo(
            "Poisson dinamico Elo ajustado",
            validation,
            prob,
            lh,
            la
        )
    )

    # 5. Modelos de regresion logistica

    configuraciones_logistica = [
        {
            "nombre": "Logistica reducida",
            "ampliado": False,
            "ajustado": True
        },
        {
            "nombre": "Logistica ampliada",
            "ampliado": True,
            "ajustado": False
        },
        {
            "nombre": "Logistica ampliada Elo ajustado",
            "ampliado": True,
            "ajustado": True
        }
    ]

    resultados_logistica = []

    predicciones_logistica = {}

    for config in configuraciones_logistica:

        nombre = config["nombre"]

        modelo_logistico = entrenar_logistica(
            train,
            ampliado=config["ampliado"],
            ajustado=config["ajustado"],
            C=1.0
        )

        prob_logistica = predecir_logistica(
            modelo_logistico,
            validation
        )

        metricas = evaluar_modelo(
            nombre,
            validation,
            prob_logistica
        )

        resultados.append(metricas)

        resultados_logistica.append(metricas)

        predicciones_logistica[nombre] = (
            prob_logistica
        )

        print(
            f"[OK] {nombre}: "
            f"{len(modelo_logistico['features'])} features"
        )

    # Identificar la mejor variante logistica

    mejor_logistica = min(
        resultados_logistica,
        key=lambda x: x["Log Loss"]
    )["Modelo"]

    prob_mejor_logistica = (
        predicciones_logistica[mejor_logistica]
    )
    # 6. Random Forest y XGBoost

    configuraciones_arboles = [
        ("Random Forest reducido", "random_forest", False),
        ("Random Forest ampliado", "random_forest", True),
        ("XGBoost reducido", "xgboost", False),
        ("XGBoost ampliado", "xgboost", True)
    ]

    diagnostico_arboles = []

    predicciones_arboles = {}

    for nombre, algoritmo, ampliado in configuraciones_arboles:

        modelos_arboles = entrenar_modelo_arboles(
            train,
            algoritmo=algoritmo,
            ampliado=ampliado
        )

        # Predicciones de entrenamiento

        prob_train = predecir_modelo_arboles(
            modelos_arboles,
            train
        )

        # Predicciones de validacion

        prob_val = predecir_modelo_arboles(
            modelos_arboles,
            validation
        )

        # Evaluar ambos conjuntos

        metricas_train = evaluar_modelo(
            nombre,
            train,
            prob_train
        )

        metricas_val = evaluar_modelo(
            nombre,
            validation,
            prob_val
        )

        resultados.append(metricas_val)

        # Diagnostico de sobreajuste

        diagnostico_arboles.append({
            "Modelo": nombre,
            "Features": len(modelos_arboles["features"]),
            "Log Loss Train": metricas_train["Log Loss"],
            "Log Loss Validation": metricas_val["Log Loss"],
            "Gap": (
                metricas_val["Log Loss"] -
                metricas_train["Log Loss"]
            ),
            "Accuracy Train (%)": metricas_train["Accuracy (%)"],
            "Accuracy Validation (%)": metricas_val["Accuracy (%)"]
        })

        predicciones_arboles[nombre] = prob_val

        print(
            f"[OK] {nombre}: "
            f"{len(modelos_arboles['features'])} features"
        )

    # Mostrar diagnostico

    diagnostico = pd.DataFrame(
        diagnostico_arboles
    ).sort_values("Log Loss Validation")

    print("\n--- DIAGNOSTICO DE OVERFITTING ---\n")

    print(
        diagnostico.round(4).to_string(index=False)
    )

    diagnostico.to_csv(
        PROCESSED_DIR / "model_overfitting.csv",
        index=False
    )


    # Comparacion de modelos

    comparacion = pd.DataFrame(
        resultados
    ).sort_values("Log Loss")

    print("\n--- RESULTADOS VALIDACION 2024/25 ---\n")

    print(
        comparacion.round(4).to_string(index=False)
    )

    comparacion.to_csv(
        PROCESSED_DIR / "model_comparison_validation.csv",
        index=False
    )

    # Ejemplos de predicciones

    ejemplos = validation[[
        "date",
        "home_team_id",
        "away_team_id",
        "home_goals",
        "away_goals",
        "result"
    ]].copy()

    ejemplos["lambda_home"] = lh
    ejemplos["lambda_away"] = la

    ejemplos["prob_home"] = prob["H"]
    ejemplos["prob_draw"] = prob["D"]
    ejemplos["prob_away"] = prob["A"]

    ejemplos["prediction"] = prob.idxmax(axis=1)

    ejemplos["correct"] = (
        ejemplos["prediction"] == ejemplos["result"]
    )

    print("\n--- EJEMPLOS DE PREDICCIONES ---\n")

    print(
        ejemplos.head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    ejemplos.to_csv(
        PROCESSED_DIR / "predictions_validation_poisson.csv",
        index=False
    )

    # Evaluacion por clases

    evaluar_clases(
        "Poisson dinamico Elo ajustado",
        validation,
        prob
    )

    evaluar_clases(
        mejor_logistica,
        validation,
        prob_mejor_logistica
    )

    # Guardar predicciones logisticas

    ejemplos_logistica = validation[[
        "date",
        "home_team_id",
        "away_team_id",
        "home_goals",
        "away_goals",
        "result"
    ]].copy()

    ejemplos_logistica["model"] = mejor_logistica

    ejemplos_logistica["prob_home"] = (
        prob_mejor_logistica["H"]
    )

    ejemplos_logistica["prob_draw"] = (
        prob_mejor_logistica["D"]
    )

    ejemplos_logistica["prob_away"] = (
        prob_mejor_logistica["A"]
    )

    ejemplos_logistica["prediction"] = (
        prob_mejor_logistica.idxmax(axis=1)
    )

    ejemplos_logistica["correct"] = (
        ejemplos_logistica["prediction"] ==
        ejemplos_logistica["result"]
    )

    ejemplos_logistica.to_csv(
        PROCESSED_DIR /
        "predictions_validation_logistic.csv",
        index=False
    )

    print("\n[OK] Predicciones logisticas generadas")

    print(
        f"Mejor variante logistica: {mejor_logistica}"
    )

        # Guardar predicciones de Random Forest y XGBoost

    registros_arboles = []

    for nombre, probabilidades in predicciones_arboles.items():

        registros = validation[[
            "date",
            "home_team_id",
            "away_team_id",
            "home_goals",
            "away_goals",
            "result"
        ]].copy()

        registros["model"] = nombre

        registros["prob_home"] = probabilidades["H"]
        registros["prob_draw"] = probabilidades["D"]
        registros["prob_away"] = probabilidades["A"]

        registros["prediction"] = (
            probabilidades.idxmax(axis=1)
        )

        registros["correct"] = (
            registros["prediction"] ==
            registros["result"]
        )

        registros_arboles.append(registros)

    predicciones_finales = pd.concat(
        registros_arboles,
        ignore_index=True
    )

    predicciones_finales.to_csv(
        PROCESSED_DIR / "predictions_validation_trees.csv",
        index=False
    )

    # Seleccionar la mejor variante de cada algoritmo

    for familia in ["Random Forest", "XGBoost"]:

        mejor_modelo = diagnostico[
            diagnostico["Modelo"].str.startswith(familia)
        ].iloc[0]["Modelo"]

        evaluar_clases(
            mejor_modelo,
            validation,
            predicciones_arboles[mejor_modelo]
        )

    print("\n[OK] Predicciones de arboles generadas")
    print("[OK] Diagnostico de overfitting generado")


    print("\n[OK] Comparacion de modelos generada")
    print("[OK] Predicciones de validacion generadas")
    print("[OK] Test reservado sin evaluar")


if __name__ == "__main__":
    main()