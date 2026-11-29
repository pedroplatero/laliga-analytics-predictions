import pandas as pd
import numpy as np

from itertools import product

from src import prediction as pred


def crear_configuraciones():

    configs = []

    # 1. Poisson: 6 configuraciones

    for ajustado, alpha in product(
        [False, True],
        [0.01, 0.1, 1.0]
    ):

        configs.append({
            "family": "Poisson",
            "name": f"Poisson | adjusted={ajustado} | alpha={alpha}",
            "adjusted": ajustado,
            "alpha": alpha
        })

    # 2. Regresion logistica: 6 configuraciones

    for ampliado, C in product(
        [False, True],
        [0.01, 0.1, 1.0]
    ):

        configs.append({
            "family": "Logistica",
            "name": f"Logistica | expanded={ampliado} | C={C}",
            "expanded": ampliado,
            "C": C
        })

    # 3. Random Forest: 4 configuraciones

    for ampliado, profundidad in product(
        [False, True],
        [3, 6]
    ):

        configs.append({
            "family": "Random Forest",
            "name": f"RF | expanded={ampliado} | depth={profundidad}",
            "expanded": ampliado,
            "params": {
                "model__max_depth": profundidad,
                "model__min_samples_leaf": (
                    30 if profundidad == 3 else 15
                )
            }
        })

    # 4. XGBoost: 4 configuraciones

    for ampliado, profundidad in product(
        [False, True],
        [2, 3]
    ):

        configs.append({
            "family": "XGBoost",
            "name": f"XGB | expanded={ampliado} | depth={profundidad}",
            "expanded": ampliado,
            "params": {
                "max_depth": profundidad,
                "n_estimators": (
                    120 if profundidad == 2 else 250
                ),
                "min_child_weight": (
                    20 if profundidad == 2 else 10
                )
            }
        })

    return configs

def entrenar_y_predecir(config, train, validation):

    familia = config["family"]

    # Poisson

    if familia == "Poisson":

        modelos = pred.entrenar_poisson(
            train,
            ajustado=config["adjusted"],
            alpha=config["alpha"]
        )

        probabilidades, lh, la = pred.predecir_poisson(
            modelos, validation
        )

        return probabilidades, lh, la

    # Regresion logistica

    if familia == "Logistica":

        modelos = pred.entrenar_logistica(
            train,
            ampliado=config["expanded"],
            ajustado=True,
            C=config["C"]
        )

        probabilidades = pred.predecir_logistica(
            modelos, validation
        )

        return probabilidades, None, None

    # Modelos basados en arboles

    features = pred.seleccionar_features_logistica(
        ampliado=config["expanded"],
        ajustado=True
    )

    X_train = train[features]

    mapa_clases = {
        clase: indice
        for indice, clase in enumerate(pred.CLASSES)
    }

    y_train = train["result"].map(
        mapa_clases
    ).astype(int)

    if familia == "Random Forest":

        modelo = pred.crear_random_forest()

    elif familia == "XGBoost":

        modelo = pred.crear_xgboost()

    else:

        raise ValueError("Familia desconocida")

    # Actualizar hiperparametros

    modelo.set_params(**config["params"])

    modelo.fit(X_train, y_train)

    modelos = {
        "model": modelo,
        "features": features
    }

    probabilidades = pred.predecir_modelo_arboles(
        modelos, validation
    )

    return probabilidades, None, None

def generar_folds(dataset):

    temporadas = pred.TRAIN_SEASONS

    folds = []

    for i in range(2, len(temporadas)):

        temporadas_train = temporadas[:i]

        temporada_val = temporadas[i]

        train = dataset[
            dataset["season"].isin(
                temporadas_train
            )
        ].copy()

        validation = dataset[
            dataset["season"] == temporada_val
        ].copy()

        if train.empty or validation.empty:

            raise ValueError("Fold vacio")

        if train["date"].max() >= validation["date"].min():

            raise ValueError(
                "Solapamiento temporal"
            )

        folds.append({
            "name": temporada_val,
            "train": train,
            "validation": validation
        })

    return folds

def ejecutar_busqueda(configs, folds):

    resultados = []

    total = len(configs) * len(folds)

    contador = 0

    # Evaluar baseline en cada fold

    for fold in folds:

        train = fold["train"]
        validation = fold["validation"]

        prob = pred.predecir_baseline(
            train, validation
        )

        metricas = pred.evaluar_modelo(
            "Baseline frecuencias",
            validation,
            prob
        )

        metricas["Familia"] = "Baseline"
        metricas["Fold"] = fold["name"]

        resultados.append(metricas)

    # Evaluar todas las configuraciones

    for config in configs:

        for fold in folds:

            train = fold["train"]
            validation = fold["validation"]

            prob, lh, la = entrenar_y_predecir(
                config,
                train,
                validation
            )

            metricas = pred.evaluar_modelo(
                config["name"],
                validation,
                prob,
                lh,
                la
            )

            metricas["Familia"] = config["family"]

            metricas["Fold"] = fold["name"]

            resultados.append(metricas)

            contador += 1

            print(
                f"[{contador}/{total}] "
                f"{config['name']} | "
                f"{fold['name']} | "
                f"Log Loss: {metricas['Log Loss']:.4f}",
                flush=True
            )

    return pd.DataFrame(resultados)

def resumir_resultados(resultados):

    resumen = resultados.groupby(
        ["Familia", "Modelo"],
        as_index=False
    ).agg(
        log_loss_mean=("Log Loss", "mean"),
        log_loss_std=("Log Loss", "std"),
        log_loss_min=("Log Loss", "min"),
        log_loss_max=("Log Loss", "max"),
        accuracy_mean=("Accuracy (%)", "mean"),
        brier_mean=("Brier Score", "mean"),
        folds=("Fold", "count")
    )

    resumen = resumen.sort_values(
        "log_loss_mean"
    ).reset_index(drop=True)

    return resumen


def seleccionar_mejores(resumen):

    candidatos = resumen[
        resumen["Familia"] != "Baseline"
    ]

    mejores = (
        candidatos
        .sort_values("log_loss_mean")
        .groupby("Familia", sort=False)
        .head(1)
        .reset_index(drop=True)
    )

    return mejores

def evaluar_mejores(
    mejores,
    configs,
    train,
    validation
):

    mapa_configs = {
        config["name"]: config
        for config in configs
    }

    resultados = []

    for fila in mejores.itertuples(index=False):

        config = mapa_configs[fila.Modelo]

        probabilidades, lh, la = entrenar_y_predecir(
            config,
            train,
            validation
        )

        metricas = pred.evaluar_modelo(
            config["name"],
            validation,
            probabilidades,
            lh,
            la
        )

        metricas["Familia"] = config["family"]

        metricas["CV Log Loss"] = fila.log_loss_mean

        metricas["CV Std"] = fila.log_loss_std

        resultados.append(metricas)

    return pd.DataFrame(
        resultados
    ).sort_values("Log Loss")

def main():

    print("=" * 60)
    print("LALIGA - OPTIMIZACION DE MODELOS")
    print("=" * 60)

    dataset = pred.cargar_dataset()

    train, validation, test = pred.dividir_dataset(
        dataset
    )

    configs = crear_configuraciones()

    folds = generar_folds(train)

    print("\n--- CONFIGURACION DE LA BUSQUEDA ---\n")

    print(f"Configuraciones: {len(configs)}")
    print(f"Folds temporales: {len(folds)}")
    print(f"Experimentos: {len(configs) * len(folds)}")
    print(f"Test reservado: {len(test)}")

    print("\n--- FOLDS TEMPORALES ---\n")

    for fold in folds:

        print(
            f"{fold['name']} | "
            f"Train: {len(fold['train'])} | "
            f"Validation: {len(fold['validation'])}"
        )

    # Busqueda de hiperparametros

    resultados = ejecutar_busqueda(
        configs, folds
    )

    resumen = resumir_resultados(resultados)

    mejores = seleccionar_mejores(resumen)

    print("\n--- RANKING VALIDACION CRUZADA ---\n")

    print(
        resumen.round(4).to_string(index=False)
    )

    print("\n--- MEJORES CONFIGURACIONES ---\n")

    print(
        mejores.round(4).to_string(index=False)
    )

    # Evaluacion en 2024/25

    comparacion = evaluar_mejores(
        mejores,
        configs,
        train,
        validation
    )

    print("\n--- MODELOS OPTIMIZADOS 2024/25 ---\n")

    print(
        comparacion.round(4).to_string(index=False)
    )

    # Guardar resultados

    resultados.to_csv(
        pred.PROCESSED_DIR /
        "hyperparameter_cv_results.csv",
        index=False
    )

    resumen.to_csv(
        pred.PROCESSED_DIR /
        "hyperparameter_cv_summary.csv",
        index=False
    )

    mejores.to_csv(
        pred.PROCESSED_DIR /
        "best_hyperparameters.csv",
        index=False
    )

    comparacion.to_csv(
        pred.PROCESSED_DIR /
        "optimized_models_validation.csv",
        index=False
    )

    print("\n[OK] Optimizacion completada")
    print("[OK] Resultados guardados")
    print("[OK] Test reservado sin evaluar")


if __name__ == "__main__":
    main()
