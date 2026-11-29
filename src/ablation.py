"""Comparacion temporal de modelos con y sin xG (sin evaluar el test)."""
import pandas as pd

from src import prediction as pred
from src import optimization as opt

VARIANTES = {
    "Sin xG": [],
    "xG last5": [5],
    "xG last5+10": [5, 10],
}


def columnas_xg(ventanas):
    return [
        f"{lado}_{variable}_last{ventana}"
        for lado in ["home", "away"]
        for variable in ["xg", "xga"]
        for ventana in ventanas
    ]


def entrenar_variante(config, ventanas, train, validation):
    familia = config["family"]

    if familia == "Poisson":
        features = pred.seleccionar_features_poisson(
            ajustado=config["adjusted"]
        )
    else:
        features = pred.seleccionar_features_logistica(
            ampliado=config["expanded"], ajustado=True
        )

    features = features + columnas_xg(ventanas)
    if len(features) != len(set(features)):
        raise ValueError("Features duplicadas")
    X = train[features]

    if familia == "Poisson":
        modelos = {
            "home": pred.crear_pipeline_poisson(config["alpha"]),
            "away": pred.crear_pipeline_poisson(config["alpha"]),
            "features": features,
        }
        modelos["home"].fit(X, train["home_goals"])
        modelos["away"].fit(X, train["away_goals"])
        prob, lh, la = pred.predecir_poisson(modelos, validation)
        return prob, lh, la, len(features)

    if familia == "Logistica":
        modelo = pred.crear_pipeline_logistica(config["C"])
        modelo.fit(X, train["result"])
        prob = pred.predecir_logistica(
            {"model": modelo, "features": features}, validation
        )
    else:
        if familia == "Random Forest":
            modelo = pred.crear_random_forest()
        elif familia == "XGBoost":
            modelo = pred.crear_xgboost()
        else:
            raise ValueError(f"Familia desconocida: {familia}")

        modelo.set_params(**config["params"])
        mapa = {clase: i for i, clase in enumerate(pred.CLASSES)}
        modelo.fit(X, train["result"].map(mapa).astype(int))
        prob = pred.predecir_modelo_arboles(
            {"model": modelo, "features": features}, validation
        )

    return prob, None, None, len(features)


def evaluar_fold(configs, train, validation, temporada, fase):
    # La misma mascara para todas las variantes de todos los modelos.
    completos = validation[columnas_xg([5, 10])].notna().all(axis=1)
    mascaras = {
        "Todos": pd.Series(True, index=validation.index),
        "xG completo": completos,
    }
    resultados = []
    print(f"\n--- {fase}: {temporada} ---")
    print(f"Train: {len(train)} | Validation: {len(validation)}")
    print(f"Partidos con xG completo: {completos.sum()}/{len(validation)}")

    for config in configs:
        for variante, ventanas in VARIANTES.items():
            prob, lh, la, n = entrenar_variante(
                config, ventanas, train, validation
            )
            for cohorte, mascara in mascaras.items():
                if not mascara.any():
                    continue
                datos = validation.loc[mascara]
                posiciones = mascara.to_numpy()
                metricas = pred.evaluar_modelo(
                    config["family"], datos, prob.loc[mascara],
                    lh[posiciones] if lh is not None else None,
                    la[posiciones] if la is not None else None,
                )
                metricas.update({
                    "Familia": config["family"],
                    "Configuracion": config["name"],
                    "Variante": variante,
                    "Features": n,
                    "Temporada": temporada,
                    "Fase": fase,
                    "Cohorte": cohorte,
                    "Partidos": len(datos),
                })
                resultados.append(metricas)
                if cohorte == "Todos":
                    print(
                        f"{config['family']} | {variante} | {n} features | "
                        f"Log Loss: {metricas['Log Loss']:.4f}", flush=True
                    )
    return resultados


def resumir_cv(resultados):
    cv = resultados[resultados["Fase"] == "CV"]
    resumen = cv.groupby(
        ["Familia", "Variante", "Features", "Cohorte"], as_index=False
    ).agg(
        log_loss_mean=("Log Loss", "mean"),
        log_loss_std=("Log Loss", "std"),
        accuracy_mean=("Accuracy (%)", "mean"),
        brier_mean=("Brier Score", "mean"),
        partidos=("Partidos", "sum"),
        folds=("Temporada", "nunique"),
    )
    base = resumen[resumen["Variante"] == "Sin xG"][
        ["Familia", "Cohorte", "log_loss_mean"]
    ].rename(columns={"log_loss_mean": "log_loss_base"})
    resumen = resumen.merge(base, on=["Familia", "Cohorte"],
                            validate="many_to_one")
    resumen["delta_log_loss"] = resumen["log_loss_mean"] - resumen["log_loss_base"]
    return resumen.sort_values(["Cohorte", "Familia", "log_loss_mean"])


def main():
    dataset = pred.cargar_dataset()
    train, validation, test = pred.dividir_dataset(dataset)
    mejores = pd.read_csv(pred.PROCESSED_DIR / "best_hyperparameters.csv")
    mapa = {c["name"]: c for c in opt.crear_configuraciones()}
    configs = [mapa[nombre] for nombre in mejores["Modelo"]]
    if len(configs) != 4 or len({c["family"] for c in configs}) != 4:
        raise ValueError("Se esperaba una configuracion por familia")

    registros = []
    for fold in opt.generar_folds(train):
        registros.extend(evaluar_fold(
            configs, fold["train"], fold["validation"], fold["name"], "CV"
        ))
    registros.extend(evaluar_fold(
        configs, train, validation, pred.VALIDATION_SEASON, "Validacion"
    ))

    resultados = pd.DataFrame(registros)
    resumen = resumir_cv(resultados)
    todos = resumen[resumen["Cohorte"] == "Todos"]
    if not todos["folds"].eq(3).all():
        raise ValueError("Faltan folds en la comparacion principal")
    seleccion = (todos.sort_values("log_loss_mean")
                 .groupby("Familia", sort=False).head(1))

    columnas = ["Familia", "Variante", "Features", "log_loss_mean",
                "log_loss_std", "delta_log_loss", "partidos", "folds"]
    for cohorte in ["Todos", "xG completo"]:
        print(f"\n--- ABLACION CV: {cohorte} ---\n")
        print(resumen.loc[resumen["Cohorte"] == cohorte, columnas]
              .round(4).to_string(index=False))

    print("\n--- MEJOR VARIANTE POR FAMILIA (SEGUN CV) ---\n")
    print(seleccion[columnas].round(4).to_string(index=False))
    val = resultados[(resultados["Fase"] == "Validacion") &
                     (resultados["Cohorte"] == "Todos")]
    print("\n--- ABLACION VALIDACION 2024/25 ---\n")
    print(val[["Familia", "Variante", "Features", "Accuracy (%)",
               "Log Loss", "Brier Score"]].sort_values("Log Loss")
          .round(4).to_string(index=False))

    for archivo, tabla in [
        ("xg_ablation_results.csv", resultados),
        ("xg_ablation_cv_summary.csv", resumen),
        ("xg_ablation_best_variants.csv", seleccion),
    ]:
        tabla.to_csv(pred.PROCESSED_DIR / archivo, index=False)
    print("\n[OK] Ablacion completada y resultados guardados")
    print(f"[OK] Test reservado sin evaluar: {len(test)} partidos")


if __name__ == "__main__":
    main()
