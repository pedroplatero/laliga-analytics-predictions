"""Ensemble de probabilidades 1X2 con pesos elegidos por CV temporal.

Ejecutar desde la raiz: python -m src.ensemble
No utiliza xG ni evalua la temporada de test.
"""
from itertools import product

import numpy as np
import pandas as pd

from src import prediction as pred
from src import optimization as opt

FAMILIAS = {
    "Poisson": "poisson",
    "Logistica": "logistica",
    "Random Forest": "rf",
    "XGBoost": "xgb",
}
CLAVES = list(FAMILIAS.values())
PASOS = 4  # Pesos en incrementos de 0.25


def cargar_configuraciones():
    mejores = pd.read_csv(pred.PROCESSED_DIR / "best_hyperparameters.csv")
    mapa = {c["name"]: c for c in opt.crear_configuraciones()}
    configs = {mapa[n]["family"]: mapa[n] for n in mejores["Modelo"]}
    if len(mejores) != 4 or set(configs) != set(FAMILIAS):
        raise ValueError("Se necesita una configuracion por familia")
    return configs


def generar_pesos():
    return [np.array(p, dtype=float) / PASOS
            for p in product(range(PASOS + 1), repeat=len(CLAVES))
            if sum(p) == PASOS]


def entrenar_candidatos(configs, train, datos):
    probabilidades = {}
    goles = None
    for familia, clave in FAMILIAS.items():
        prob, lh, la = opt.entrenar_y_predecir(configs[familia], train, datos)
        if not prob.index.equals(datos.index):
            raise ValueError("Indices desalineados")
        probabilidades[clave] = prob[pred.CLASSES]
        if clave == "poisson":
            goles = (lh, la)
    return probabilidades, goles


def combinar(probabilidades, pesos):
    pesos = np.asarray(pesos, dtype=float)
    if pesos.shape != (len(CLAVES),) or not np.isfinite(pesos).all():
        raise ValueError("Pesos invalidos")
    if (pesos < 0).any() or not np.isclose(pesos.sum(), 1):
        raise ValueError("Los pesos deben sumar uno y ser no negativos")
    referencia = probabilidades[CLAVES[0]]
    for clave in CLAVES:
        tabla = probabilidades[clave]
        if not tabla.index.equals(referencia.index):
            raise ValueError("Indices desalineados entre modelos")
        if list(tabla.columns) != pred.CLASSES:
            raise ValueError("Orden de clases incorrecto")
        p = tabla.to_numpy(dtype=float)
        if (not np.isfinite(p).all() or (p < 0).any()
                or not np.allclose(p.sum(axis=1), 1)):
            raise ValueError(f"Probabilidades invalidas: {clave}")
    valores = sum(peso * probabilidades[clave].to_numpy(dtype=float)
                  for clave, peso in zip(CLAVES, pesos))
    valores /= valores.sum(axis=1, keepdims=True)
    return pd.DataFrame(valores, index=referencia.index, columns=pred.CLASSES)


def tabla_predicciones(datos, probabilidades, goles, pesos, fase):
    tabla = datos[["season", "date", "home_team_id", "away_team_id",
                   "home_goals", "away_goals", "result"]].copy()
    tabla["phase"] = fase
    for clave in CLAVES:
        for clase in pred.CLASSES:
            tabla[f"{clave}_prob_{clase}"] = probabilidades[clave][clase]
    tabla["lambda_home"], tabla["lambda_away"] = goles
    for nombre, w in [("uniforme", np.full(len(CLAVES), 1 / len(CLAVES))),
                      ("seleccionado", pesos)]:
        p = combinar(probabilidades, w)
        for clase in pred.CLASSES:
            tabla[f"{nombre}_prob_{clase}"] = p[clase]
    return tabla


def buscar_pesos(folds_predichos):
    filas = []
    for pesos in generar_pesos():
        losses = []
        for datos, probs, _ in folds_predichos:
            p = combinar(probs, pesos)
            m = pred.evaluar_modelo("Ensemble", datos, p)
            losses.append(m["Log Loss"])
        filas.append({**dict(zip(CLAVES, pesos)),
                      "cv_log_loss": np.mean(losses),
                      "cv_std": np.std(losses, ddof=1),
                      "folds": len(losses),
                      "dist_uniforme": np.sum((pesos - 1 / len(CLAVES)) ** 2)})
    return pd.DataFrame(filas).sort_values(
        ["cv_log_loss", "dist_uniforme"], kind="stable").reset_index(drop=True)


def main():
    print("=" * 60)
    print("LALIGA - ENSEMBLE DE MODELOS")
    print("=" * 60)
    dataset = pred.cargar_dataset()
    train, validation, test = pred.dividir_dataset(dataset)
    configs = cargar_configuraciones()
    folds_predichos = []
    for fold in opt.generar_folds(train):
        datos = fold["validation"]
        probs, goles = entrenar_candidatos(configs, fold["train"], datos)
        folds_predichos.append((datos, probs, goles))
        print(f"[OK] Predicciones fuera de entrenamiento: {fold['name']} | {len(datos)} partidos", flush=True)

    ranking = buscar_pesos(folds_predichos)
    pesos = ranking.iloc[0][CLAVES].to_numpy(dtype=float)
    uniforme = np.full(len(CLAVES), 1 / len(CLAVES))
    print(f"\n--- RANKING DE PESOS CV ({len(ranking)} combinaciones) ---\n")
    print(ranking.head(10).drop(columns="dist_uniforme").round(5).to_string(index=False))
    print("\n--- PESOS SELECCIONADOS (SOLO CV) ---\n")
    print(pd.Series(pesos, index=CLAVES).to_string())

    # Guardar predicciones CV, con pesos ya elegidos.
    oof = pd.concat([tabla_predicciones(d, p, g, pesos, "CV")
                     for d, p, g in folds_predichos], ignore_index=True)
    if oof.duplicated(["season", "date", "home_team_id", "away_team_id"]).any():
        raise ValueError("Partidos repetidos en CV")

    # Evaluacion de candidatos fijos en 2024/25, sin reajustar pesos.
    probs_val, goles_val = entrenar_candidatos(configs, train, validation)
    resultados = []
    candidatos = [(familia, np.eye(len(CLAVES))[i])
                  for i, familia in enumerate(FAMILIAS)]
    candidatos += [("Ensemble uniforme", uniforme), ("Ensemble CV", pesos)]
    for nombre, w in candidatos:
        p = combinar(probs_val, w)
        fila = pred.evaluar_modelo(nombre, validation, p,
                                  *(goles_val if nombre == "Poisson" else (None, None)))
        fila["CV Log Loss"] = np.mean([
            pred.evaluar_modelo(nombre, d, combinar(probs, w))["Log Loss"]
            for d, probs, _ in folds_predichos])
        resultados.append(fila)
    comparacion = pd.DataFrame(resultados).sort_values("Log Loss")
    print("\n--- COMPARACION ENSEMBLE 2024/25 ---\n")
    print(comparacion.round(5).to_string(index=False))
    pred.evaluar_clases("Ensemble CV", validation, combinar(probs_val, pesos))

    salida = pred.PROCESSED_DIR
    ranking.drop(columns="dist_uniforme").to_csv(salida / "ensemble_cv_weights.csv", index=False)
    pd.DataFrame([{"family": f, "key": k, "weight": w,
                   "configuration": configs[f]["name"]}
                  for (f, k), w in zip(FAMILIAS.items(), pesos)]).to_csv(
                      salida / "ensemble_selected_weights.csv", index=False)
    oof.to_csv(salida / "ensemble_oof_predictions.csv", index=False)
    tabla_predicciones(validation, probs_val, goles_val, pesos, "Validation").to_csv(
        salida / "ensemble_validation_predictions.csv", index=False)
    comparacion.to_csv(salida / "ensemble_validation_comparison.csv", index=False)
    print("\n[OK] Ensemble completado y resultados guardados")
    print(f"[OK] Test reservado sin evaluar: {len(test)} partidos")


if __name__ == "__main__":
    main()
