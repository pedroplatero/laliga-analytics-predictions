"""Evaluacion final temporal de LaLiga Analytics.
Ejecutar desde la raiz: python -m src.final_evaluation
No optimiza hiperparametros, pesos, temperatura ni seleccion de variables.
El test 2025/26 se evalua partido a partido con informacion previa disponible.
"""
import numpy as np
import pandas as pd
from src import prediction as pred
from src import ensemble as ens
from src import calibration as cal
from src import explainability as xai

KEYS = ['season', 'date', 'home_team_id', 'away_team_id']
EXPECTED_CONFIGS = {
    'Poisson': 'Poisson | adjusted=True | alpha=0.1',
    'Logistica': 'Logistica | expanded=False | C=0.01',
    'Random Forest': 'RF | expanded=False | depth=6',
    'XGBoost': 'XGB | expanded=True | depth=2',
}
EXPECTED_WEIGHTS = {'poisson': .25, 'logistica': .25, 'rf': 0., 'xgb': .50}
EXPECTED_TEMPERATURE = 1.0


def verificar_configuracion():
    """Detectar cambios accidentales en la configuracion ya seleccionada."""
    configs = ens.cargar_configuraciones()
    if {f: c['name'] for f, c in configs.items()} != EXPECTED_CONFIGS:
        raise ValueError('Hiperparametros distintos a la configuracion cerrada')
    pesos = pd.read_csv(pred.PROCESSED_DIR / 'ensemble_selected_weights.csv')
    if pesos['key'].duplicated().any() or set(pesos['key']) != set(EXPECTED_WEIGHTS):
        raise ValueError('Archivo de pesos incorrecto')
    w = pesos.set_index('key')['weight'].to_dict()
    if any(not np.isclose(w[k], v, rtol=0, atol=1e-12)
           for k, v in EXPECTED_WEIGHTS.items()):
        raise ValueError('Pesos distintos a la configuracion cerrada')
    seleccion = pd.read_csv(pred.PROCESSED_DIR / 'calibration_selected.csv')
    if (len(seleccion) != 1 or seleccion.iloc[0]['method'] != 'Original'
            or float(seleccion.iloc[0]['temperature']) != EXPECTED_TEMPERATURE):
        raise ValueError('Calibracion distinta a la configuracion cerrada')
    if list(pred.CLASSES) != list(cal.CLASSES):
        raise ValueError('Orden de clases incompatible')
    print('[OK] Hiperparametros, pesos y temperatura congelados')


def preparar_particiones():
    dataset = pred.cargar_dataset()
    if dataset[KEYS].isna().any().any() or dataset.duplicated(KEYS).any():
        raise ValueError('Claves de partidos incompletas o duplicadas')
    train, validation, test = pred.dividir_dataset(dataset)
    if (len(train), len(validation), len(test)) != (1900, 380, 380):
        raise ValueError('Tamanos de particion inesperados')
    if set(test['season']) != {'2025/26'}:
        raise ValueError('Temporada de test incorrecta')
    train_final = pd.concat([train, validation], ignore_index=True)
    train_final = train_final.sort_values(['date', 'home_team_id', 'away_team_id']).reset_index(drop=True)
    test = test.reset_index(drop=True)
    if train_final['date'].max() >= test['date'].min():
        raise ValueError('Solapamiento temporal entrenamiento-test')
    return train, validation, train_final, test


def evaluar_predicciones(test, probabilidades, nombre, fase='Test 2025/26'):
    p = cal.validar_probabilidades(probabilidades)
    if len(p) != len(test):
        raise ValueError('Numero de predicciones incorrecto')
    fila, fiabilidad = cal.evaluar(test['result'], p, fase, nombre, 1.0)
    # Temperature=1 es identidad; para baseline no se ajusta temperatura.
    return fila, fiabilidad


def construir_tabla(test, ensemble, baseline):
    tabla = test[KEYS + ['home_goals', 'away_goals', 'result']].copy()
    for nombre, p in [('ensemble', ensemble), ('baseline', baseline)]:
        p = cal.validar_probabilidades(p)
        for i, clase in enumerate(pred.CLASSES):
            tabla[f'{nombre}_prob_{clase}'] = p[:, i]
        tabla[f'{nombre}_prediction'] = np.asarray(pred.CLASSES)[p.argmax(axis=1)]
        tabla[f'{nombre}_correct'] = tabla[f'{nombre}_prediction'].eq(tabla['result'])
        idx = cal.codificar(tabla['result'])
        tabla[f'{nombre}_log_loss'] = -np.log(np.clip(p[np.arange(len(p)), idx], cal.EPS, 1))
    return tabla


def main():
    print('=' * 60 + '\nLALIGA - EVALUACION FINAL EN TEST\n' + '=' * 60)
    verificar_configuracion()
    train, validation, train_final, test = preparar_particiones()
    print(f'Entrenamiento inicial: {len(train)}')
    print(f'Validacion previa: {len(validation)}')
    print(f'Entrenamiento final 2019/20-2024/25: {len(train_final)}')
    print(f'Test 2025/26: {len(test)}')

    # Control de reproduccion ANTES de evaluar el test.
    predecir_anterior, features, t = xai.entrenar_ensemble(train)
    p_val = predecir_anterior(validation[features])
    xai.verificar_reproduccion(validation, p_val)
    if len(features) != 45 or t != EXPECTED_TEMPERATURE:
        raise ValueError('Configuracion de features o temperatura inesperada')

    # Reajustar solamente los parametros aprendidos (fit), con 6 temporadas.
    print('\n--- REENTRENAMIENTO FINAL ---\n')
    predecir, features_final, t_final = xai.entrenar_ensemble(train_final)
    if features_final != features or t_final != t:
        raise ValueError('La configuracion cambio al reentrenar')
    p_test = cal.validar_probabilidades(predecir(test[features_final]))
    p_base = cal.validar_probabilidades(pred.predecir_baseline(train_final, test)[pred.CLASSES])

    filas, curvas = [], []
    for nombre, p in [('Ensemble final', p_test), ('Baseline frecuencias', p_base)]:
        fila, curva = evaluar_predicciones(test, p, nombre)
        filas.append(fila)
        curvas.append(curva)
    metricas = pd.DataFrame(filas)
    tabla = construir_tabla(test, p_test, p_base)
    fiabilidad = pd.concat(curvas, ignore_index=True)

    print('\n--- RESULTADOS FINALES TEST 2025/26 ---\n')
    print(metricas.drop(columns=['phase', 'temperature']).round(6).to_string(index=False))
    print('\n--- COMPARACION VALIDACION PREVIA VS TEST ---\n')
    fila_val, _ = cal.evaluar(validation['result'], p_val, 'Validacion 2024/25', 'Ensemble final', t)
    print(pd.DataFrame([fila_val, filas[0]])[['phase', 'matches', 'Accuracy (%)', 'Log Loss', 'Brier Score', 'ECE macro']].round(6).to_string(index=False))
    print('\n--- MEJORA RESPECTO AL BASELINE EN TEST ---\n')
    print(f'Accuracy (pp): {filas[0]["Accuracy (%)"] - filas[1]["Accuracy (%)"]:+.4f}')
    print(f'Reduccion Log Loss: {filas[1]["Log Loss"] - filas[0]["Log Loss"]:+.6f}')
    print(f'Reduccion Brier: {filas[1]["Brier Score"] - filas[0]["Brier Score"]:+.6f}')
    matriz = pred.evaluar_clases('Ensemble final - Test', test, pd.DataFrame(p_test, index=test.index, columns=pred.CLASSES))
    print('\n--- FIABILIDAD EMPATE EN TEST ---\n')
    print(fiabilidad[(fiabilidad['method'] == 'Ensemble final') & (fiabilidad['class'] == 'D') & (fiabilidad['n'] > 0)][['lower','upper','n','mean_probability','observed_frequency']].round(4).to_string(index=False))
    salida = pred.PROCESSED_DIR
    metricas.to_csv(salida / 'final_test_metrics.csv', index=False)
    tabla.to_csv(salida / 'final_test_predictions.csv', index=False)
    fiabilidad.to_csv(salida / 'final_test_reliability.csv', index=False)
    matriz.to_csv(salida / 'final_test_confusion_matrix.csv')
    pd.DataFrame([fila_val, filas[0]]).to_csv(salida / 'final_validation_test_comparison.csv', index=False)
    print('\n[OK] Evaluacion final guardada')
    print('[OK] No se han optimizado configuraciones utilizando el test')
    print('Nota: evaluacion secuencial prepartido; no es una simulacion de temporada desde el inicio.')


if __name__ == '__main__':
    main()
