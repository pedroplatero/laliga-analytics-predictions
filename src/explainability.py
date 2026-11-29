"""Interpretabilidad del Ensemble final: permutation importance y SHAP por grupos.
Ejecutar desde la raiz: python -m src.explainability
No requiere el paquete shap: calcula los valores de Shapley exactamente para
las coaliciones de grupos, usando un fondo empirico reducido de entrenamiento.
No evalua 2025/26. Los resultados describen el modelo, no efectos causales.
"""
from math import comb

import numpy as np
import pandas as pd

from src import prediction as pred
from src import ensemble as ens
from src import calibration as cal

SEED = 42
REPEATS = 5
BACKGROUND_SIZE = 24
KEYS = ['season', 'date', 'home_team_id', 'away_team_id']


def entrenar_ensemble(train):
    configs = ens.cargar_configuraciones()
    pesos = pd.read_csv(pred.PROCESSED_DIR / 'ensemble_selected_weights.csv')
    if pesos['key'].duplicated().any() or set(pesos['key']) != set(ens.CLAVES):
        raise ValueError('Archivo de pesos incorrecto')
    pesos = pesos.set_index('key').loc[ens.CLAVES]
    w = pesos['weight'].to_numpy(dtype=float)
    if not np.isfinite(w).all() or (w < 0).any() or not np.isclose(w.sum(), 1):
        raise ValueError('Pesos invalidos')
    seleccion = pd.read_csv(pred.PROCESSED_DIR / 'calibration_selected.csv')
    if len(seleccion) != 1:
        raise ValueError('Se esperaba una sola calibracion seleccionada')
    temperatura = float(seleccion.iloc[0]['temperature'])
    if not np.isfinite(temperatura) or temperatura <= 0:
        raise ValueError('Temperatura incorrecta')

    componentes = []
    for (familia, clave), peso in zip(ens.FAMILIAS.items(), w):
        config = configs[familia]
        if pesos.loc[clave, 'configuration'] != config['name']:
            raise ValueError('Configuraciones y pesos no corresponden; regenerar ensemble')
        if peso == 0:
            continue
        if familia == 'Poisson':
            modelo = pred.entrenar_poisson(train, ajustado=config['adjusted'],
                                          alpha=config['alpha'])
        elif familia == 'Logistica':
            modelo = pred.entrenar_logistica(train, ampliado=config['expanded'],
                                            ajustado=True, C=config['C'])
        else:
            features = pred.seleccionar_features_logistica(
                ampliado=config['expanded'], ajustado=True)
            if familia == 'XGBoost':
                estimador = pred.crear_xgboost()
            elif familia == 'Random Forest':
                estimador = pred.crear_random_forest()
            else:
                raise ValueError(f'Familia desconocida: {familia}')
            estimador.set_params(**config['params'])
            mapa = {c: i for i, c in enumerate(pred.CLASSES)}
            estimador.fit(train[features], train['result'].map(mapa).astype(int))
            modelo = {'model': estimador, 'features': features}
        componentes.append((familia, peso, modelo))
        print(f'[OK] {familia}: peso {peso:.2f} | {len(modelo["features"])} features', flush=True)

    features = list(dict.fromkeys(f for _, _, m in componentes for f in m['features']))

    def predecir(X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=features)
        X = X[features]
        p = np.zeros((len(X), len(pred.CLASSES)), dtype=float)
        for familia, peso, modelo in componentes:
            if familia == 'Poisson':
                q, _, _ = pred.predecir_poisson(modelo, X)
            elif familia == 'Logistica':
                q = pred.predecir_logistica(modelo, X)
            else:
                q = pred.predecir_modelo_arboles(modelo, X)
            if not q.index.equals(X.index):
                raise ValueError('Predicciones desalineadas')
            p += peso * q[pred.CLASSES].to_numpy(dtype=float)
        return cal.aplicar_temperatura(p, temperatura)

    return predecir, features, temperatura


def verificar_reproduccion(validation, probabilidades):
    anterior = pd.read_csv(pred.PROCESSED_DIR / 'calibration_validation_predictions.csv',
                           parse_dates=['date'])
    cols = [f'final_prob_{c}' for c in pred.CLASSES]
    if len(anterior) != len(validation):
        raise ValueError('Numero de partidos distinto al de calibracion')
    alineado = validation[KEYS].merge(anterior[KEYS + cols], on=KEYS,
                                      how='left', validate='one_to_one', sort=False)
    esperado = alineado[cols].to_numpy(dtype=float)
    if not np.allclose(probabilidades, esperado, rtol=1e-6, atol=1e-7):
        raise ValueError('No se reproducen las probabilidades finales. Comprueba los CSV y configuraciones.')
    print('[OK] Se reproducen las probabilidades finales de 2024/25')


def agrupar_features(features):
    grupos = {}
    for f in features:
        if 'elo' in f:
            grupo = 'Elo'
        elif 'previous_' in f:
            grupo = 'Partidos previos'
        elif f.endswith('_days_rest'):
            grupo = 'Dias desde ultimo partido'
        elif '_shots' in f:
            grupo = 'Tiros y tiros a puerta'
        elif f.endswith('_season'):
            grupo = 'Rendimiento acumulado'
        elif f.endswith('_venue'):
            grupo = 'Rendimiento local y visitante'
        elif '_goals_against_last' in f:
            grupo = 'Defensa reciente'
        elif '_goals_last' in f:
            grupo = 'Ataque reciente'
        elif '_points_last' in f:
            grupo = 'Puntos recientes'
        else:
            grupo = f
        grupos.setdefault(grupo, []).append(f)
    return grupos


def importancia_permutacion(predecir, X, y, grupos, tipo):
    """Permutar conjuntamente columnas de cada grupo; mismos sorteos por grupo."""
    base = cal.log_loss(y, predecir(X))
    rng = np.random.default_rng(SEED)
    permutaciones = [rng.permutation(len(X)) for _ in range(REPEATS)]
    filas = []
    for nombre, columnas in grupos.items():
        cambios = []
        for orden in permutaciones:
            mod = X.copy()
            mod[columnas] = X[columnas].iloc[orden].to_numpy()
            cambios.append(cal.log_loss(y, predecir(mod)) - base)
        filas.append({'type': tipo, 'name': nombre, 'n_features': len(columnas),
                      'features': '|'.join(columnas), 'baseline_log_loss': base,
                      'importance_mean': np.mean(cambios),
                      'importance_std': np.std(cambios, ddof=1),
                      'repeats': REPEATS})
    return pd.DataFrame(filas).sort_values('importance_mean', ascending=False)


def shap_grupos(predecir, observacion, fondo, grupos):
    """Shapley exacto de grupos: v(S)=promedio de p(x_S, fondo_no_S).
    Devuelve base (3 clases), prediccion (3), contribuciones (G x 3).
    Las coaliciones se procesan por lotes para limitar memoria.
    """
    columnas = list(fondo.columns)
    indices = [[columnas.index(f) for f in fs] for fs in grupos.values()]
    g = len(indices)
    if not 1 <= g <= 12:
        raise ValueError('Demasiados grupos para enumeracion exacta')
    b = fondo.to_numpy(dtype=float)
    x = observacion[columnas].to_numpy(dtype=float)
    n = len(b)
    valores = np.empty((1 << g, len(pred.CLASSES)))
    for inicio in range(0, 1 << g, 32):
        masks = range(inicio, min(inicio + 32, 1 << g))
        lote = []
        for mask in masks:
            hibrido = b.copy()
            for i, cols in enumerate(indices):
                if mask & (1 << i):
                    hibrido[:, cols] = x[cols]
            lote.append(hibrido)
        p = predecir(pd.DataFrame(np.concatenate(lote), columns=columnas))
        valores[inicio:inicio + len(lote)] = p.reshape(len(lote), n, -1).mean(axis=1)
    phi = np.zeros((g, len(pred.CLASSES)))
    for i in range(g):
        bit = 1 << i
        for mask in range(1 << g):
            if mask & bit:
                continue
            k = mask.bit_count()
            peso = 1 / (g * comb(g - 1, k))
            phi[i] += peso * (valores[mask | bit] - valores[mask])
    base, final = valores[0], valores[-1]
    if not np.allclose(base + phi.sum(axis=0), final, atol=1e-9):
        raise ValueError('Fallo de aditividad SHAP')
    if not np.allclose(phi.sum(axis=1), 0, atol=1e-9):
        raise ValueError('Contribuciones multiclase incoherentes')
    return base, final, phi


def elegir_casos(p):
    # Casos elegidos exclusivamente por probabilidades, no por aciertos.
    opciones = [(f'Maxima probabilidad {c}', np.argsort(-p[:, i], kind='stable'))
                for i, c in enumerate(pred.CLASSES)]
    opciones.append(('Partido mas equilibrado', np.argsort(p.max(axis=1), kind='stable')))
    usados = set()
    casos = []
    for etiqueta, posiciones in opciones:
        for i in posiciones:
            if int(i) not in usados:
                usados.add(int(i))
                casos.append((etiqueta, int(i)))
                break
    return casos


def main():
    print('=' * 60 + '\nLALIGA - EXPLAINABLE AI\n' + '=' * 60)
    train, validation, _ = pred.dividir_dataset(pred.cargar_dataset())
    predecir, features, temperatura = entrenar_ensemble(train)
    X = validation[features].copy()
    p = predecir(X)
    verificar_reproduccion(validation, p)
    grupos = agrupar_features(features)
    print(f'\nFeatures del Ensemble: {len(features)} | Grupos: {len(grupos)} | T={temperatura:.6f}')
    print(f'Log Loss original: {cal.log_loss(validation["result"], p):.6f}')
    print('\n--- PERMUTATION IMPORTANCE POR VARIABLE ---\n', flush=True)
    individuales = importancia_permutacion(predecir, X, validation['result'],
                                            {f: [f] for f in features}, 'feature')
    print(individuales[['name', 'importance_mean', 'importance_std']].head(15).round(6).to_string(index=False))
    print('\n--- PERMUTATION IMPORTANCE POR GRUPO ---\n', flush=True)
    agrupada = importancia_permutacion(predecir, X, validation['result'], grupos, 'group')
    print(agrupada[['name', 'n_features', 'importance_mean', 'importance_std']].round(6).to_string(index=False))
    fondo = train[features].sample(n=min(BACKGROUND_SIZE, len(train)), random_state=SEED)
    filas, resumen = [], []
    print('\n--- SHAP LOCAL POR GRUPOS ---\n', flush=True)
    for etiqueta, i in elegir_casos(p):
        partido = validation.iloc[i]
        base, final, phi = shap_grupos(predecir, X.iloc[i], fondo, grupos)
        if not np.allclose(final, p[i], atol=1e-7, rtol=1e-6):
            raise ValueError('SHAP no reproduce la prediccion')
        meta = {**{k: partido[k] for k in KEYS}, 'case': etiqueta,
                'match_id': partido['match_id'], 'result': partido['result']}
        for j, c in enumerate(pred.CLASSES):
            resumen.append({**meta, 'class': c, 'base_probability': base[j],
                            'predicted_probability': final[j], 'background_matches': len(fondo)})
            for k, nombre in enumerate(grupos):
                filas.append({**meta, 'class': c, 'group': nombre,
                              'shap_value': phi[k, j], 'shap_pp': 100 * phi[k, j]})
        clase = int(np.argmax(final))
        top = sorted(zip(grupos, phi[:, clase]), key=lambda v: -abs(v[1]))[:3]
        print(f'{etiqueta}: {partido["home_team_id"]} - {partido["away_team_id"]}')
        print(f'  Clase {pred.CLASSES[clase]} | Base {base[clase]:.4f} | Prediccion {final[clase]:.4f}')
        for nombre, contrib in top:
            print(f'  {nombre}: {100*contrib:+.2f} pp')
        print('[OK] Aditividad SHAP comprobada', flush=True)
    salida = pred.PROCESSED_DIR
    pd.concat([individuales, agrupada], ignore_index=True).to_csv(salida / 'explainability_permutation.csv', index=False)
    pd.DataFrame(filas).to_csv(salida / 'explainability_shap_groups.csv', index=False)
    pd.DataFrame(resumen).to_csv(salida / 'explainability_shap_cases.csv', index=False)
    print('\n[OK] Interpretabilidad guardada')
    print('[OK] Test 2025/26 sin evaluar')


if __name__ == '__main__':
    main()
