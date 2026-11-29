"""Calibracion del Ensemble 1X2 mediante temperature scaling.
Ejecutar: python -m src.calibration
Ajusta T en OOF 2021/22-2023/24; compara en 2024/25. No lee test.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax

PROCESSED_DIR = Path(__file__).resolve().parents[1] / 'data' / 'processed'
CLASSES = ['A', 'D', 'H']
OOF_SEASONS = ['2021/22', '2022/23', '2023/24']
VALIDATION_SEASON = '2024/25'
N_BINS = 10
MIN_GAIN = 0.001  # Umbral pragmatico, no una prueba estadistica.
EPS = 1e-12


def validar_probabilidades(prob):
    p = np.asarray(prob, dtype=float)
    if p.ndim != 2 or p.shape[1] != len(CLASSES) or len(p) == 0:
        raise ValueError('Se espera una matriz no vacia N x 3 en orden A,D,H')
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('Probabilidades invalidas')
    if not np.allclose(p.sum(axis=1), 1, atol=1e-6):
        raise ValueError('Las probabilidades no suman uno')
    return p / p.sum(axis=1, keepdims=True)


def aplicar_temperatura(prob, temperatura):
    p = validar_probabilidades(prob)
    if not np.isfinite(temperatura) or temperatura <= 0:
        raise ValueError('Temperatura debe ser positiva y finita')
    if temperatura == 1:
        return p.copy()
    return softmax(np.log(np.clip(p, EPS, 1)) / temperatura, axis=1)


def codificar(y):
    y = pd.Series(y)
    codigos = y.map({c: i for i, c in enumerate(CLASSES)})
    if codigos.isna().any():
        raise ValueError('Resultados desconocidos')
    return codigos.to_numpy(dtype=int)


def log_loss(y, prob):
    p = validar_probabilidades(prob)
    idx = codificar(y)
    if len(idx) != len(p):
        raise ValueError('Resultados y probabilidades desalineados')
    return float(-np.log(np.clip(p[np.arange(len(p)), idx], EPS, 1)).mean())


def ajustar_temperatura(y, prob):
    p = validar_probabilidades(prob)
    # Optimizamos log(T) para garantizar T > 0.
    res = minimize_scalar(
        lambda log_t: log_loss(y, aplicar_temperatura(p, np.exp(log_t))),
        bounds=(np.log(0.5), np.log(2.0)), method='bounded',
        options={'xatol': 1e-8},
    )
    if not res.success or not np.isfinite(res.fun):
        raise RuntimeError('No se pudo ajustar la temperatura')
    t = float(np.exp(res.x))
    # Incluimos explicitamente la identidad como candidato.
    return t if res.fun < log_loss(y, p) else 1.0


def tabla_fiabilidad(y, prob, fase, metodo):
    p = validar_probabilidades(prob)
    idx = codificar(y)
    if len(idx) != len(p):
        raise ValueError('Longitudes incorrectas')
    filas = []
    for i, clase in enumerate(CLASSES):
        # Intervalos [0,.1), ..., [.9,1], incluyendo p=1.
        bins = np.minimum((p[:, i] * N_BINS).astype(int), N_BINS - 1)
        for b in range(N_BINS):
            mask = bins == b
            n = int(mask.sum())
            media = float(p[mask, i].mean()) if n else np.nan
            real = float((idx[mask] == i).mean()) if n else np.nan
            filas.append({'phase': fase, 'method': metodo, 'class': clase,
                          'bin': b, 'lower': b/N_BINS, 'upper': (b+1)/N_BINS,
                          'n': n, 'mean_probability': media,
                          'observed_frequency': real,
                          'absolute_gap': abs(media-real)})
    return pd.DataFrame(filas)


def evaluar(y, prob, fase, metodo, temperatura):
    p = validar_probabilidades(prob)
    idx = codificar(y)
    if len(idx) != len(p):
        raise ValueError('Longitudes incorrectas')
    onehot = np.eye(len(CLASSES))[idx]
    tabla = tabla_fiabilidad(y, p, fase, metodo)
    eces = {}
    for clase in CLASSES:
        t = tabla[(tabla['class'] == clase) & (tabla['n'] > 0)]
        eces[clase] = float((t['n'] * t['absolute_gap']).sum() / len(p))
    fila = {'phase': fase, 'method': metodo, 'temperature': temperatura,
            'matches': len(p), 'Accuracy (%)': 100 * (p.argmax(axis=1) == idx).mean(),
            'Log Loss': log_loss(y, p),
            'Brier Score': float(((p-onehot)**2).sum(axis=1).mean()),
            'ECE macro': float(np.mean(list(eces.values()))),
            **{f'ECE {c}': eces[c] for c in CLASSES}}
    return fila, tabla


def cargar_predicciones(nombre, temporadas, fase):
    df = pd.read_csv(PROCESSED_DIR / nombre, parse_dates=['date'])
    claves = ['season', 'date', 'home_team_id', 'away_team_id']
    cols = [f'seleccionado_prob_{c}' for c in CLASSES]
    if set(df['season']) != set(temporadas) or df['season'].isna().any():
        raise ValueError(f'Temporadas inesperadas: {nombre}')
    if not df['phase'].eq(fase).all():
        raise ValueError(f'Fase incorrecta: {nombre}')
    if df[claves].isna().any().any() or df.duplicated(claves).any():
        raise ValueError(f'Partidos duplicados o incompletos: {nombre}')
    if not df.groupby('season').size().eq(380).all():
        raise ValueError(f'Se esperaban 380 partidos por temporada: {nombre}')
    codificar(df['result'])
    return df, validar_probabilidades(df[cols])


def main():
    print('='*60 + '\nLALIGA - CALIBRACION DE PROBABILIDADES\n' + '='*60)
    oof, p_oof = cargar_predicciones('ensemble_oof_predictions.csv', OOF_SEASONS, 'CV')
    val, p_val = cargar_predicciones('ensemble_validation_predictions.csv', [VALIDATION_SEASON], 'Validation')
    if oof['date'].max() >= val['date'].min():
        raise ValueError('Solapamiento temporal OOF-validacion')
    t = ajustar_temperatura(oof['result'], p_oof)
    print(f'\nTemperatura ajustada SOLO con OOF: {t:.6f}')
    filas, tablas = [], []
    for fase, df, p in [('OOF ajuste', oof, p_oof), ('Validacion 2024/25', val, p_val)]:
        for metodo, temp in [('Original', 1.0), ('Temperature scaling', t)]:
            fila, tabla = evaluar(df['result'], aplicar_temperatura(p, temp), fase, metodo, temp)
            filas.append(fila)
            tablas.append(tabla)
    metricas = pd.DataFrame(filas)
    print('\n--- METRICAS DE CALIBRACION ---\n')
    print(metricas.round(6).to_string(index=False))
    original, calibrado = filas[2]['Log Loss'], filas[3]['Log Loss']
    mejora = original - calibrado
    seleccionado = 'Temperature scaling' if mejora >= MIN_GAIN else 'Original'
    temp_final = t if seleccionado == 'Temperature scaling' else 1.0
    print(f'\nMejora Log Loss validacion (original - calibrado): {mejora:+.6f}')
    print(f'Umbral minimo de mejora: {MIN_GAIN:.4f}')
    print(f'Metodo seleccionado: {seleccionado} | T={temp_final:.6f}')
    fiabilidad = pd.concat(tablas, ignore_index=True)
    print('\n--- FIABILIDAD EMPATE EN VALIDACION (SOLO BINS NO VACIOS) ---\n')
    print(fiabilidad[(fiabilidad['phase'] == 'Validacion 2024/25') &
                     (fiabilidad['class'] == 'D') & (fiabilidad['n'] > 0)]
          [['method','lower','upper','n','mean_probability','observed_frequency']]
          .round(4).to_string(index=False))
    metricas.to_csv(PROCESSED_DIR / 'calibration_metrics.csv', index=False)
    fiabilidad.to_csv(PROCESSED_DIR / 'calibration_reliability.csv', index=False)
    pd.DataFrame([{'method': seleccionado, 'temperature': temp_final,
                   'candidate_temperature': t, 'validation_gain': mejora,
                   'minimum_gain': MIN_GAIN, 'fit_matches': len(oof),
                   'validation_matches': len(val)}]).to_csv(
                       PROCESSED_DIR / 'calibration_selected.csv', index=False)
    salida = val.copy()
    for nombre, p in [('calibrated', aplicar_temperatura(p_val, t)),
                      ('final', aplicar_temperatura(p_val, temp_final))]:
        for i, clase in enumerate(CLASSES):
            salida[f'{nombre}_prob_{clase}'] = p[:, i]
    salida.to_csv(PROCESSED_DIR / 'calibration_validation_predictions.csv', index=False)
    print('\n[OK] Calibracion y resultados guardados')
    print('[OK] Test 2025/26 no utilizado')


if __name__ == '__main__':
    main()
