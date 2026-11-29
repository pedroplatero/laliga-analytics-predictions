"""Prediccion de los partidos restantes con estado de equipos congelado.
Ejecutar desde la raiz: python -m src.forecast
No modifica hiperparametros ni archivos de evaluacion final.
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson
from src import prediction as pred
from src import features as feat
from src import calibration as cal
from src import explainability as xai
from src import final_evaluation as final

KEYS = ['season', 'date', 'home_team_id', 'away_team_id']
STATS = ['goals', 'goals_against', 'points']
SHOTS = ['shots', 'shots_on_target']
SEASON = '2026/27'


def cargar_actual():
    actual = pd.read_csv(pred.PROCESSED_DIR / 'matches_current.csv', parse_dates=['date'])
    actual['date'] = actual['date'].dt.normalize()
    flags = actual['played'].astype(str).str.lower().map({'true': True, 'false': False, '1': True, '0': False})
    if flags.isna().any():
        raise ValueError('Valores played incorrectos')
    actual['played'] = flags.astype(bool)
    if set(actual['season']) != {SEASON} or actual[KEYS].isna().any().any():
        raise ValueError('Temporada o claves incorrectas')
    if actual.duplicated(KEYS).any() or actual['fixture_id'].isna().any() or actual['fixture_id'].duplicated().any():
        raise ValueError('Identificadores de partido incompletos o duplicados')
    equipos = set(actual['home_team_id']) | set(actual['away_team_id'])
    if len(actual) != 380 or len(equipos) != 20 or not actual.groupby(['home_team_id', 'away_team_id']).size().eq(1).all():
        raise ValueError('Calendario no valido para una liga de 20 equipos')
    if (actual['home_team_id'] == actual['away_team_id']).any():
        raise ValueError('Un equipo no puede jugar contra si mismo')
    actual = actual.sort_values(['date', 'home_team_id', 'away_team_id']).reset_index(drop=True)
    jugados = actual[actual['played']].copy()
    pendientes = actual[~actual['played']].copy()
    if jugados.empty or pendientes.empty:
        raise ValueError('Se necesitan partidos jugados y pendientes')
    if jugados[['home_goals', 'away_goals']].isna().any().any() or not jugados['result'].isin(pred.CLASSES).all():
        raise ValueError('Marcadores jugados incompletos')
    resultados = np.select([jugados.home_goals > jugados.away_goals, jugados.home_goals < jugados.away_goals], ['H', 'A'], default='D')
    if not np.array_equal(resultados, jugados['result'].to_numpy()):
        raise ValueError('Marcadores y resultados incoherentes')
    if pendientes['date'].min() <= jugados['date'].max():
        raise ValueError('Hay pendientes en fechas ya jugadas: revisar calendario y corte temporal')
    return actual, jugados, pendientes


def formato_equipos(partidos, estadisticas=True):
    filas = []
    for lado, rival, venue in [('home', 'away', 'Home'), ('away', 'home', 'Away')]:
        t = pd.DataFrame({'team_id': partidos[f'{lado}_team_id'], 'date': partidos['date'], 'venue': venue})
        if estadisticas:
            t['goals'] = partidos[f'{lado}_goals']
            t['goals_against'] = partidos[f'{rival}_goals']
            t['points'] = np.select([t.goals > t.goals_against, t.goals == t.goals_against], [3, 1], default=0)
            for variable in SHOTS:
                t[variable] = partidos[f'{lado}_{variable}']
        filas.append(t)
    df = pd.concat(filas, ignore_index=True).sort_values(['team_id', 'date'])
    if df.duplicated(['team_id', 'date']).any():
        raise ValueError('Un equipo aparece dos veces en una misma fecha')
    return df


def estado_equipo(historial, venue):
    """Solo recibe partidos conocidos, ordenados cronologicamente."""
    historial = historial.sort_values('date')
    sede = historial[historial['venue'] == venue]
    r = {'previous_matches': len(historial), 'previous_venue_matches': len(sede)}
    for variable in STATS:
        r[f'{variable}_season'] = historial[variable].mean()
        r[f'{variable}_venue'] = sede[variable].mean()
        for ventana in [3, 5, 10]:
            serie = historial[variable].tail(ventana)
            r[f'{variable}_last{ventana}'] = serie.mean() if len(serie) == ventana and serie.notna().all() else np.nan
    for variable in SHOTS:
        for ventana in [5, 10]:
            serie = historial[variable].tail(ventana)
            r[f'{variable}_last{ventana}'] = serie.mean() if len(serie) == ventana and serie.notna().all() else np.nan
    return r


def construir_features(partidos, historial_equipos, calendario_equipos, ratings=None, congelado=True):
    """En futuro, las estadisticas y Elo se congelan; el descanso es de calendario.
    En auditoria de partidos jugados se recorta el historial antes de cada fecha.
    """
    historiales = {k: v for k, v in historial_equipos.groupby('team_id')}
    calendario = {k: v['date'].sort_values() for k, v in calendario_equipos.groupby('team_id')}
    vacio = historial_equipos.iloc[:0]
    filas = []
    for p in partidos.itertuples(index=False):
        r = {'fixture_id': p.fixture_id, 'season': p.season, 'date': p.date,
             'home_team_id': p.home_team_id, 'away_team_id': p.away_team_id}
        for lado, equipo, venue in [('home', p.home_team_id, 'Home'), ('away', p.away_team_id, 'Away')]:
            h = historiales.get(equipo, vacio)
            if not congelado:
                h = h[h['date'] < p.date]
            elif len(h) and h['date'].max() >= p.date:
                raise ValueError('Datos posteriores al partido en el snapshot')
            estado = estado_equipo(h, venue)
            fechas = calendario[equipo]
            previas = fechas[fechas < p.date]
            estado['days_rest'] = (p.date - previas.max()).days if len(previas) else np.nan
            r.update({f'{lado}_{k}': v for k, v in estado.items()})
        if ratings is not None:
            r['elo_diff_adjusted'] = ratings[p.home_team_id] - ratings[p.away_team_id]
        filas.append(r)
    return pd.DataFrame(filas)


def recuperar_elo(jugados, historico):
    columnas = ['season', 'date', 'home_team_id', 'away_team_id', 'result']
    raw = pd.read_csv(pred.PROCESSED_DIR / 'historical_primera.csv', parse_dates=['date'])
    segunda = pd.read_csv(pred.PROCESSED_DIR / 'historical_segunda.csv', parse_dates=['date'])
    combinado = pd.concat([raw[columnas], jugados[columnas]], ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    combinado['match_id'] = np.arange(len(combinado))
    if len(raw) != len(historico) or raw['date'].max() >= jugados['date'].min():
        raise ValueError('Historico incorrecto o solapado con temporada actual')
    _, ratings = feat.calcular_elo(combinado, segunda)
    guardado = pd.read_csv(pred.PROCESSED_DIR / 'ratings_elo_current.csv').set_index('team_id')['elo_adjusted']
    equipos = set(jugados['home_team_id']) | set(jugados['away_team_id'])
    if set(guardado.index) != equipos or not np.allclose([ratings[e] for e in guardado.index], guardado.to_numpy(), atol=1e-7, rtol=1e-8):
        raise ValueError('Elo guardado no coincide: ejecutar python -m src.features')
    return ratings


def auditar_features(jugados, historial_equipos, features):
    guardado = pd.read_csv(pred.PROCESSED_DIR / 'features_current_played.csv', parse_dates=['date'])
    guardado['date'] = guardado['date'].dt.normalize()
    if len(guardado) != len(jugados):
        raise ValueError('Features actuales desactualizadas; ejecutar src.features')
    columnas = [f for f in features if f != 'elo_diff_adjusted']
    # Reconstruccion independiente de las variables antes de cada partido conocido.
    reconstruido = construir_features(jugados, historial_equipos, historial_equipos, congelado=False)
    esperado = reconstruido[KEYS].merge(guardado, on=KEYS, how='left', validate='one_to_one', indicator=True)
    if not esperado['_merge'].eq('both').all():
        raise ValueError('Partidos no coincidentes en features actuales')
    np.testing.assert_allclose(reconstruido[columnas].to_numpy(dtype=float), esperado[columnas].to_numpy(dtype=float), rtol=1e-8, atol=1e-8, equal_nan=True)
    resultado = jugados[KEYS + ['home_goals', 'away_goals', 'result']].merge(guardado[KEYS + ['home_goals', 'away_goals', 'result']], on=KEYS, validate='one_to_one', suffixes=('_raw', '_features'))
    if len(resultado) != len(jugados) or any(not resultado[f'{c}_raw'].eq(resultado[f'{c}_features']).all() for c in ['home_goals', 'away_goals', 'result']):
        raise ValueError('Resultados actuales no coinciden con features guardadas')
    print('[OK] Features prepartido reconstruidas y verificadas (sin Elo)')
    return esperado.drop(columns='_merge')


def distribucion_marcadores(lh, la, prob):
    """Poisson condicionado al resultado; repondera regiones A,D,H al Ensemble."""
    if not np.isfinite([lh, la]).all() or min(lh, la) <= 0:
        raise ValueError('Intensidades de Poisson invalidas')
    p = cal.validar_probabilidades(np.asarray(prob).reshape(1, 3))[0]
    max_h = max(8, int(poisson.ppf(1 - 1e-12, lh)))
    max_a = max(8, int(poisson.ppf(1 - 1e-12, la)))
    if max(max_h, max_a) > 100:
        raise ValueError('Intensidades fuera del rango razonable de futbol')
    gh, ga = np.meshgrid(np.arange(max_h + 1), np.arange(max_a + 1), indexing='ij')
    q = poisson.pmf(gh, lh) * poisson.pmf(ga, la)
    if 1 - q.sum() > 3e-12:
        raise ValueError('Cola de Poisson demasiado grande')
    mascaras = [gh < ga, gh == ga, gh > ga]  # A, D, H
    for peso, mask in zip(p, mascaras):
        masa = q[mask].sum()
        if masa <= 0:
            raise ValueError('Region de marcador sin masa')
        q[mask] *= peso / masa
    np.testing.assert_allclose([q[m].sum() for m in mascaras], p, atol=1e-10, rtol=0)
    return gh.ravel(), ga.ravel(), q.ravel()


def main():
    print('=' * 60 + '\nLALIGA - PREDICCIONES TEMPORADA ACTUAL\n' + '=' * 60)
    final.verificar_configuracion()
    historico = pred.cargar_dataset()
    if len(historico) != 2660 or set(historico['season']) != set(pred.TRAIN_SEASONS + [pred.VALIDATION_SEASON, pred.TEST_SEASON]):
        raise ValueError('Historico de entrenamiento inesperado')
    actual, jugados, pendientes = cargar_actual()
    if historico['date'].max() >= jugados['date'].min():
        raise ValueError('Solapamiento entre historico y temporada actual')
    corte = jugados['date'].max()
    print(f'Entrenamiento: {len(historico)} | Jugados: {len(jugados)} | Pendientes: {len(pendientes)}')
    print(f'Ultima fecha con resultados conocidos: {corte.date()}')
    predecir, features, temperatura = xai.entrenar_ensemble(historico)
    if len(features) != 45 or temperatura != 1:
        raise ValueError('Configuracion del Ensemble inesperada')
    h = formato_equipos(jugados)
    calendario = formato_equipos(actual, estadisticas=False)
    jugados_features = auditar_features(jugados, h, features)
    ratings = recuperar_elo(jugados, historico)
    print('[OK] Elo actualizado verificado')
    # Diagnostico secuencial 2026/27: sin reajustar con sus resultados.
    p_actual = cal.validar_probabilidades(predecir(jugados_features[features]))
    p_base = pred.predecir_baseline(historico, jugados_features)
    metricas = []
    for nombre, p in [('Ensemble final', p_actual), ('Baseline frecuencias', p_base)]:
        m, _ = cal.evaluar(jugados_features['result'], p, '2026/27 jugados', nombre, 1.)
        metricas.append(m)
    tabla_actual = final.construir_tabla(jugados_features, p_actual, p_base)
    print('\n--- EVALUACION SECUENCIAL 2026/27 ---\n')
    print(pd.DataFrame(metricas).round(5).to_string(index=False))
    # Pronosticos futuros: mismos parametros; ninguna estadistica de partidos pendientes.
    futuro = construir_features(pendientes, h, calendario, ratings, congelado=True)
    if set(features) - set(futuro.columns):
        raise ValueError('Faltan features futuras')
    p = cal.validar_probabilidades(predecir(futuro[features]))
    # El componente Poisson da la forma de los marcadores dentro de cada resultado.
    modelo_poisson = pred.entrenar_poisson(historico, ajustado=True, alpha=0.1)
    _, lh, la = pred.predecir_poisson(modelo_poisson, futuro)
    tabla = futuro[['fixture_id'] + KEYS].copy()
    tabla['snapshot_date'] = corte
    tabla['prob_away'], tabla['prob_draw'], tabla['prob_home'] = p.T
    tabla['prediction'] = np.asarray(pred.CLASSES)[p.argmax(axis=1)]
    tabla['lambda_home'], tabla['lambda_away'] = lh, la
    tabla['expected_points_home'] = 3*p[:, 2] + p[:, 1]
    tabla['expected_points_away'] = 3*p[:, 0] + p[:, 1]
    filas = []
    medias_h, medias_a, modos_h, modos_a, modos_p = [], [], [], [], []
    for i, fila in enumerate(tabla.itertuples(index=False)):
        gh, ga, q = distribucion_marcadores(lh[i], la[i], p[i])
        j = int(q.argmax())
        medias_h.append(q @ gh); medias_a.append(q @ ga)
        modos_h.append(gh[j]); modos_a.append(ga[j]); modos_p.append(q[j])
        filas.append(pd.DataFrame({'fixture_id': fila.fixture_id, 'home_goals': gh, 'away_goals': ga, 'probability': q}))
    tabla['expected_goals_home'], tabla['expected_goals_away'] = medias_h, medias_a
    tabla['modal_home_goals'], tabla['modal_away_goals'], tabla['modal_score_probability'] = modos_h, modos_a, modos_p
    marcadores = pd.concat(filas, ignore_index=True)
    np.testing.assert_allclose(marcadores.groupby('fixture_id')['probability'].sum(), 1, atol=1e-10, rtol=0)
    print('\n--- PREDICCIONES PROXIMOS 10 PARTIDOS ---\n')
    print(tabla[['date', 'home_team_id', 'away_team_id', 'prob_home', 'prob_draw', 'prob_away', 'modal_home_goals', 'modal_away_goals']].head(10).to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    print('\n--- COBERTURA DE FEATURES FUTURAS ---')
    print(futuro[features].notna().mean().mul(100).round(2).to_string())
    outputs = {'forecast_current_metrics.csv': pd.DataFrame(metricas), 'forecast_current_played.csv': tabla_actual,
               'features_current_future.csv': futuro, 'predictions_current_future.csv': tabla,
               'future_score_probabilities.csv': marcadores}
    for nombre, df in outputs.items():
        df.to_csv(pred.PROCESSED_DIR / nombre, index=False)
        print(f'[OK] {nombre} | {len(df)} filas')
    print('[OK] Probabilidades de marcadores coherentes con el Ensemble 1X2')
    print('Nota: pronostico estatico; solo los dias entre fechas programadas varian con el calendario futuro.')


if __name__ == '__main__':
    main()
