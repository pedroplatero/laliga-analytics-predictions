"""Simulacion Monte Carlo estatica de LaLiga.
Ejecutar: python -m src.simulation --simulations 10000 --seed 42
Desempate aproximado: puntos, puntos y diferencia de goles en enfrentamientos
entre empatados, diferencia global, goles a favor, sorteo reproducible.
No reproduce todas las reglas federativas ni asignaciones UEFA.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parents[1] / 'data' / 'processed'
KEYS = ['season', 'date', 'home_team_id', 'away_team_id']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def goles_validos(df):
    a = df[['home_goals', 'away_goals']].to_numpy(dtype=float)
    require(np.isfinite(a).all() and (a >= 0).all() and (a == np.floor(a)).all(), 'Marcadores no validos')
    return a.astype(np.int32)


def cargar_datos(directory=PROCESSED_DIR):
    actual = pd.read_csv(directory / 'matches_current.csv', parse_dates=['date'], dtype={'fixture_id': str})
    pred = pd.read_csv(directory / 'predictions_current_future.csv', parse_dates=['date', 'snapshot_date'], dtype={'fixture_id': str})
    scores = pd.read_csv(directory / 'future_score_probabilities.csv', dtype={'fixture_id': str})
    teams = pd.read_csv(directory / 'teams.csv')
    flags = actual.played.astype(str).str.lower().map({'true': True, 'false': False, '1': True, '0': False})
    require(flags.notna().all(), 'Estados played invalidos')
    actual['played'] = flags.astype(bool)
    require(actual[KEYS + ['fixture_id']].notna().all().all(), 'Claves ausentes')
    require(set(actual.season) == {'2026/27'}, 'Temporada inesperada')
    require(actual.fixture_id.is_unique and pred.fixture_id.is_unique and pred.fixture_id.notna().all(), 'Fixture ID duplicado o ausente')
    ids = sorted(set(actual.home_team_id) | set(actual.away_team_id))
    require(len(ids) == 20 and len(actual) == 380, 'Calendario no valido')
    require(set(zip(actual.home_team_id, actual.away_team_id)) == {(h,a) for h in ids for a in ids if h != a}, 'Calendario incompleto')
    jugados = actual[actual.played].copy()
    pendientes = actual[~actual.played].copy()
    require(len(jugados) > 0 and len(pendientes) > 0, 'Se necesitan partidos jugados y pendientes')
    corte = jugados.date.max().normalize()
    require(pred.snapshot_date.notna().all() and pred.snapshot_date.dt.normalize().eq(corte).all(), 'Snapshot obsoleto: ejecutar forecast de nuevo')
    require(pendientes.date.min().normalize() > corte, 'Pendientes anteriores al corte: revisar datos')
    require(set(pendientes.fixture_id) == set(pred.fixture_id) == set(scores.fixture_id), 'IDs de predicciones/marcadores no coinciden con pendientes')
    pred = pred.set_index('fixture_id').loc[pendientes.fixture_id].reset_index()
    for key in KEYS:
        a, b = pendientes[key].reset_index(drop=True), pred[key]
        if key == 'date':
            a, b = a.dt.normalize(), b.dt.normalize()
        require(a.eq(b).all(), f'Predicciones desactualizadas: {key}')
    require(not scores.duplicated(['fixture_id', 'home_goals', 'away_goals']).any(), 'Marcadores duplicados')
    goles_validos(jugados)
    goles_validos(scores)
    probs = pred[['prob_home','prob_draw','prob_away']].to_numpy(float)
    require(np.isfinite(probs).all() and (probs >= 0).all(), 'Probabilidades 1X2 invalidas')
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-8, rtol=0)
    require(teams.team_id.is_unique, 'Equipos duplicados')
    names = teams.set_index('team_id').team_name.reindex(ids)
    require(names.notna().all(), 'Faltan nombres de equipos')
    return actual, jugados, pred, scores, ids, names, corte


def preparar_distribuciones(pred, scores):
    grupos = {k: g for k, g in scores.groupby('fixture_id', sort=False)}
    distribuciones = []
    for row in pred.itertuples(index=False):
        g = grupos[row.fixture_id]
        goles = goles_validos(g)
        q = g.probability.to_numpy(float)
        require(np.isfinite(q).all() and (q >= 0).all(), 'Probabilidades de marcadores invalidas')
        np.testing.assert_allclose(q.sum(), 1, atol=1e-8, rtol=0)
        h, a = goles.T
        np.testing.assert_allclose([q[h>a].sum(), q[h==a].sum(), q[h<a].sum()], [row.prob_home, row.prob_draw, row.prob_away], atol=1e-8, rtol=0)
        distribuciones.append((h, a, q/q.sum()))
    return distribuciones


def simular(jugados, pred, distribuciones, ids, n=10000, seed=42):
    require(n > 0 and len(pred) == len(distribuciones), 'Configuracion de simulacion incorrecta')
    rng = np.random.default_rng(seed)
    idx = {t:i for i,t in enumerate(ids)}
    k = len(ids)
    # Una fila por temporada; columnas por equipo.
    puntos = np.zeros((n,k), dtype=np.int32)
    gf = np.zeros_like(puntos); gc = np.zeros_like(puntos)
    ganados = np.zeros_like(puntos); empatados = np.zeros_like(puntos); perdidos = np.zeros_like(puntos)
    # Matrices de resultados directos, acumuladas para cada temporada.
    directos_pts = np.zeros((n,k,k), dtype=np.int16)
    directos_dg = np.zeros((n,k,k), dtype=np.int32)
    empates_liga = np.zeros(n, dtype=np.int32)
    puntos_esperados = np.zeros(k, dtype=float)
    actuales = np.zeros(k, dtype=np.int32)
    partidos = np.zeros(k, dtype=np.int32)

    def acumular(h,a,x,y):
        win = x > y; draw = x == y; loss = x < y
        ph = 3*win + draw; pa = 3*loss + draw
        puntos[:,h] += ph; puntos[:,a] += pa
        gf[:,h] += x; gf[:,a] += y
        gc[:,h] += y; gc[:,a] += x
        ganados[:,h] += win; ganados[:,a] += loss
        empatados[:,h] += draw; empatados[:,a] += draw
        perdidos[:,h] += loss; perdidos[:,a] += win
        directos_pts[:,h,a] += ph; directos_pts[:,a,h] += pa
        directos_dg[:,h,a] += x-y; directos_dg[:,a,h] += y-x
        empates_liga[:] += draw
        partidos[h] += 1; partidos[a] += 1

    for r in jugados.itertuples(index=False):
        h,a = idx[r.home_team_id],idx[r.away_team_id]
        x,y = int(r.home_goals),int(r.away_goals)
        acumular(h,a,x,y)
    actuales[:] = puntos[0]
    puntos_esperados[:] = actuales
    for r,(gh,ga,q) in zip(pred.itertuples(index=False), distribuciones):
        h,a = idx[r.home_team_id],idx[r.away_team_id]
        sorteos = rng.choice(len(q), size=n, p=q)
        acumular(h,a,gh[sorteos],ga[sorteos])
        puntos_esperados[h] += 3*r.prob_home+r.prob_draw
        puntos_esperados[a] += 3*r.prob_away+r.prob_draw
    require((partidos == 2*(k-1)).all(), 'Numero final de partidos incorrecto')
    np.testing.assert_array_equal(ganados+empatados+perdidos, np.full_like(puntos,2*(k-1)))
    np.testing.assert_array_equal(puntos, 3*ganados+empatados)
    np.testing.assert_array_equal(gf.sum(1),gc.sum(1))
    np.testing.assert_array_equal(ganados.sum(1),perdidos.sum(1))
    np.testing.assert_array_equal(puntos.sum(1),3*(len(jugados)+len(pred))-empates_liga)
    # Miniliga entre todos los equipos empatados a puntos.
    empatados_pts = puntos[:,:,None] == puntos[:,None,:]
    h2h_pts = (directos_pts * empatados_pts).sum(axis=2)
    h2h_dg = (directos_dg * empatados_pts).sum(axis=2)
    # Desempate residual aleatorio reproducible; no depende del orden alfabetico.
    orden = np.lexsort((rng.random((n,k)), -gf, -(gf-gc), -h2h_dg, -h2h_pts, -puntos), axis=1)
    posiciones = np.empty_like(orden)
    np.put_along_axis(posiciones,orden,np.broadcast_to(np.arange(1,k+1),(n,k)),axis=1)
    np.testing.assert_array_equal(np.sort(posiciones,axis=1),np.broadcast_to(np.arange(1,k+1),(n,k)))
    return {'points':puntos,'gf':gf,'ga':gc,'wins':ganados,'draws':empatados,'losses':perdidos,'positions':posiciones,'current_points':actuales,'expected_points':puntos_esperados}


def resumir(resultados, ids, names):
    p = resultados['points']; pos = resultados['positions']; n,k = p.shape
    probs = np.array([(pos==i).mean(axis=0) for i in range(1,k+1)]).T
    np.testing.assert_allclose(probs.sum(0),1,atol=1e-12)
    np.testing.assert_allclose(probs.sum(1),1,atol=1e-12)
    summary = pd.DataFrame({'team_id':ids,'team_name':list(names), 'current_points':resultados['current_points'],
        'expected_points':resultados['expected_points'],'mean_points':p.mean(0),'points_std':p.std(0),
        'points_p05':np.quantile(p,.05,axis=0),'points_p50':np.quantile(p,.5,axis=0),'points_p95':np.quantile(p,.95,axis=0),
        'mean_position':pos.mean(0),'modal_position':probs.argmax(1)+1,'mean_goals_for':resultados['gf'].mean(0),'mean_goals_against':resultados['ga'].mean(0),
        'prob_champion':probs[:,0],'prob_top4':probs[:,:4].sum(1),'prob_top6':probs[:,:6].sum(1),'prob_top7':probs[:,:7].sum(1),'prob_relegation':probs[:,-3:].sum(1)})
    # Control del muestreo contra esperanza analitica; tolerancia 6 errores estandar + epsilon.
    diff = np.abs(summary.mean_points-summary.expected_points)
    require((diff <= 6*summary.points_std/np.sqrt(n)+1e-7).all(),'Medias simuladas no coinciden con la esperanza analitica')
    for c, total in [('prob_champion',1),('prob_top4',4),('prob_top6',6),('prob_top7',7),('prob_relegation',3)]:
        np.testing.assert_allclose(summary[c].sum(),total,atol=1e-12)
    summary = summary.sort_values(['mean_position','mean_points'],ascending=[True,False]).reset_index(drop=True)
    summary.insert(0,'projected_rank',np.arange(1,k+1))
    positions = pd.DataFrame(probs, columns=[f'position_{i}' for i in range(1,k+1)])
    positions.insert(0,'team_id',ids)
    hist = []
    for j,t in enumerate(ids):
        vals, counts = np.unique(p[:,j],return_counts=True)
        hist.append(pd.DataFrame({'team_id':t,'points':vals,'count':counts,'probability':counts/n}))
    return summary, positions, pd.concat(hist,ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulations',type=int,default=10000)
    parser.add_argument('--seed',type=int,default=42)
    args = parser.parse_args()
    require(0 < args.simulations <= 100000,'Simulaciones: usar entre 1 y 100000 (memoria)')
    print('='*60+'\nLALIGA - SIMULACION MONTE CARLO\n'+'='*60)
    actual,jugados,pred,scores,ids,names,corte = cargar_datos()
    print(f'Corte: {corte.date()} | Jugados: {len(jugados)} | Pendientes: {len(pred)}')
    print(f'Simulaciones: {args.simulations} | Semilla: {args.seed}')
    distribuciones = preparar_distribuciones(pred,scores)
    print('[OK] Distribuciones de marcadores y probabilidades 1X2 verificadas')
    r = simular(jugados,pred,distribuciones,ids,args.simulations,args.seed)
    summary,positions,hist = resumir(r,ids,names)
    print('[OK] 38 partidos por equipo; puntos, goles y posiciones coherentes')
    print('[OK] Esperanza de puntos y probabilidades de clasificacion verificadas')
    cols=['projected_rank','team_name','current_points','mean_points','points_p05','points_p95','mean_position','prob_champion','prob_top4','prob_relegation']
    display=summary[cols].copy()
    for c in ['prob_champion','prob_top4','prob_relegation']:
        display[c] *= 100
    print('\n--- CLASIFICACION PROYECTADA (PROBABILIDADES EN %) ---\n')
    print(display.round(2).to_string(index=False))
    print('\n--- CONTROL DE MONTE CARLO ---\n')
    print(f'Maxima diferencia puntos medios vs esperados: {np.abs(summary.mean_points-summary.expected_points).max():.4f}')
    print(f'Error estandar maximo teorico de una probabilidad: {50/np.sqrt(args.simulations):.3f} pp')
    meta=pd.DataFrame([{'snapshot_date':corte.date(),'simulations':args.simulations,'seed':args.seed,'played':len(jugados),'pending':len(pred),'method':'static_independent_matches','tie_break':'points,h2h_points,h2h_gd,global_gd,gf,random','probability_unit':'fraction','rank_order':'mean_position'}])
    for file,df in [('simulation_summary.csv',summary),('simulation_position_probabilities.csv',positions),('simulation_points_distribution.csv',hist),('simulation_metadata.csv',meta)]:
        df.to_csv(PROCESSED_DIR/file,index=False)
        print(f'[OK] {file} | {len(df)} filas')
    print('Nota: simulacion estatica; desempate aproximado; top4/top6/top7 no equivalen a plazas UEFA garantizadas.')


if __name__ == '__main__':
    main()
