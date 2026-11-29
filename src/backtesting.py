"""Backtesting estatico, aislado de produccion. Ejecutar python -m src.backtesting."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src import simulation as sim

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed'
OUTPUT = ROOT / 'data' / 'backtesting'
SEASONS = ('2024/25', '2025/26')
KEYS = ['season', 'date', 'home_team_id', 'away_team_id']
EVENTS = {'champion': (1, 1), 'top4': (1, 4), 'relegation': (18, 20)}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def validar_temporada(raw):
    ids = sorted(set(raw.home_team_id) | set(raw.away_team_id))
    require(len(ids) == 20 and len(raw) == 380, 'Temporada incompleta')
    require(set(zip(raw.home_team_id, raw.away_team_id)) ==
            {(h,a) for h in ids for a in ids if h != a}, 'Calendario incorrecto')
    sim.goles_validos(raw)
    require(np.array_equal(np.select([raw.home_goals > raw.away_goals,
        raw.home_goals < raw.away_goals], ['H','A'], default='D'), raw.result.to_numpy()), 'Resultados incoherentes')
    return ids


def elegir_corte(raw, jornada):
    # Fecha completa mas proxima a 10*jornada partidos acumulados.
    acumulado = raw.groupby('date').size().sort_index().cumsum()
    return (acumulado - jornada * 10).abs().idxmin()


def separar(raw, corte):
    known = raw.loc[raw.date <= corte].copy()
    # Lista blanca: nunca entregar marcadores, resultado ni estadisticas futuros.
    future = raw.loc[raw.date > corte, ['fixture_id'] + KEYS].copy()
    require(len(known) > 0 and len(future) > 0 and len(known)+len(future)==380, 'Corte incorrecto')
    require(known.date.max() < future.date.min(), 'Solapamiento temporal')
    calendar = raw[['fixture_id'] + KEYS].copy()
    return known, future, calendar


def tabla_real(raw, ids):
    # Mismo criterio de desempate aproximado que produccion. No es tabla oficial.
    empty = raw.iloc[:0][['fixture_id'] + KEYS].copy()
    r = sim.simular(raw, empty, [], ids, n=1, seed=42)
    return pd.DataFrame({'team_id': ids, 'actual_points': r['points'][0],
                         'actual_position': r['positions'][0]})


def extrapolar(known, ids):
    rows = []
    for t in ids:
        h = known.loc[known.home_team_id == t]
        a = known.loc[known.away_team_id == t]
        n = len(h)+len(a)
        require(n > 0, 'Equipo sin partidos en corte PPG')
        pts = 3*((h.result=='H').sum()+(a.result=='A').sum())+(h.result=='D').sum()+(a.result=='D').sum()
        gf = h.home_goals.sum()+a.away_goals.sum()
        ga = h.away_goals.sum()+a.home_goals.sum()
        rows.append((t,n,pts,38*pts/n,(gf-ga)/n,gf/n))
    b = pd.DataFrame(rows, columns=['team_id','played_team','baseline_current_points','baseline_points','gd_ppg','gf_ppg'])
    b = b.sort_values(['baseline_points','gd_ppg','gf_ppg','team_id'], ascending=[False,False,False,True]).reset_index(drop=True)
    b['baseline_rank'] = np.arange(1,len(ids)+1)
    return b.drop(columns=['gd_ppg','gf_ppg'])


def generar_predicciones(known, future, calendar, previous, segunda, model):
    from src import features as feat, forecast as fc, prediction as pred, calibration as cal
    predecir, features, poisson = model
    # Elo se recalcula solo con temporadas previas y partidos ya conocidos.
    past = pd.concat([previous[KEYS+['result']],known[KEYS+['result']]], ignore_index=True)
    past = past.sort_values(KEYS).reset_index(drop=True)
    past['match_id'] = np.arange(len(past))
    segunda_past = segunda.loc[segunda.date <= known.date.max()].copy()
    _, ratings = feat.calcular_elo(past, segunda_past)
    h = fc.formato_equipos(known)
    calendario = fc.formato_equipos(calendar, estadisticas=False)
    X = fc.construir_features(future, h, calendario, ratings, congelado=True)
    require(len(X)==len(future) and X.fixture_id.tolist()==future.fixture_id.tolist(), 'Features desalineadas')
    p = cal.validar_probabilidades(predecir(X[features]))
    _, lh, la = pred.predecir_poisson(poisson, X)
    table = X[['fixture_id']+KEYS].copy()
    table['prob_away'], table['prob_draw'], table['prob_home'] = p.T
    scores = []
    for i, f in enumerate(table.fixture_id):
        gh, ga, q = fc.distribucion_marcadores(lh[i],la[i],p[i])
        scores.append(pd.DataFrame({'fixture_id': f,'home_goals': gh,'away_goals': ga,'probability': q}))
    distributions = sim.preparar_distribuciones(table, pd.concat(scores,ignore_index=True))
    return table, distributions


def ejecutar_simulacion(known, predictions, distributions, ids, names, n, seed):
    # Limitar matrices 3D a lotes de 10.000; conservar solo salidas 2D.
    sizes = [min(10000,n-i) for i in range(0,n,10000)]
    children = np.random.SeedSequence(seed).spawn(len(sizes))
    parts = []
    for size, child in zip(sizes,children):
        r = sim.simular(known,predictions,distributions,ids,n=size,seed=child)
        parts.append(r)
    result = {k: (parts[0][k] if k in ('current_points','expected_points') else np.concatenate([r[k] for r in parts],axis=0)) for k in parts[0]}
    summary, positions, _ = sim.resumir(result,ids,names)
    return summary, positions


def evaluar(summary, real, baseline):
    t = summary.merge(real,on='team_id',validate='one_to_one').merge(baseline,on='team_id',validate='one_to_one')
    require(len(t)==20 and t.current_points.eq(t.baseline_current_points).all(), 'Puntos del corte incoherentes')
    t['points_error'] = t.mean_points-t.actual_points
    t['baseline_points_error'] = t.baseline_points-t.actual_points
    t['position_error'] = t.projected_rank-t.actual_position
    t['baseline_position_error'] = t.baseline_rank-t.actual_position
    t['covered_90'] = t.actual_points.between(t.points_p05,t.points_p95)
    metrics = {}
    for method, pe, re, rank in [('ensemble','points_error','position_error','projected_rank'),('ppg','baseline_points_error','baseline_position_error','baseline_rank')]:
        metrics[f'{method}_mae_points'] = t[pe].abs().mean()
        metrics[f'{method}_rmse_points'] = np.sqrt((t[pe]**2).mean())
        metrics[f'{method}_mae_position'] = t[re].abs().mean()
        metrics[f'{method}_spearman'] = spearmanr(t[rank],t.actual_position).statistic
    metrics['coverage_90'] = t.covered_90.mean()
    metrics['mean_interval_width'] = (t.points_p95-t.points_p05).mean()
    for event,(lo,hi) in EVENTS.items():
        t[f'actual_{event}'] = t.actual_position.between(lo,hi).astype(int)
        metrics[f'brier_{event}'] = ((t[f'prob_{event}']-t[f'actual_{event}'])**2).mean()
    return t, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulations',type=int,default=50000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--seasons',nargs='+',choices=SEASONS,default=list(SEASONS))
    parser.add_argument('--cuts',nargs='+',type=int,choices=[10,20,30],default=[10,20,30])
    args = parser.parse_args()
    require(100 <= args.simulations <= 50000 and args.seed >= 0,'Configuracion de simulacion incorrecta')
    require(len(set(args.seasons))==len(args.seasons) and len(set(args.cuts))==len(args.cuts),'Escenarios repetidos')
    from src import prediction as pred, explainability as xai, final_evaluation as final
    final.verificar_configuracion()
    require(list(pred.CLASSES)==['A','D','H'],'Orden de clases inesperado')
    dataset = pred.cargar_dataset()
    raw = pd.read_csv(DATA/'historical_primera.csv',parse_dates=['date'])
    segunda = pd.read_csv(DATA/'historical_segunda.csv',parse_dates=['date'])
    teams = pd.read_csv(DATA/'teams.csv').set_index('team_id').team_name
    for df in (raw,dataset,segunda):
        df['date'] = pd.to_datetime(df.date).dt.normalize()
        require(df[KEYS].notna().all().all() and not df.duplicated(KEYS).any(),'Claves invalidas')
    raw = raw.sort_values(KEYS).reset_index(drop=True)
    raw['fixture_id'] = 'bt_'+raw.index.astype(str)
    checked = raw[KEYS+['home_goals','away_goals','result']].merge(dataset[KEYS+['home_goals','away_goals','result']],on=KEYS,validate='one_to_one',suffixes=('_raw','_feat'))
    require(len(checked)==len(raw)==len(dataset)==2660,'Historico y features distintos')
    for c in ('home_goals','away_goals','result'):
        require(checked[f'{c}_raw'].eq(checked[f'{c}_feat']).all(),'Resultados de entrenamiento distintos')
    rows, details, positions = [], [], []
    for season in args.seasons:
        full = raw.loc[raw.season==season].copy()
        ids = validar_temporada(full)
        names = teams.reindex(ids)
        require(names.notna().all(),'Faltan nombres de equipos')
        previous = raw.loc[raw.date < full.date.min()].copy()
        train = dataset.loc[dataset.date < full.date.min()].copy().reset_index(drop=True)
        expected = 1900 if season=='2024/25' else 2280
        require(len(train)==len(previous)==expected and season not in set(train.season),'Entrenamiento temporal incorrecto')
        predecir, features, temp = xai.entrenar_ensemble(train)
        require(len(features)==45 and temp==1,'Configuracion inesperada')
        poisson = pred.entrenar_poisson(train,ajustado=True,alpha=0.1)
        print(f'\n--- {season} | Entrenamiento: {len(train)} ---',flush=True)
        for cut in args.cuts:
            date = elegir_corte(full,cut)
            known,future,calendar = separar(full,date)
            print(f'J{cut} aprox. | {date.date()} | Jugados {len(known)} | Pendientes {len(future)}',flush=True)
            predictions, distributions = generar_predicciones(known,future,calendar,previous,segunda,(predecir,features,poisson))
            summary,pos = ejecutar_simulacion(known,predictions,distributions,ids,names,args.simulations,args.seed+int(season[:4])*100+cut)
            # Resultados posteriores solo se consultan para evaluar, no para predecir.
            detail, metrics = evaluar(summary,tabla_real(full,ids),extrapolar(known,ids))
            metadata = {'season':season,'cut_target':cut,'cut_date':str(date.date()),'played':len(known),'pending':len(future),'train_matches':len(train),'simulations':args.simulations,'seed':args.seed+int(season[:4])*100+cut,'evaluation':'exploratory' if season=='2024/25' else 'retrospective_test'}
            rows.append({**metadata,**metrics})
            details.append(detail.assign(**metadata)); positions.append(pos.assign(**metadata))
            print(f'[OK] MAE puntos {metrics["ensemble_mae_points"]:.3f} | PPG {metrics["ppg_mae_points"]:.3f} | MAE posicion {metrics["ensemble_mae_position"]:.3f} | Cobertura {metrics["coverage_90"]:.1%}',flush=True)
    # Pruebas parciales no sustituyen resultados definitivos.
    complete = set(args.seasons)==set(SEASONS) and set(args.cuts)=={10,20,30} and args.simulations==50000
    out = OUTPUT if complete else OUTPUT/'pruebas'
    out.mkdir(parents=True,exist_ok=True)
    for name,df in [('backtesting_metrics.csv',pd.DataFrame(rows)),('backtesting_teams.csv',pd.concat(details,ignore_index=True)),('backtesting_positions.csv',pd.concat(positions,ignore_index=True))]:
        df.to_csv(out/name,index=False)
        print(f'[OK] {name} | {len(df)} filas')
    print(pd.DataFrame(rows).drop(columns=['evaluation','seed']).round(4).to_string(index=False))
    print(f'[OK] Backtesting finalizado | {out}')
    print('Nota: calendario definitivo conocido retrospectivamente; desempate aproximado; configuracion 2024/25 exploratoria.')


if __name__=='__main__':
    main()
