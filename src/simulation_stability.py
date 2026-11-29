"""Convergencia Monte Carlo por lotes independientes, sin sobrescribir la simulacion principal.
Ejecutar: python -m src.simulation_stability --batches 5 --simulations 10000 --seed 42
"""
import argparse
import numpy as np
import pandas as pd
from src import simulation as sim

PROB_COLS = ['prob_champion', 'prob_top4', 'prob_top6', 'prob_top7', 'prob_relegation']
ARRAY_KEYS = ['points', 'gf', 'ga', 'wins', 'draws', 'losses', 'positions']


def combinar_lotes(lotes):
    combinado = {key: np.concatenate([r[key] for r in lotes], axis=0) for key in ARRAY_KEYS}
    for key in ['current_points', 'expected_points']:
        for r in lotes[1:]:
            np.testing.assert_allclose(r[key], lotes[0][key], rtol=0, atol=1e-10)
        combinado[key] = lotes[0][key].copy()
    return combinado


def comparar_lotes(summaries, pooled, n):
    base = summaries[0].set_index('team_id')
    pooled = pooled.set_index('team_id').loc[base.index]
    total = n * len(summaries)
    tabla = []
    for col in PROB_COLS:
        # Lote inicial vs todos los demas: muestras disjuntas.
        p1 = base[col].to_numpy()
        p2 = np.stack([s.set_index('team_id').loc[base.index, col].to_numpy()
                       for s in summaries[1:]]).mean(axis=0)
        pp = pooled[col].to_numpy()
        se = np.sqrt(pp * (1-pp) * (1/n + 1/(total-n)))
        # Estadistico orientativo: aproximacion normal poco fiable en eventos raros.
        z = np.divide(np.abs(p1-p2), se, out=np.zeros_like(se), where=se>0)
        mat = np.stack([s.set_index('team_id').loc[base.index, col].to_numpy() for s in summaries])
        for i, t in enumerate(base.index):
            tabla.append({'team_id':t, 'team_name':base.loc[t,'team_name'], 'metric':col,
                          'first_probability':p1[i], 'other_batches_probability':p2[i],
                          'pooled_probability':pp[i], 'delta_pooled_pp':100*(pp[i]-p1[i]),
                          'batch_std_pp':100*mat[:,i].std(ddof=1),
                          'batch_min':mat[:,i].min(), 'batch_max':mat[:,i].max(),
                          'disjoint_gap_pp':100*abs(p1[i]-p2[i]),
                          'approx_z_disjoint':z[i],
                          'normal_approx_ok':bool(min(n*pp[i],n*(1-pp[i]))>=10)})
    return pd.DataFrame(tabla)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batches', type=int, default=5)
    parser.add_argument('--simulations', type=int, default=10000, help='Simulaciones por lote')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    sim.require(2<=args.batches<=20 and 1000<=args.simulations<=20000 and args.batches*args.simulations<=100000,
                'Usar 2-20 lotes, 1000-20000 simulaciones/lote y maximo 100000 totales')
    sim.require(args.seed>=0,'Semilla negativa')
    actual, jugados, pred, scores, ids, names, corte = sim.cargar_datos()
    dist = sim.preparar_distribuciones(pred,scores)
    total = args.batches * args.simulations
    print('='*60+'\nLALIGA - ESTABILIDAD MONTE CARLO\n'+'='*60)
    print(f'Corte: {corte.date()} | Jugados: {len(jugados)} | Pendientes: {len(pred)}')
    print(f'Lotes: {args.batches} | Simulaciones/lote: {args.simulations} | Total: {total}')
    # Mantener semilla inicial para reproducir la primera ejecucion.
    # Generar semillas independientes para el resto usando SeedSequence.
    seeds = [args.seed] + [int(s.generate_state(1,dtype=np.uint64)[0]) for s in np.random.SeedSequence(args.seed).spawn(args.batches-1)]
    lotes, summaries, runs = [], [], []
    for i, seed in enumerate(seeds, 1):
        r = sim.simular(jugados,pred,dist,ids,n=args.simulations,seed=seed)
        summary, _, _ = sim.resumir(r,ids,names)
        lotes.append(r)
        summaries.append(summary)
        runs.append(summary.assign(batch=i, seed=str(seed), simulations=args.simulations))
        print(f'[OK] Lote {i}/{args.batches} | Semilla {seed}',flush=True)
    pooled, positions, hist = sim.resumir(combinar_lotes(lotes),ids,names)
    comparison = comparar_lotes(summaries, pooled, args.simulations)
    initial = summaries[0].set_index('team_id')
    display = pooled[['projected_rank','team_name','team_id','mean_points','mean_position','prob_champion','prob_top4','prob_relegation']].copy()
    display['delta_points'] = display.mean_points - display.team_id.map(initial.mean_points)
    display['delta_position'] = display.mean_position - display.team_id.map(initial.mean_position)
    for col in ['prob_champion','prob_top4','prob_relegation']:
        display['delta_'+col+'_pp'] = 100*(display[col]-display.team_id.map(initial[col]))
        display[col] *= 100
    print('\n--- CLASIFICACION AGRUPADA (PROBABILIDADES EN %) ---\n')
    print(display.drop(columns=['team_id']).round(3).to_string(index=False))
    print('\n--- ESTABILIDAD: PRIMER LOTE VS TOTAL AGRUPADO ---\n')
    diagnostic = comparison.assign(abs_delta_pp=comparison.delta_pooled_pp.abs()).groupby('metric',as_index=False).agg(
        max_abs_delta_pp=('abs_delta_pp','max'),mean_abs_delta_pp=('abs_delta_pp','mean'),max_batch_std_pp=('batch_std_pp','max'))
    print(diagnostic.round(4).to_string(index=False))
    print(f'\nMaxima diferencia puntos medios: {display.delta_points.abs().max():.4f}')
    print(f'Error estandar teorico maximo agrupado: {50/np.sqrt(total):.4f} pp')
    print(f'Margen normal aproximado 95% maximo: +/- {98/np.sqrt(total):.4f} pp')
    print('Nota: primer lote incluido en total; comparacion descriptiva, no independiente.')
    print('No mide incertidumbre del modelo, solo variacion de muestreo Monte Carlo.')
    meta=pd.DataFrame([{'snapshot_date':corte.date(),'simulations':total,'batches':args.batches,
        'simulations_per_batch':args.simulations,'seed':args.seed,'played':len(jugados),'pending':len(pred),
        'method':'static_independent_matches','tie_break':'points,h2h_points,h2h_gd,global_gd,gf,random',
        'probability_unit':'fraction','rank_order':'mean_position'}])
    for name,df in [('simulation_stability_runs.csv',pd.concat(runs,ignore_index=True)),
                    ('simulation_stability_comparison.csv',comparison),('simulation_stability_summary.csv',pooled),
                    ('simulation_stability_positions.csv',positions),('simulation_stability_points.csv',hist),
                    ('simulation_stability_metadata.csv',meta)]:
        df.to_csv(sim.PROCESSED_DIR/name,index=False)
        print(f'[OK] {name} | {len(df)} filas')
    print('[OK] Simulacion original preservada')


if __name__ == '__main__':
    main()
