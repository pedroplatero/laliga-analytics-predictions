"""Métricas descriptivas del histórico, independientes de Streamlit."""
import pandas as pd


def resumen_temporadas(matches):
    df = matches.assign(
        total_goals=matches.home_goals + matches.away_goals,
        home_win=matches.result.eq('H'),
        draw=matches.result.eq('D'),
        away_win=matches.result.eq('A'),
    )
    summary = df.groupby('season', as_index=False).agg(
        partidos=('result', 'size'),
        goles_pp=('total_goals', 'mean'),
        goles_local=('home_goals', 'mean'),
        goles_visitante=('away_goals', 'mean'),
        local=('home_win', 'mean'),
        empate=('draw', 'mean'),
        visitante=('away_win', 'mean'),
    ).sort_values('season')
    for c in ['local', 'empate', 'visitante']:
        summary[c] *= 100
    summary['ventaja_local'] = summary.local - summary.visitante
    return summary


def rendimiento_temporadas(matches):
    # Cada encuentro genera dos observaciones, una por club.
    home = matches[['season','home_team_id','home_goals','away_goals']].rename(
        columns={'home_team_id':'team_id','home_goals':'gf','away_goals':'gc'})
    away = matches[['season','away_team_id','away_goals','home_goals']].rename(
        columns={'away_team_id':'team_id','away_goals':'gf','home_goals':'gc'})
    long = pd.concat([home, away], ignore_index=True)
    long['points'] = long.gf.gt(long.gc).astype(int)*3 + long.gf.eq(long.gc).astype(int)
    return long.groupby(['season','team_id'], as_index=False).agg(
        partidos=('points','size'), puntos=('points','sum'),
        puntos_pp=('points','mean'), goles_pp=('gf','mean'),
        goles_contra_pp=('gc','mean'))


def calcular_ascensos(primera, segunda):
    origin = rendimiento_temporadas(segunda).rename(columns={'season':'temporada_segunda'})
    origin['season'] = origin.temporada_segunda.map(
        lambda s: f'{int(s.split("/")[0])+1}/{(int(s.split("/")[0])+2)%100:02d}')
    destination = rendimiento_temporadas(primera)
    asc = origin.merge(destination, on=['season','team_id'], how='inner',
                       suffixes=('_segunda','_primera'), validate='one_to_one')
    asc['variacion_puntos'] = asc.puntos_pp_primera - asc.puntos_pp_segunda
    factors = pd.DataFrame([
        {'Métrica': label, 'Segunda': asc[f'{col}_segunda'].mean(),
         'Primera': asc[f'{col}_primera'].mean()}
        for col,label in [('puntos_pp','Puntos / partido'),('goles_pp','GF / partido'),
                          ('goles_contra_pp','GC / partido')]
    ])
    factors['Factor'] = factors.Primera.div(factors.Segunda.where(factors.Segunda != 0))
    factors['Variación (%)'] = (factors.Factor - 1)*100
    return asc, factors
