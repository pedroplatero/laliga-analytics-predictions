"""Public, results-only fallback. No third-party photos or restricted CSVs."""
import pandas as pd
import requests
import streamlit as st
import plotly.express as px

SOURCE = 'https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/es.1.json'
REPO = 'https://github.com/openfootball/football.json'

@st.cache_data(ttl=3600, show_spinner=False)
def load_open_matches():
    r = requests.get(SOURCE, timeout=30)
    r.raise_for_status()
    records = []
    for match in r.json()['matches']:
        score = match.get('score')
        ft = score.get('ft') if isinstance(score, dict) else None
        played = isinstance(ft, list) and len(ft) == 2 and all(isinstance(v, int) for v in ft)
        records.append(dict(jornada=match.get('round', ''), fecha=match['date'], local=match['team1'], visitante=match['team2'], goles_local=ft[0] if played else None, goles_visitante=ft[1] if played else None, disputado=played))
    df = pd.DataFrame(records)
    df['fecha'] = pd.to_datetime(df['fecha'], errors='raise')
    if len(df) != 380 or len(set(df.local) | set(df.visitante)) != 20 or df.duplicated(['local','visitante']).any():
        raise ValueError('El calendario abierto no tiene la estructura esperada.')
    return df.sort_values('fecha').reset_index(drop=True)


def standings(df):
    teams = sorted(set(df.local) | set(df.visitante))
    rows = {t: dict(Equipo=t, PJ=0, PG=0, PE=0, PP=0, GF=0, GC=0, Pts=0) for t in teams}
    for m in df[df.disputado].itertuples(index=False):
        for team, gf, gc in [(m.local, int(m.goles_local), int(m.goles_visitante)), (m.visitante, int(m.goles_visitante), int(m.goles_local))]:
            x = rows[team]
            x['PJ'] += 1; x['GF'] += gf; x['GC'] += gc
            x['PG'] += int(gf > gc); x['PE'] += int(gf == gc); x['PP'] += int(gf < gc)
            x['Pts'] += 3 if gf > gc else 1 if gf == gc else 0
    out = pd.DataFrame(rows.values())
    out['DG'] = out.GF - out.GC
    out = out.sort_values(['Pts','DG','GF','Equipo'], ascending=[False,False,False,True]).reset_index(drop=True)
    out.insert(0,'Pos.',out.index+1)
    return out


def render():
    st.sidebar.caption('FOOTBALL INTELLIGENCE · VERSIÓN PÚBLICA')
    st.sidebar.markdown('**Temporada 2026/27**')
    st.sidebar.markdown(f'[Fuente: OpenFootball]({REPO})')
    st.title('LaLiga Analytics & Predictions')
    st.caption('Proyecto independiente · No afiliado a LaLiga')
    st.info('Vista pública provisional con calendario y resultados abiertos. La versión V9 completa se conserva localmente; no se incluyen estadísticas de jugadores, imágenes oficiales ni predicciones originales sin datos autorizados.')
    try:
        df = load_open_matches()
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        st.error(f'No se ha podido cargar el calendario de OpenFootball ({type(exc).__name__}). Inténtalo más tarde.')
        return
    played = df[df.disputado]
    table = standings(df)
    cutoff = played.fecha.max().strftime('%d/%m/%Y') if not played.empty else 'Sin resultados'
    st.warning(f'Último resultado disponible en la fuente: {cutoff}. Los partidos sin marcador no se consideran disputados; la fuente puede estar incompleta o desactualizada.')
    a,b,c = st.columns(3)
    a.metric('Equipos', len(table)); b.metric('Partidos con resultado', len(played)); c.metric('Calendario', len(df))
    overview, ranking, clubs, fixtures = st.tabs(['Vista general','Clasificación','Equipos','Calendario'])
    with overview:
        st.subheader('Puntos por equipo')
        fig = px.bar(table.sort_values('Pts'), x='Pts', y='Equipo', orientation='h', color_discrete_sequence=['#FF4B44'])
        fig.update_layout(height=600, yaxis_title=None, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig, width='stretch')
    with ranking:
        st.subheader('Clasificación calculada')
        st.caption('Orden provisional: puntos, diferencia de goles, goles a favor y nombre; no aplica el desempate oficial completo.')
        st.dataframe(table[['Pos.','Equipo','PJ','PG','PE','PP','GF','GC','DG','Pts']], hide_index=True, width='stretch')
    with clubs:
        team = st.selectbox('Selecciona un equipo', table.Equipo.sort_values().tolist())
        stats = table.loc[table.Equipo.eq(team)].iloc[0]
        st.subheader(team)
        a,b,c,d = st.columns(4)
        a.metric('Partidos', int(stats.PJ)); b.metric('Puntos', int(stats.Pts)); c.metric('Goles a favor', int(stats.GF)); d.metric('Goles en contra', int(stats.GC))
        team_games = df[df.local.eq(team) | df.visitante.eq(team)].copy()
        show_matches(team_games)
    with fixtures:
        option = st.radio('Mostrar', ['Todos','Con resultado','Sin resultado'], horizontal=True)
        view = df if option == 'Todos' else df[df.disputado.eq(option == 'Con resultado')]
        show_matches(view)
    st.markdown(f'[Código y metodología del proyecto original](https://github.com/pedroplatero/laliga-analytics-predictions) · [Datos de calendario y resultados: OpenFootball, dominio público declarado]({REPO})')


def show_matches(df):
    view = df.copy()
    view['Fecha'] = view.fecha.dt.strftime('%d/%m/%Y')
    view['Resultado'] = [f'{int(a)} – {int(b)}' if p else 'Sin resultado' for a,b,p in zip(view.goles_local,view.goles_visitante,view.disputado)]
    view = view.rename(columns={'jornada':'Jornada','local':'Local','visitante':'Visitante'})
    st.dataframe(view[['Fecha','Jornada','Local','Resultado','Visitante']], hide_index=True, width='stretch')
