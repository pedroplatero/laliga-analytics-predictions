import pandas as pd
from html import escape
from src.dashboard_editorial import editorial_stat
from src.dashboard_ui import DATA, load, image_markup
import plotly.express as px
import streamlit as st
from src.dashboard_ui import hero, metric, matches, standings, players, chart, classification, club_color, RED, INK, player_card, number, image_uri
current=matches(); played=current[current.played]; clubs=standings(); p=players()
hero('SEASON OVERVIEW / 2026–27','EL FÚTBOL, DESDE LOS DATOS.','Análisis deportivo, rendimiento de equipos e inteligencia estadística.')
# Portada editorial: datos reales y una lectura rápida del estado de la liga.
leader=clubs.iloc[0]
attack=clubs.loc[clubs.goals_for.idxmax()]
cols=st.columns(4,gap='small')
for col,html in zip(cols,[editorial_stat('TEMPORADA',f'{len(played)}/{len(current)}','Partidos disputados'),editorial_stat('LÍDER ACTUAL',f'{int(leader.points)} pts',leader.club,leader),editorial_stat('MEJOR ATAQUE',f'{int(attack.goals_for)} GF',attack.club,attack),editorial_stat('RITMO GOLEADOR',number((played.home_goals+played.away_goals).mean(),2),'Goles por encuentro')]):
    with col: st.html(html)
st.progress(len(played)/len(current) if len(current) else 0,text=f'Temporada completada · {len(played)/max(len(current),1):.1%}')
# Los pronósticos no bloquean la portada si falta algún CSV o ha cambiado el corte.
paths=['predictions_current_future.csv','simulation_stability_summary.csv','simulation_stability_metadata.csv']
if all((DATA/f).is_file() for f in paths) and not played.empty:
    forecast=load(paths[0]); summary=load(paths[1]); metadata=load(paths[2]).iloc[0]
    cutoff=played.date.max().normalize()
    pending=current.loc[~current.played]
    def fixture_keys(df):
        return set(zip(df.fixture_id.astype(str),pd.to_datetime(df.date).dt.normalize(),df.home_team_id,df.away_team_id))
    valid=(not forecast.empty and pd.to_datetime(forecast.snapshot_date).dt.normalize().eq(cutoff).all()
        and len(forecast)==len(pending) and fixture_keys(forecast)==fixture_keys(pending)
        and pd.Timestamp(metadata.snapshot_date).normalize()==cutoff and int(metadata.pending)==len(pending)
        and int(metadata.played)==len(played) and (DATA/paths[0]).stat().st_mtime_ns<=(DATA/paths[2]).stat().st_mtime_ns)
    if valid and not summary.empty:
        info=clubs.set_index('team_id')
        fav=summary.loc[summary.prob_champion.idxmax()]; risk=summary.loc[summary.prob_relegation.idxmax()]
        l,r=st.columns([1,1],gap='medium')
        with l:
            with st.container(key='panel_overview_forecast'):
                st.subheader('El pulso de la competición')
                st.caption(f'Pronóstico a {cutoff:%d/%m/%Y} · {int(metadata.simulations):,} simulaciones'.replace(',','.'))
                for item,field,label in [(fav,'prob_champion','FAVORITO AL TÍTULO'),(risk,'prob_relegation','MAYOR RIESGO DE DESCENSO')]:
                    row=info.loc[item.team_id]
                    st.html(editorial_stat(label,f'{item[field]:.2%}',item.team_name,row))
                st.page_link('pages/07_proyeccion.py',label='Explorar clasificación proyectada',icon=':material/arrow_forward:')
        with r:
            with st.container(key='panel_overview_match'):
                st.subheader('Encuentro destacado del corte')
                match=forecast.sort_values(['date','fixture_id']).iloc[0]
                h,a=info.loc[match.home_team_id],info.loc[match.away_team_id]
                probabilities=[float(match.prob_home),float(match.prob_draw),float(match.prob_away)]
                colors=[club_color(h.club_id),'#8B95A5',club_color(a.club_id)]
                bar=''.join(f'<span style="width:{p*100:.6f}%;background:{c}"></span>' for p,c in zip(probabilities,colors))
                st.html(f'<div class="la-cover-match"><small>{pd.Timestamp(match.date):%d/%m/%Y} · MARCADOR MODAL</small><div class="la-fixture-teams"><div>{image_markup("clubs",h.club_id,h.club,64)}<b>{escape(str(h.club))}</b></div><strong>{int(match.modal_home_goals)} – {int(match.modal_away_goals)}</strong><div>{image_markup("clubs",a.club_id,a.club,64)}<b>{escape(str(a.club))}</b></div></div><div class="la-cover-track">{bar}</div><div class="la-cover-labels"><span>Local {probabilities[0]:.1%}</span><span>Empate {probabilities[1]:.1%}</span><span>Visitante {probabilities[2]:.1%}</span></div></div>')
                st.page_link('pages/06_predicciones.py',label='Explorar predicciones',icon=':material/arrow_forward:')
    else:
        st.caption('Predicciones no sincronizadas con el corte actual. Actualiza forecast y simulation_stability para recuperar el bloque predictivo de la portada.')
left,right=st.columns([1.25,1],gap='medium')
with left:
    with st.container(key='panel_table'):
        st.subheader('La clasificación · Actualidad')
        table=clubs.head(10).copy(); table['Escudo']=table.club_id.map(lambda i:image_uri('clubs',i)); table=table[['rank','Escudo','club','played','goal_difference','points']].rename(columns={'rank':'Pos.','club':'Equipo','played':'PJ','goal_difference':'DG','points':'Pts'}); st.dataframe(table,hide_index=True,width='stretch',height=493,row_height=45,column_config={'Escudo':st.column_config.ImageColumn('',width='small')}); st.page_link('pages/02_clasificacion.py',label='Ver clasificación completa',icon=':material/arrow_forward:')
with right:
    with st.container(key='panel_scorers'):
        st.subheader('Protagonistas · Máximos goleadores')
        for _,r in p.sort_values(['goals','minutes'],ascending=False).head(3).iterrows(): player_card(r)
    with st.container(key='panel_results'):
        st.subheader('Resultados de la competición')
        result=played.result.value_counts().reindex(['H','D','A'],fill_value=0)
        fig=px.pie(names=['Local','Empate','Visitante'],values=result.values,hole=.65,color_discrete_sequence=[RED,'#A7AFBA',INK]); fig.update_traces(textinfo='percent',hovertemplate='%{label}: %{value} partidos<extra></extra>'); fig.update_layout(legend=dict(orientation='h',y=-.12),annotations=[dict(text=str(len(played))+' PJ',x=.5,y=.5,showarrow=False,font=dict(size=21))]); chart(fig,245,key='overview_results')

# Calendario de la fotografía de datos, no disponibilidad en tiempo real.
with st.container(key='panel_calendar'):
    st.subheader('Calendario · Próximos encuentros del corte')
    cutoff=played.date.max() if not played.empty else None
    if cutoff is not None: st.caption(f'Último resultado registrado: {cutoff:%d/%m/%Y}. Los encuentros pendientes pueden corresponder a fechas ya pasadas.')
    pending=current.loc[~current.played].sort_values(['date','fixture_id'])
    if pending.empty: st.info('No hay encuentros pendientes.')
    else:
        lookup=clubs.set_index('club_id')['club'].to_dict()
        days=list(pending.date.dt.normalize().unique())
        date=st.selectbox('Fecha del calendario',days,format_func=lambda d:pd.Timestamp(d).strftime('%d/%m/%Y'),key='overview_fixture_date')
        rows=pending.loc[pending.date.dt.normalize()==date]
        for start in range(0,len(rows),3):
            for col,(_,m) in zip(st.columns(3),rows.iloc[start:start+3].iterrows()):
                with col:
                    hn=str(lookup.get(m.home_id,m.home_team_id)); an=str(lookup.get(m.away_id,m.away_team_id))
                    hc,ac=club_color(m.home_id),club_color(m.away_id)
                    st.html(f'<div class="la-fixture" style="--home:{hc};--away:{ac}"><small>PENDIENTE EN EL CORTE</small><div class="la-fixture-teams"><div>{image_markup("clubs",m.home_id,hn,52)}<b>{escape(hn)}</b></div><span>VS</span><div>{image_markup("clubs",m.away_id,an,52)}<b>{escape(an)}</b></div></div></div>')
        st.page_link('pages/06_predicciones.py',label='Consultar predicciones',icon=':material/arrow_forward:')
