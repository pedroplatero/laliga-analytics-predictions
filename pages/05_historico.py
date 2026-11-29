from html import escape
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard_ui import hero, load, chart, metric, club_color, show_image, image_markup, number, RED, INK
from src.historical_metrics import resumen_temporadas, rendimiento_temporadas, calcular_ascensos

primera = load('historical_primera.csv')
segunda = load('historical_segunda.csv')
teams = load('teams.csv')
names = teams.set_index('team_id')['team_name'].to_dict()
ids = teams.set_index('team_id')['sportmonks_id'].to_dict()

hero('Football intelligence / Histórico', 'ANÁLISIS HISTÓRICO',
     'Explora la evolución de la competición, los clubes y el impacto del ascenso.')

league, clubs, promotion = st.tabs(['Competición', 'Comparador de equipos', 'Equipos ascendidos'])

with league:
    left, right = st.columns([1, 2])
    with left:
        division = st.radio('División', ['Primera', 'Segunda'], horizontal=True)
    source = primera if division == 'Primera' else segunda
    seasons = sorted(source.season.unique())
    with right:
        chosen = st.multiselect('Temporadas', seasons, default=seasons, key=f'hist_seasons_{division}')
    df = source[source.season.isin(chosen)]
    if df.empty:
        st.info('Selecciona al menos una temporada.')
    else:
        cols = st.columns(4)
        metric(cols[0], 'hist_matches', 'Partidos', len(df))
        metric(cols[1], 'hist_goals', 'Goles / partido', f'{(df.home_goals+df.away_goals).mean():.2f}')
        metric(cols[2], 'hist_home', 'Victorias locales', f'{df.result.eq("H").mean():.1%}')
        metric(cols[3], 'hist_advantage', 'Ventaja local', f'{(df.result.eq("H").mean()-df.result.eq("A").mean())*100:+.1f} pp')
        summary = resumen_temporadas(df)
        a, b = st.columns(2)
        with a:
            with st.container(key='panel_hist_results'):
                st.subheader('Evolución de resultados')
                fig = px.line(summary.rename(columns={'local':'Local','empate':'Empate','visitante':'Visitante'}),
                              x='season', y=['Local','Empate','Visitante'], markers=True,
                              color_discrete_sequence=[RED,'#98A2B3',INK],
                              labels={'season':'Temporada','value':'Partidos (%)','variable':'Resultado'})
                fig.update_yaxes(range=[0,100], ticksuffix='%')
                chart(fig, key='hist_results')
        with b:
            with st.container(key='panel_hist_goals'):
                st.subheader('Evolución goleadora')
                fig = px.line(summary.rename(columns={'goles_pp':'Total','goles_local':'Local','goles_visitante':'Visitante'}),
                              x='season', y=['Total','Local','Visitante'], markers=True,
                              color_discrete_sequence=[INK,RED,'#98A2B3'],
                              labels={'season':'Temporada','value':'Goles / partido','variable':'Métrica'})
                fig.update_yaxes(rangemode='tozero')
                chart(fig, key='hist_goals')
        with st.container(key='panel_hist_advantage'):
            st.subheader('Ventaja local por temporada')
            fig = px.bar(summary,x='season',y='ventaja_local',text_auto='.1f',
                         labels={'season':'Temporada','ventaja_local':'Diferencia (pp)'})
            fig.update_traces(marker_color=[RED if x>=0 else INK for x in summary.ventaja_local])
            fig.add_hline(y=0,line_color='#667085')
            chart(fig, key='hist_advantage')
        with st.expander('Ver tabla estadística'):
            st.dataframe(summary.round(2), hide_index=True, width='stretch')

with clubs:
    st.caption('Comparación por temporada completa. Selecciona hasta seis equipos.')
    comp = st.radio('Competición del comparador',['Primera','Segunda'],horizontal=True,key='hist_club_div')
    perf = rendimiento_temporadas(primera if comp=='Primera' else segunda)
    available = sorted(perf.team_id.unique(),key=lambda x:names.get(x,x))
    defaults = [t for t in ['fc_barcelona','real_madrid','atletico_de_madrid'] if t in available] or available[:3]
    selected = st.multiselect('Equipos',available,default=defaults,max_selections=6,
                              format_func=lambda t:names.get(t,t),key=f'hist_clubs_{comp}')
    if not selected:
        st.info('Selecciona uno o varios clubes.')
    else:
        colors = {}
        fallback = ['#566C94','#A66E32','#00897B','#77529E','#446A46','#B44C70']
        for i,t in enumerate(selected):
            ident = ids.get(t)
            colors[names.get(t,t)] = club_color(ident) if pd.notna(ident) else fallback[i]
        for col,t in zip(st.columns(len(selected)),selected):
            with col:
                show_image('clubs',ids.get(t),names.get(t,t),width=56)
                st.caption(names.get(t,t))
        chosen_metric = st.selectbox('Métrica',['Puntos / partido','Goles a favor / partido','Goles en contra / partido'])
        field = {'Puntos / partido':'puntos_pp','Goles a favor / partido':'goles_pp','Goles en contra / partido':'goles_contra_pp'}[chosen_metric]
        data = perf[perf.team_id.isin(selected)].copy()
        data['Equipo'] = data.team_id.map(names).fillna(data.team_id)
        all_seasons = sorted(perf.season.unique())
        fig = go.Figure()
        for t in selected:
            name = names.get(t,t)
            # Reindexar deja huecos en temporadas ausentes, sin inventar ceros.
            values = data[data.team_id==t].set_index('season')[field].reindex(all_seasons)
            fig.add_scatter(x=all_seasons,y=values,mode='lines+markers',name=name,
                            line=dict(color=colors[name],width=3),connectgaps=False,
                            hovertemplate='%{x}: %{y:.2f}<extra>%{fullData.name}</extra>')
        fig.update_layout(xaxis_title='Temporada',yaxis_title=chosen_metric)
        fig.update_yaxes(rangemode='tozero')
        if field=='puntos_pp': fig.update_yaxes(range=[0,3])
        with st.container(key='panel_hist_clubs'):
            chart(fig,height=450,key='hist_club_line')
        st.dataframe(data[['season','Equipo','partidos','puntos','puntos_pp','goles_pp','goles_contra_pp']].sort_values(['season','Equipo']).round(2),hide_index=True,width='stretch')

with promotion:
    asc, factors = calcular_ascensos(primera,segunda)
    asc['Equipo'] = asc.team_id.map(names).fillna(asc.team_id)
    asc['Caso'] = asc.Equipo+' · '+asc.season
    if asc.empty:
        st.info('No hay transiciones completas entre divisiones.')
    else:
        cols = st.columns(3)
        metric(cols[0],'hist_prom_count','Ascensos analizados',len(asc))
        metric(cols[1],'hist_prom_pp','Puntos / partido · Segunda',f'{asc.puntos_pp_segunda.mean():.2f}')
        metric(cols[2],'hist_prom_pp1','Puntos / partido · Primera',f'{asc.puntos_pp_primera.mean():.2f}')
        with st.container(key='panel_hist_promotion'):
            st.subheader('Impacto del cambio de categoría')
            fig=go.Figure()
            for _,r in asc.iterrows():
                fig.add_scatter(x=['Segunda','Primera'],y=[r.puntos_pp_segunda,r.puntos_pp_primera],
                                mode='lines+markers',name=r.Caso,
                                line=dict(color=club_color(ids.get(r.team_id)),width=2),
                                hovertemplate='%{x}: %{y:.2f} puntos/PJ<extra>%{fullData.name}</extra>')
            fig.update_yaxes(range=[0,3],title='Puntos / partido')
            chart(fig,height=440,key='hist_prom_slopes')
        with st.container(key='panel_hist_prom_delta'):
            st.subheader('Impacto por club · Puntos por partido')
            st.caption('Diferencia entre la última temporada en Segunda y la primera en Primera.')
            for _,r in asc.sort_values('variacion_puntos').iterrows():
                c=club_color(ids.get(r.team_id))
                crest=image_markup('clubs',ids.get(r.team_id),r.Equipo,36)
                base=number(r.puntos_pp_segunda,2); dest=number(r.puntos_pp_primera,2)
                delta=f'{r.variacion_puntos:+.2f}'.replace('.',',')
                st.html(f'<div class="la-promotion-row" style="--accent:{c}">{crest}<div><strong>{escape(r.Equipo)}</strong><small>{escape(str(r.temporada_segunda))} → {escape(str(r.season))}</small></div><span>{base} → {dest}</span><b>{delta}</b></div>')
        st.subheader('Factores de ajuste históricos')
        st.dataframe(factors.round(2),hide_index=True,width='stretch')
        st.caption('Muestra reducida; factores descriptivos, pendientes de validación temporal. Solo transiciones con temporadas completas.')
        with st.expander('Ver los ascensos individuales'):
            st.dataframe(asc[['Equipo','temporada_segunda','season','puntos_pp_segunda','puntos_pp_primera','variacion_puntos']].round(2),hide_index=True,width='stretch')
