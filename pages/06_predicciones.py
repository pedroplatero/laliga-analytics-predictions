from html import escape
import pandas as pd
import plotly.express as px
import streamlit as st
from src.dashboard_ui import hero, chart, DATA, RED, image_markup, players, club_color, player_card, number
from src.dashboard_predictive import current_predictions, read, club_picker, team_name, color, club_info, future_shap, RESULTS

hero('MATCH INTELLIGENCE / 2026–27','PREDICCIONES','Probabilidades 1X2, marcadores y factores que explican cada encuentro.')
p,cutoff=current_predictions()
st.caption(f'Estado congelado a {cutoff:%d/%m/%Y}. Los encuentros posteriores al corte no son necesariamente futuros respecto a hoy.')
team=club_picker('forecast',allow_all=True,expanded=False)
if team!='all': p=p[(p.home_team_id==team)|(p.away_team_id==team)]
if p.empty: st.info('No hay encuentros pendientes para este equipo.'); st.stop()
labels={r.fixture_id:f'{r.date:%d/%m/%Y} · {team_name(r.home_team_id)} – {team_name(r.away_team_id)}' for r in p.itertuples()}
fid=st.selectbox('Encuentro',list(labels),format_func=labels.get)
r=p.loc[p.fixture_id==fid].iloc[0]
info=club_info()
home,away=r.home_team_id,r.away_team_id
hc,ac=color(home),color(away)
if hc==ac: ac='#7364A7' if hc!='#7364A7' else RED

def club_html(t):
    name=team_name(t)
    return f'<div class="la-match-team">{image_markup("clubs",info.loc[t,"club_id"],name,82)}<span>{escape(name)}</span></div>'

with st.container(key='panel_match_preview'):
    left,right=st.columns([1,1.15],gap='medium')
    with left:
        st.html(f'<div class="la-match-date">PREDICCIÓN DEL ENCUENTRO · {r.date:%d/%m/%Y}</div><div class="la-match">{club_html(home)}<div class="la-match-score"><small>MARCADOR MODAL</small><strong>{int(r.modal_home_goals)} – {int(r.modal_away_goals)}</strong><small>Probabilidad {r.modal_score_probability:.1%}</small></div>{club_html(away)}</div>')
    with right:
        specs=[('Victoria local',r.prob_home,hc),('Empate',r.prob_draw,'#A7AFBA'),('Victoria visitante',r.prob_away,ac)]
        tiles=''.join(f'<div class="la-prob" style="--accent:{c}"><small>{label}</small><strong>{v:.1%}</strong></div>' for label,v,c in specs)
        bars=''.join(f'<span style="width:{v*100:.8f}%;background:{c};color:{"#111225" if i==1 else "white"}">{f"{v:.1%}" if v>=.08 else ""}</span>' for i,(_,v,c) in enumerate(specs))
        st.html(f'<div class="la-prob-grid">{tiles}</div><div class="la-prob-bar">{bars}</div><div class="la-prob-foot"><span>Local</span><span>Empate</span><span>Visitante</span></div>')
        st.caption(f'Goles medios ajustados: {r.expected_goals_home:.2f} – {r.expected_goals_away:.2f} · Puntos esperados: {r.expected_points_home:.2f} – {r.expected_points_away:.2f}')
s=read('future_score_probabilities.csv','python -m src.forecast')
s=s[s.fixture_id==fid].copy()
if s.empty or abs(s.probability.sum()-1)>1e-6: st.error('Distribución de marcadores incoherente. Regenera forecast.'); st.stop()
left,mid,context=st.columns([1,1,1.1],gap='small')
with left:
    with st.container(key='panel_score_matrix'):
        st.subheader('Matriz de marcadores')
        q=s.pivot(index='home_goals',columns='away_goals',values='probability').reindex(index=range(7),columns=range(7)).fillna(0)*100
        fig=px.imshow(q,text_auto='.1f',aspect='auto',color_continuous_scale=['#FFFFFF',RED,'#9B2020'],labels={'x':'Goles visitante','y':'Goles local','color':'%'})
        fig.update_xaxes(dtick=1); fig.update_yaxes(dtick=1)
        chart(fig,300,key='score_heatmap')
        st.caption(f'Masa visible (0–6): {q.to_numpy().sum():.2f}%')
with mid:
    with st.container(key='panel_score_top'):
        st.subheader('Marcadores más probables')
        top=s.nlargest(8,'probability').assign(Marcador=lambda d:d.home_goals.astype(str)+' – '+d.away_goals.astype(str),Probabilidad=lambda d:d.probability*100).sort_values('Probabilidad')
        fig=px.bar(top,x='Probabilidad',y='Marcador',orientation='h',text_auto='.1f',color_discrete_sequence=[RED],labels={'Probabilidad':'Probabilidad (%)','Marcador':''})
        chart(fig,300,key='scores_top')
with context:
    with st.container(key='panel_match_context'):
        st.subheader('Contexto deportivo del encuentro')
        features=read('features_current_future.csv','python -m src.forecast')
        ff=features[features.fixture_id.astype(str)==str(fid)]
        if len(ff)==1:
            x=ff.iloc[0]
            st.html(f'<div class="la-context-elo"><small>ELO AJUSTADO · LOCAL − VISITANTE</small><strong>{number(x.elo_diff_adjusted,1)}</strong></div>')
            comparisons=[('Goles / partido · últimos 5','goals_last5'),('Puntos / partido · últimos 5','points_last5'),('Tiros / partido · últimos 10','shots_last10'),('Puntos / partido · casa / fuera','points_venue')]
            rows=[]
            for label,key in comparisons:
                h,a=x['home_'+key],x['away_'+key]
                total=h+a if pd.notna(h) and pd.notna(a) else 0
                share=h/total*100 if total>0 and h>=0 and a>=0 else 50
                rows.append(f'<div class="la-compare-row"><small>{escape(label)}</small><div class="la-compare-values"><b>{number(h,2)}</b><b>{number(a,2)}</b></div><div class="la-compare-track"><span style="width:{share:.2f}%;background:{hc}"></span><span style="width:{100-share:.2f}%;background:{ac}"></span></div></div>')
            st.html(f'<div class="la-compare-legend"><span style="color:{hc}">{escape(team_name(home))}</span><span style="color:{ac}">{escape(team_name(away))}</span></div>'+''.join(rows))
            st.caption('Variables de entrada, no contribuciones SHAP.')
        else: st.info('No se encuentra una fila única para el encuentro.')
with st.container(key='panel_match_players'):
    st.subheader('Protagonistas de cada club')
    pl=players()
    for col,t in zip(st.columns(2), (home,away)):
        with col:
            d=pl[pl.team_id==t].sort_values(['goals','minutes'],ascending=False)
            if d.empty: st.caption('Sin jugadores: '+team_name(t)); continue
            player_card(d.iloc[0])
    st.caption('Máximos goleadores acumulados. No son alineaciones previstas.')
with st.container(key='panel_forecast_shap'):
    st.subheader('¿Por qué esta predicción?')
    st.caption('Shapley por grupos sobre el modelo de producción. Cálculo bajo demanda; no representa causalidad.')
    if st.button('Calcular explicación del encuentro',key='explain_future'):
        st.session_state['explain_fixture']=str(fid)
    if st.session_state.get('explain_fixture')==str(fid):
        try:
            files=['features_matches.csv','best_hyperparameters.csv','ensemble_selected_weights.csv','calibration_selected.csv','features_current_future.csv']
            signature=tuple((name,(DATA/name).stat().st_mtime_ns) for name in files)
            with st.spinner('Calculando contribuciones de Shapley…'):
                base,final,phi=future_shap(str(fid),signature,(float(r.prob_away),float(r.prob_draw),float(r.prob_home)))
            cls=st.radio('Resultado a explicar',['H','D','A'],format_func=RESULTS.get,horizontal=True,key='future_shap_class')
            j=['A','D','H'].index(cls)
            st.caption(f'Referencia: {base[j]:.2%} → Predicción: {final[j]:.2%}')
            d=phi[cls].sort_values().rename_axis('Grupo').reset_index(name='Contribución (pp)')
            fig=px.bar(d,x='Contribución (pp)',y='Grupo',orientation='h',text_auto='.2f'); fig.update_traces(marker_color=['#008E53' if v>=0 else RED for v in d['Contribución (pp)']]); chart(fig,400,key='future_shap_chart')
        except Exception as exc: st.error(f'No se pudo mostrar la explicación: {exc}')
