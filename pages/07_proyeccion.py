import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from html import escape
from src.dashboard_ui import hero,metric,chart,image_markup,number
from src.dashboard_editorial import crest_probability_chart
from src.dashboard_predictive import simulation_data,team_table,club_picker,crest,color,PROBS,club_info
hero('LEAGUE FORECAST / 2026–27','CLASIFICACIÓN PROYECTADA','La tabla final y los escenarios probabilísticos de toda la competición.')
s,pos,hist,m=simulation_data()
fav=s.loc[s.prob_champion.idxmax()]; risk=s.loc[s.prob_relegation.idxmax()]
info=club_info()
for col,row,label,field in zip(st.columns(3),[fav,s.sort_values('prob_top4',ascending=False).iloc[3],risk],['Favorito al título','Cuarto por probabilidad Top 4','Mayor riesgo de descenso'],['prob_champion','prob_top4','prob_relegation']):
    with col:
        img=image_markup('clubs',info.loc[row.team_id,'club_id'],row.team_name,62)
        st.html(f'<div class="la-projection-hero" style="--accent:{color(row.team_id)}">{img}<div><small>{label}</small><strong>{escape(str(row.team_name))}</strong><b>{row[field]:.2%}</b></div></div>')
def probability_chart(field, key, limit=8):
    d=s.nlargest(limit,field)
    fig=crest_probability_chart(d,field,info.club_id.to_dict())
    chart(fig,350 if limit<=8 else 680,key=key,margin=dict(l=15,r=46,t=12,b=38))

l,r=st.columns(2)
with l:
    with st.container(key='panel_projection_title_race'):
        st.subheader('La lucha por el título')
        probability_chart('prob_champion','projection_title',4)
with r:
    with st.container(key='panel_projection_survival'):
        st.subheader('La lucha por la permanencia')
        probability_chart('prob_relegation','projection_survival',8)
with st.container(key='panel_projection_table'):
    st.subheader('Clasificación por posición media'); team_table(s)
with st.container(key='panel_projection_probability'):
    st.subheader('Comparación de probabilidades')
    col=st.selectbox('Indicador',list(PROBS),format_func=PROBS.get)
    probability_chart(col,'projection_probs_'+col,20)
t=club_picker('project',default=fav.team_id)
r=s.loc[s.team_id==t].iloc[0]
with st.container(key='panel_projection_detail'):
    a,b=st.columns([1,7]);
    with a: crest(t,90)
    with b: st.subheader(r.team_name); st.caption(f'Posición proyectada: {int(r.projected_rank)} · Posición modal: {int(r.modal_position)}')
    cs=st.columns(4)
    for c,k,label,v in zip(cs,['p','c','t','d'],['Puntos medios','Campeón','Top 4','Descenso'],[f'{r.mean_points:.2f}',f'{r.prob_champion:.2%}',f'{r.prob_top4:.2%}',f'{r.prob_relegation:.2%}']): metric(c,'projection_'+k,label,v)
st.caption('Top 4/6/7 no garantiza clasificación UEFA. 0% y 100% son frecuencias de simulación, no certezas. Desempate aproximado.')
