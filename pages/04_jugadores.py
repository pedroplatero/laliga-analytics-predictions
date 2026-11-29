import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.dashboard_ui import hero,players,metric,chart,club_color,image_uri,profile_banner,player_card,number
from src.dashboard_predictive import club_picker
p=players(); hero('PLAYER INTELLIGENCE / 2026–27','JUGADORES','Rendimiento individual, contribuciones ofensivas y comparación de métricas.')
club=club_picker('players_filter',allow_all=True)
a,b=st.columns([1,1.3]);
with a: minutes=st.slider('Minutos mínimos',0,int(p.minutes.max()),450 if p.minutes.max()>=450 else 0,step=30)
with b: option=st.radio('Ordenar por',['Goles','Goles + asistencias / 90','Goles - xG'],horizontal=True)
f=p.loc[p.minutes>=minutes].copy()
if club!='all': f=f[f.team_id==club]
if f.empty: st.info('No hay jugadores para estos filtros.'); st.stop()
col={'Goles':'goals','Goles + asistencias / 90':'contributions_per_90','Goles - xG':'goals_minus_xg'}[option]
rank=f.dropna(subset=[col]).nlargest(15,col).sort_values(col)
ranktab,detail,compare=st.tabs(['Ranking y protagonistas','Ficha individual','Comparador de jugadores'])
with ranktab:
    if not rank.empty:
        for c,(_,r) in zip(st.columns(3),rank.sort_values(col,ascending=False).head(3).iterrows()):
            with c: player_card(r,option,number(r[col],0 if col=='goals' else 2))
        l,r=st.columns([1,1.25])
        with l:
            with st.container(key='panel_player_rank'):
                st.subheader('Ranking · Top 15'); fig=px.bar(rank,x=col,y='label',orientation='h',text_auto='.2f',hover_data=['minutes','goals','assists','xg'],labels={col:option,'label':''}); fig.update_traces(marker_color=[club_color(v) for v in rank.club_id]); chart(fig,470,key='player_ranking')
        with r:
            with st.container(key='panel_player_table'):
                st.subheader('Datos individuales'); table=rank.sort_values(col,ascending=False).copy(); table['Foto']=table.player_id.map(lambda v:image_uri('players',v)); table=table[['Foto','player','club','minutes','goals','assists','xg','contributions_per_90']].rename(columns={'player':'Jugador','club':'Equipo','minutes':'Min','goals':'G','assists':'A','xg':'xG','contributions_per_90':'G+A/90'}); st.dataframe(table,hide_index=True,width='stretch',height=470,column_config={'Foto':st.column_config.ImageColumn('',width='small'),'G+A/90':st.column_config.NumberColumn(format='%.2f'),'xG':st.column_config.NumberColumn(format='%.2f')})
    else: st.info('Sin valores para esta métrica.')
with detail:
    f=f.sort_values(['player','club']).reset_index(drop=True); chosen=st.selectbox('Selecciona un jugador',list(f.index),format_func=lambda i:f.loc[i,'label']); row=f.loc[chosen]; profile_banner(row,player=True)
    cols=st.columns(4)
    for c,k,l,v in zip(cols,['goals','assists','minutes','xg'],['Goles','Asistencias','Minutos','xG'],[number(row.goals),number(row.assists),number(row.minutes),number(row.xg,2)]): metric(c,'p_'+k,l,v)
    l,r=st.columns(2)
    with l:
        with st.container(key='panel_player_rate'):
            st.subheader('Producción por 90 minutos'); rates=pd.DataFrame({'Métrica':['Goles','Asistencias','Tiros','xG'],'Valor':[90*row.goals/row.minutes if row.minutes>0 else None,90*row.assists/row.minutes if row.minutes>0 else None,90*row.shots/row.minutes if row.minutes>0 else None,row.xg_per_90]}); fig=px.bar(rates,x='Valor',y='Métrica',orientation='h',text_auto='.2f',color_discrete_sequence=[club_color(row.club_id)]); fig.update_yaxes(autorange='reversed'); chart(fig,275,key='player_rate'); st.caption('Métricas por 90 minutos, no probabilidades.')
    with r:
        with st.container(key='panel_player_detail'):
            st.subheader('Goles frente a xG'); comp=pd.DataFrame({'Métrica':['Goles','xG'],'Valor':[row.goals,row.xg]}); fig=px.bar(comp,x='Métrica',y='Valor',text_auto='.2f',color='Métrica',color_discrete_map={'Goles':club_color(row.club_id),'xG':'#A7AFBA'}); fig.update_layout(showlegend=False); chart(fig,275,key='player_detail'); st.caption('El xG es descriptivo y no forma parte del Ensemble.')

with compare:
    st.caption('Comparación ofensiva por 90 minutos. Selecciona jugadores con el mínimo de minutos indicado arriba; los percentiles se calculan sobre toda la liga con ese mismo filtro.')
    pool=p.loc[(p.minutes>=minutes)&(p.minutes>0)].copy().reset_index(drop=True)
    axes={'Goles / 90':'goals','Asistencias / 90':'assists','Tiros / 90':'shots','xG / 90':'xg'}
    for label,field in axes.items():
        pool[label]=pd.to_numeric(pool[field],errors='coerce')*90/pool.minutes
    pool=pool.dropna(subset=list(axes)).reset_index(drop=True)
    if len(pool)<2:
        st.info('No hay suficientes jugadores con datos completos para comparar.')
    else:
        percentiles=pool[list(axes)].rank(pct=True,method='average')*100
        ids=pool.sort_values('goals',ascending=False).index.tolist()
        left,right=st.columns(2)
        with left:
            a=st.selectbox('Jugador A',ids,format_func=lambda i:pool.loc[i,'label'],key='compare_a')
            profile_banner(pool.loc[a],player=True)
        with right:
            choices=[i for i in ids if i!=a]
            b=st.selectbox('Jugador B',choices,format_func=lambda i:pool.loc[i,'label'],key='compare_b')
            profile_banner(pool.loc[b],player=True)
        ca,cb=club_color(pool.loc[a,'club_id']),club_color(pool.loc[b,'club_id'])
        if ca==cb: cb='#344054'
        l,r=st.columns([1.1,1])
        with l:
            with st.container(key='panel_compare_radar'):
                st.subheader('Perfil ofensivo · percentiles')
                fig=go.Figure()
                for i,c in [(a,ca),(b,cb)]:
                    vals=percentiles.loc[i,list(axes)].tolist()
                    fig.add_trace(go.Scatterpolar(r=vals+[vals[0]],theta=list(axes)+[list(axes)[0]],fill='toself',opacity=.67,line=dict(color=c,width=3),name=pool.loc[i,'player'],hovertemplate='%{theta}: percentil %{r:.1f}<extra>%{fullData.name}</extra>'))
                fig.update_layout(polar=dict(radialaxis=dict(range=[0,100],ticksuffix=''),bgcolor='white'),legend=dict(orientation='h',y=-.12))
                chart(fig,360,key='player_compare_radar')
        with r:
            with st.container(key='panel_compare_values'):
                st.subheader('Métricas reales por 90')
                d=pd.DataFrame({'Indicador':list(axes),'Jugador A':[pool.loc[a,k] for k in axes],'Jugador B':[pool.loc[b,k] for k in axes]})
                fig=px.bar(d,x=['Jugador A','Jugador B'],y='Indicador',orientation='h',barmode='group',text_auto='.2f',color_discrete_sequence=[ca,cb],labels={'value':'Por 90 minutos','variable':'Jugador'})
                fig.update_layout(legend=dict(orientation='h',y=-.16)); chart(fig,360,key='player_compare_values')
        st.caption(f'Referencia: {len(pool)} jugadores de toda la liga con datos completos. Percentiles relativos, no puntuaciones de calidad global; no se ajusta por posición ni rival. El filtro por club solo afecta al ranking y ficha individual, no al comparador.')
