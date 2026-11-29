import pandas as pd
import plotly.express as px
import streamlit as st
from src.dashboard_ui import hero, standings, matches, metric, chart, club_color, profile_banner, player_card, players, number
from src.dashboard_predictive import club_picker, team_name
clubs=standings(); hero('CLUB INTELLIGENCE / 2026–27','EQUIPOS','Explora las fortalezas, la trayectoria y los protagonistas de cada club.')
selected=club_picker('teams',default=clubs.iloc[0].team_id,expanded=False)
team=clubs.loc[clubs.team_id==selected].iloc[0]; ident=int(team.club_id); color=club_color(ident)
profile_banner(team)
cols=st.columns(4)
for c,k,l,v in zip(cols,['points','gf','ga','xpts'],['Puntos','Goles a favor','Goles en contra','Puntos esperados'],[int(team.points),int(team.goals_for),int(team.goals_against),number(team.xpts,2)]): metric(c,'team_'+k,l,v)
df=matches().query('played')
h=df.loc[df.home_id==ident,['date','home_goals','away_goals','away_team_id']].rename(columns={'home_goals':'GF','away_goals':'GC','away_team_id':'Rival'}).assign(Campo='Local')
a=df.loc[df.away_id==ident,['date','away_goals','home_goals','home_team_id']].rename(columns={'away_goals':'GF','home_goals':'GC','home_team_id':'Rival'}).assign(Campo='Visitante')
form=pd.concat([h,a],ignore_index=True).sort_values('date'); form['Puntos']=(form.GF>form.GC).astype(int)*3+(form.GF==form.GC).astype(int); form['Acumulados']=form.Puntos.cumsum(); form['Partido']=range(1,len(form)+1); form['Rival']=form.Rival.map(team_name)
left,right=st.columns([1.2,1],gap='medium')
with left:
    with st.container(key='panel_team_form'):
        st.subheader('Evolución de puntos'); fig=px.area(form,x='Partido',y='Acumulados',markers=True,hover_data=['date','Campo','Rival','GF','GC']); fig.update_traces(line_color=color); fig.update_traces(fill='tozeroy',fillcolor='rgba('+','.join(str(int(color[i:i+2],16)) for i in [1,3,5])+',0.12)',line_width=3); chart(fig,300,key='team_form')
with right:
    with st.container(key='panel_team_homeaway'):
        st.subheader('Rendimiento local y visitante'); split=form.groupby('Campo',as_index=False).agg(Puntos=('Puntos','mean'),GF=('GF','mean'),GC=('GC','mean')); fig=px.bar(split,x='Campo',y=['Puntos','GF','GC'],barmode='group',color_discrete_sequence=[color,club_color(ident,True),'#8C96A4'],labels={'value':'Media por partido','variable':'Métrica'}); fig.update_layout(legend=dict(orientation='h',y=-.18)); chart(fig,300,key='team_split')
left,right=st.columns([1.2,1])
with left:
    with st.container(key='panel_team_last'):
        st.subheader('Últimos cinco partidos'); recent=form.tail(5).sort_values('date',ascending=False).copy(); recent['Fecha']=recent.date.dt.strftime('%d/%m'); recent['Marcador']=recent.GF.astype(int).astype(str)+' – '+recent.GC.astype(int).astype(str); recent['Resultado']=recent.Puntos.map({3:'Victoria',1:'Empate',0:'Derrota'}); st.dataframe(recent[['Fecha','Rival','Campo','Marcador','Resultado']],hide_index=True,width='stretch')
with right:
    with st.container(key='panel_team_players'):
        st.subheader('Jugadores destacados'); p=players(); p=p[p.team_id==selected].sort_values(['goals','minutes'],ascending=False); 
        for _,r in p.head(3).iterrows(): player_card(r)

# Comparación transversal de clubes; no cambia el modelo predictivo.
from src.dashboard_comparison import club_rates
from src.dashboard_ui import image_markup
from html import escape
import plotly.graph_objects as go

with st.container(key='panel_club_comparison'):
    st.subheader('Comparador de clubes')
    st.caption('Compara el equipo seleccionado con otro club de la competición.')
    rates,percentiles=club_rates(clubs)
    others=[t for t in rates.index if t!=selected]
    if not others:
        st.info('No hay suficientes equipos para comparar.')
    else:
        rival=st.selectbox('Equipo rival',others,format_func=team_name,key='team_compare_rival')
        byid=clubs.set_index('team_id')
        ca,cb=club_color(team.club_id),club_color(byid.loc[rival,'club_id'])
        if ca==cb: cb='#344054'
        cards=[]
        for t,c in [(selected,ca),(rival,cb)]:
            v=byid.loc[t]
            cards.append(f'<div class="la-duel-club" style="--accent:{c}">{image_markup("clubs",v.club_id,v.club,68)}<div><small>POSICIÓN {int(v["rank"])}</small><strong>{escape(str(v.club))}</strong><span>{number(v.points)} puntos · {number(v.played)} PJ</span></div></div>')
        st.html('<div class="la-duel">'+cards[0]+'<div class="la-duel-vs">VS</div>'+cards[1]+'</div>')
        l,r=st.columns([1,1.15])
        with l:
            st.markdown('**Perfil relativo en la liga**')
            axes=[k for k in rates.columns if pd.notna(percentiles.loc[selected,k]) and pd.notna(percentiles.loc[rival,k])]
            if len(axes)>=3:
                fig=go.Figure()
                for t,c in [(selected,ca),(rival,cb)]:
                    vals=percentiles.loc[t,axes].tolist()
                    fig.add_trace(go.Scatterpolar(r=vals+[vals[0]],theta=axes+[axes[0]],name=team_name(t),line=dict(color=c,width=3),fill='toself',opacity=.65,hovertemplate='%{theta}: percentil %{r:.1f}<extra>%{fullData.name}</extra>'))
                fig.update_layout(polar=dict(radialaxis=dict(range=[0,100]),bgcolor='white'),legend=dict(orientation='h',y=-.12))
                chart(fig,340,key='team_compare_radar')
            else: st.info('No hay datos completos suficientes para el radar.')
        with r:
            st.markdown('**Métricas reales por partido**')
            rows=[]
            for k in rates.columns:
                h,a=rates.loc[selected,k],rates.loc[rival,k]
                share=h/(h+a)*100 if pd.notna(h) and pd.notna(a) and h+a>0 and min(h,a)>=0 else 50
                rows.append(f'<div class="la-compare-row"><small>{escape(k)}</small><div class="la-compare-values"><b>{number(h,2)}</b><b>{number(a,2)}</b></div><div class="la-compare-track"><span style="width:{share:.2f}%;background:{ca}"></span><span style="width:{100-share:.2f}%;background:{cb}"></span></div></div>')
            st.html(f'<div class="la-compare-legend"><span style="color:{ca}">{escape(team_name(selected))}</span><span style="color:{cb}">{escape(team_name(rival))}</span></div>'+''.join(rows))
        st.caption('Percentiles sobre los clubes de la liga con datos válidos. En GC/PJ y xGA/PJ, menos es mejor; el radar invierte su sentido. Las barras muestran proporciones de valores brutos, no probabilidades ni valoraciones globales. xG y xPTS son métricas descriptivas.')
