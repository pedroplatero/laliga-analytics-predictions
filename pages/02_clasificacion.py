import plotly.express as px
import streamlit as st
from src.dashboard_ui import hero, standings, classification, chart, club_color, matches, image_markup, number
from src.dashboard_editorial import evolution, animation_figure, crest_scatter
from html import escape

clubs=standings()
hero("LaLiga / 2026–27","CLASIFICACIÓN","Puntos reales, rendimiento esperado y perfil de competición.")
with st.container(key="panel_standings"):
    classification(clubs,"full_standings")
clubs["Diferencia"] = clubs.points-clubs.xpts
clubs["xG/PJ"] = clubs.xg.div(clubs.played.where(clubs.played>0))
clubs["xGA/PJ"] = clubs.xga.div(clubs.played.where(clubs.played>0))
left,right=st.columns(2)
with left:
    with st.container(key="panel_xpts"):
        st.subheader("Puntos reales − esperados")
        df=clubs.sort_values("Diferencia")
        fig=px.bar(df,x="Diferencia",y="club",orientation="h",text_auto=".1f",labels={"club":""})
        fig.update_traces(marker_color=["#16875D" if v>=0 else "#D63A36" for v in df.Diferencia])
        fig.add_vline(x=0,line_color="#667085")
        chart(fig,height=590,key="standings_xpts")
with right:
    with st.container(key="panel_profile"):
        st.subheader("Perfil ofensivo y defensivo")
        df=clubs.dropna(subset=["xG/PJ","xGA/PJ"])
        if st.checkbox('Mostrar escudos en el gráfico',value=True,key='standings_crests'):
            fig=crest_scatter(df)
        else:
            fig=px.scatter(df,x='xG/PJ',y='xGA/PJ',size='points',hover_name='club',size_max=30)
            fig.update_traces(marker_color=[club_color(v) for v in df.club_id])
            fig.update_yaxes(autorange='reversed')
        chart(fig,height=510,key='standings_profile')
        st.caption('Los escudos pueden solaparse en equipos de rendimiento parecido. Puedes ocultarlos para explorar los puntos.')

with st.container(key='panel_standings_evolution'):
    st.subheader('LaLiga en movimiento · Evolución de la clasificación')
    h=evolution(matches(),clubs)
    if h.empty:
        st.info('No hay resultados disputados para reconstruir la evolución.')
    else:
        names=clubs.set_index('club_id').club.to_dict()
        selected=st.multiselect('Equipos a seguir',list(names),default=list(names)[:6],format_func=lambda i:names[i],key='rank_evolution_teams')
        mode=st.radio('Resolución temporal',['Semanal','Cada fecha con partidos'],horizontal=True,key='rank_evolution_mode')
        if selected:
            chart(animation_figure(h,selected,weekly=mode=='Semanal'),height=590,key='standings_animation',margin=dict(l=35,r=25,t=80,b=115))
            latest=h[h.date==h.date.max()].set_index('club_id')
            st.html('<div class="la-rank-strip">'+''.join(f'<div style="--accent:{club_color(i)}">{image_markup("clubs",i,names[i],31)}<strong>{escape(str(names[i]))}</strong><b>{int(latest.loc[i,"rank"])}.º</b><small>{int(latest.loc[i,"points"])} pts</small></div>' for i in selected)+'</div>')
        else: st.info('Selecciona al menos un equipo.')
        st.caption('Clasificación reconstruida por fecha real de los partidos. Los CSV no contienen la jornada oficial; se puede ver por semanas o fechas disputadas. Desempate provisional por diferencia de goles, goles a favor e identificador; no reproduce todos los criterios oficiales. Se incluyen partidos aplazados en su fecha real.')
