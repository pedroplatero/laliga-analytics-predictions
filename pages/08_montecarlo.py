import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.dashboard_ui import hero,metric,chart,RED
from src.dashboard_predictive import simulation_data,read,club_picker,color,crest,team_name,PROBS
hero('SIMULATION LAB / 2026–27','MONTE CARLO','Distribuciones, incertidumbre y convergencia del pronóstico estático.')
s,pos,hist,m=simulation_data()
n=int(m.simulations)
cols=st.columns(3)
metric(cols[0],'mc_n','Simulaciones',f'{n:,}'.replace(',','.')); metric(cols[1],'mc_se','Error estándar máximo',f'{50/np.sqrt(n):.3f} pp'); metric(cols[2],'mc_ci','Margen Monte Carlo 95%',f'±{98/np.sqrt(n):.3f} pp')
with st.container(key='panel_mc_heatmap'):
    st.subheader('Probabilidad de cada posición final')
    z=pos.set_index('team_id').loc[s.team_id,[f'position_{i}' for i in range(1,21)]]*100
    z.index=s.team_name.to_list(); z.columns=list(range(1,21))
    # Escala visual no lineal: no transforma los valores mostrados.
    scale=[[0,'#FFFFFF'],[.01,'#FFF0EF'],[.05,'#FFB9B7'],[.15,'#FF7770'],[.35,RED],[.65,'#D52F32'],[1,'#861E26']]
    fig=px.imshow(z,aspect='auto',color_continuous_scale=scale,labels={'x':'Posición final','y':'Equipo','color':'%'},zmin=0,zmax=100)
    fig.update_xaxes(dtick=1,side='top'); fig.update_yaxes(automargin=True)
    text=np.where(z.to_numpy()>=5,np.vectorize(lambda v:f'{v:.0f}')(z.to_numpy()),'')
    fig.update_traces(xgap=2,ygap=2,text=text,texttemplate='%{text}',textfont_size=10,hovertemplate='%{y}<br>Posición %{x}<br>%{z:.2f}%<extra></extra>')
    fig.update_layout(coloraxis_colorbar=dict(title='%',tickvals=[0,5,15,35,65,100]))
    chart(fig,570,key='mc_positions')
    st.caption('Escala de color no lineal para distinguir probabilidades bajas. Las celdas muestran porcentajes desde el 5%; al pasar el cursor se ve el valor exacto.')
t=club_picker('mc',default=s.iloc[0].team_id)
r=s.loc[s.team_id==t].iloc[0]
with st.container(key='panel_mc_points'):
    a,b=st.columns([1,7]);
    with a: crest(t,80)
    with b: st.subheader(f'Distribución de puntos · {r.team_name}')
    d=hist[hist.team_id==t].sort_values('points')
    fig=go.Figure(go.Bar(x=d.points,y=d.probability*100,marker_color=color(t)))
    fig.add_vrect(x0=r.points_p05,x1=r.points_p95,fillcolor=color(t),opacity=.10,line_width=0); fig.add_vline(x=r.points_p50,line_dash='dash',annotation_text='Mediana')
    fig.update_layout(xaxis_title='Puntos finales',yaxis_title='Probabilidad (%)'); chart(fig,350,key='mc_points')
    cs=st.columns(3)
    for c,k,label,v in zip(cs,['lo','mid','hi'],['Percentil 5','Mediana','Percentil 95'],[r.points_p05,r.points_p50,r.points_p95]): metric(c,'mc_'+k,label,f'{v:.1f}')
with st.container(key='panel_mc_convergence'):
    st.subheader('Estabilidad entre lotes')
    d=read('simulation_stability_runs.csv','python -m src.simulation_stability')
    which=st.selectbox('Probabilidad',list(PROBS),format_func=PROBS.get,key='mc_prob')
    d=d[d.team_id==t].sort_values('batch').assign(Probabilidad=lambda x:x[which]*100)
    fig=px.line(d,x='batch',y='Probabilidad',markers=True,labels={'batch':'Lote','Probabilidad':'Probabilidad (%)'},color_discrete_sequence=[color(t)]); fig.add_hline(y=r[which]*100,line_dash='dash',annotation_text='Total agrupado'); chart(fig,300,key='mc_lotes')
st.caption('Los intervalos y márgenes son condicionales al modelo estático. No incluyen cambios de forma, lesiones ni incertidumbre de los parámetros.')
