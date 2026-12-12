"""Validación retrospectiva de proyecciones. Solo lectura; no modifica producción."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.dashboard_ui import hero, metric, chart, number, image_uri, club_color, load, RED, INK

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'backtesting'
KEY = ['season', 'cut_target']
GREY = '#98A2B3'
POSITION_COLS = [f'position_{i}' for i in range(1,21)]
EVENTS = {'champion':'Campeón', 'top4':'Top 4', 'relegation':'Descenso'}
METRICS = {'mae_points':'MAE de puntos', 'rmse_points':'RMSE de puntos', 'mae_position':'MAE de posiciones', 'spearman':'Spearman'}

@st.cache_data(show_spinner=False)
def read_result(name, mtime):
    return pd.read_csv(DATA / name)


def get_results():
    files = ['backtesting_metrics.csv','backtesting_teams.csv','backtesting_positions.csv']
    if not all((DATA/f).is_file() for f in files):
        st.warning('No se encuentran los resultados definitivos. Ejecuta el backtesting completo desde la raíz del proyecto.')
        st.code('python -m src.backtesting --seasons 2024/25 2025/26 --cuts 10 20 30 --simulations 50000',language='powershell')
        st.stop()
    m,t,p = [read_result(f,(DATA/f).stat().st_mtime_ns) for f in files]
    expected = {(s,j) for s in ['2024/25','2025/26'] for j in [10,20,30]}
    try:
        assert len(m)==6 and set(map(tuple,m[KEY].to_numpy()))==expected
        assert m.simulations.eq(50000).all() and (m.played+m.pending).eq(380).all()
        for d in (t,p):
            assert len(d)==120 and not d.duplicated(KEY+['team_id']).any()
            assert set(map(tuple,d[KEY].to_numpy()))==expected
            assert d.groupby(KEY).size().eq(20).all()
            assert d.merge(m[KEY+['cut_date','simulations']],on=KEY,validate='many_to_one',suffixes=('_detail','_metric')).eval('simulations_detail == simulations_metric').all()
            check=d.merge(m[KEY+['cut_date']],on=KEY,suffixes=('_detail','_metric'))
            assert check.cut_date_detail.eq(check.cut_date_metric).all()
        assert set(map(tuple,t[KEY+['team_id']].to_numpy()))==set(map(tuple,p[KEY+['team_id']].to_numpy()))
        assert p[POSITION_COLS].ge(0).all().all() and p[POSITION_COLS].le(1).all().all()
        assert np.allclose(p[POSITION_COLS].sum(axis=1),1)
        assert np.allclose(p.groupby(KEY)[POSITION_COLS].sum().to_numpy(),1)
    except (AssertionError, KeyError, ValueError):
        st.error('Los CSV del backtesting están incompletos o no son coherentes entre sí. Vuelve a ejecutar el backtesting completo.')
        st.stop()
    return m.sort_values(KEY),t,p


def percent(v,dec=1):
    return number(100*v,dec)+'%'


def bars(d,field):
    fig=go.Figure()
    for prefix,label,col in [('ensemble','Ensemble + Monte Carlo',RED),('ppg','Baseline PPG',GREY)]:
        y=d[f'{prefix}_{field}']
        fig.add_bar(x=d.label,y=y,name=label,marker_color=col,text=[number(v,3 if field=='spearman' else 2) for v in y],textposition='outside',cliponaxis=False)
    fig.update_layout(barmode='group',legend=dict(orientation='h',y=1.12),yaxis_title=METRICS[field])
    low=min(0,float(d[[f'ensemble_{field}',f'ppg_{field}']].min().min()))
    high=max(.01,float(d[[f'ensemble_{field}',f'ppg_{field}']].max().max()))
    fig.update_yaxes(range=[low,high*1.22])
    return fig


def trends(d,field):
    fig=go.Figure()
    for s,c in [('2024/25',GREY),('2025/26',RED)]:
        q=d[d.season==s].sort_values('cut_target')
        if q.empty: continue
        y=q[field]*(100 if field=='coverage_90' else 1)
        fig.add_scatter(x=['J'+str(j) for j in q.cut_target],y=y,mode='lines+markers',name=s,line=dict(color=c,width=3),marker=dict(size=9))
    if field=='coverage_90':
        fig.add_hline(y=90,line_dash='dash',line_color=INK,annotation_text='Nominal 90%')
        fig.update_yaxes(range=[0,105],ticksuffix='%')
    else: fig.update_yaxes(rangemode='tozero',title='Puntos')
    fig.update_layout(legend=dict(orientation='h',y=1.12))
    return fig


def point_comparison(d):
    fig=go.Figure()
    lo=min(d.actual_points.min(),d.points_p05.min())-3
    hi=max(d.actual_points.max(),d.points_p95.max())+3
    fig.add_scatter(x=[lo,hi],y=[lo,hi],mode='lines',line=dict(color=GREY,dash='dash'),name='Predicción perfecta',hoverinfo='skip')
    # Intervalo dibujado como segmento independiente: la media no tiene que estar dentro de P05/P95.
    xs=[];ys=[]
    for r in d.itertuples():
        xs.extend([r.actual_points,r.actual_points,None]);ys.extend([r.points_p05,r.points_p95,None])
    fig.add_scatter(x=xs,y=ys,mode='lines',line=dict(color='#F7B4B1',width=2),name='P05–P95',hoverinfo='skip')
    fig.add_scatter(x=d.actual_points,y=d.mean_points,mode='markers',name='Ensemble',marker=dict(color=d.color,size=11,line=dict(color='white',width=1)),text=d.team_name,hovertemplate='%{text}<br>Real: %{x:.0f}<br>Previsto: %{y:.2f}<extra></extra>')
    for r in d.itertuples():
        # Un escudo ausente puede convertirse en NaN; Plotly solo admite una imagen válida.
        if isinstance(r.crest, str) and r.crest.startswith('data:image/'):
            fig.add_layout_image(dict(source=r.crest,x=r.actual_points,y=r.mean_points,xref='x',yref='y',sizex=(hi-lo)*.045,sizey=(hi-lo)*.045,xanchor='center',yanchor='bottom',layer='above'))
    fig.update_xaxes(title='Puntos reales',range=[lo,hi]);fig.update_yaxes(title='Puntos previstos',range=[lo,hi])
    fig.update_layout(legend=dict(orientation='h',y=1.12))
    return fig


def position_heatmap(d,p):
    q=d[['team_id','team_name','actual_position']].sort_values('actual_position').merge(p,on='team_id',validate='one_to_one')
    fig=go.Figure(go.Heatmap(z=q[POSITION_COLS].to_numpy()*100,x=list(range(1,21)),y=q.team_name,colorscale=[[0,'#FFFFFF'],[.15,'#FFD4D2'],[.5,RED],[1,'#9F1717']],zmin=0,zmax=100,colorbar=dict(title='%'),hovertemplate='%{y}<br>Posición %{x}: %{z:.2f}%<extra></extra>'))
    fig.add_scatter(x=q.actual_position,y=q.team_name,mode='markers',name='Posición real',marker=dict(symbol='circle-open',size=13,color=INK,line=dict(width=2)),hovertemplate='%{y}<br>Posición real: %{x}<extra></extra>')
    fig.update_yaxes(autorange='reversed');fig.update_xaxes(dtick=1,title='Posición final');fig.update_layout(legend=dict(orientation='h',y=1.08))
    return fig


def render():
    hero('MODEL INTELLIGENCE / HISTORICAL VALIDATION','BACKTESTING','¿Hasta qué punto podemos anticipar la clasificación final?')
    m,t,p=get_results()
    teams=load('teams.csv').set_index('team_id').sportmonks_id.to_dict()
    selected=st.radio('Ámbito de evaluación',['2025/26','2024/25','Ambas temporadas'],horizontal=True,key='bt_scope')
    scope=m if selected=='Ambas temporadas' else m[m.season==selected]
    scope=scope.copy();scope['label']=scope.season+' · J'+scope.cut_target.astype(str) if selected=='Ambas temporadas' else 'J'+scope.cut_target.astype(str)
    if selected=='2025/26': st.caption('Evaluación retrospectiva principal · Entrenamiento previo a 2025/26. Resultados de la temporada conocidos por análisis anteriores.')
    else: st.caption('2024/25 participó en la selección del modelo: sus resultados son exploratorios, no un test independiente.')
    a,b,c,d=st.columns(4)
    mae=scope.ensemble_mae_points.mean();base=scope.ppg_mae_points.mean()
    metric(a,'bt_n','Simulaciones',number(scope.simulations.sum()))
    metric(b,'bt_mae','MAE de puntos',number(mae,2))
    metric(c,'bt_gain','Reducción MAE vs. PPG',percent(1-mae/base,2) if base>0 else '—')
    metric(d,'bt_coverage','Cobertura P05–P95',percent(scope.coverage_90.mean()))
    with st.container(key='panel_bt_models'):
        st.subheader('Ensemble frente a PPG')
        field=st.radio('Métrica',list(METRICS),format_func=METRICS.get,horizontal=True,key='bt_metric')
        chart(bars(scope,field),340,key='bt_bar')
        st.caption('Menor error es mejor; para Spearman, mayor es mejor. PPG = puntos por partido extrapolados a 38 encuentros.')
    left,right=st.columns(2)
    with left:
        with st.container(key='panel_bt_coverage'):
            st.subheader('Cobertura de puntos');chart(trends(scope,'coverage_90'),290,key='bt_cov')
    with right:
        with st.container(key='panel_bt_width'):
            st.subheader('Amplitud P05–P95');chart(trends(scope,'mean_interval_width'),290,key='bt_width')
    st.caption('Los intervalos reflejan incertidumbre de marcadores bajo un modelo congelado, no toda la incertidumbre del modelo. Los escenarios no son independientes.')
    with st.container(key='panel_bt_brier'):
        st.subheader('Calidad de las probabilidades')
        f=go.Figure()
        for (event,label),col in zip(EVENTS.items(),[RED,'#344054','#D6A53D']):
            f.add_bar(x=scope.label,y=scope[f'brier_{event}'],name=label,marker_color=col,hovertemplate='%{x}<br>Brier: %{y:.4f}<extra></extra>')
        f.update_layout(barmode='group',legend=dict(orientation='h',y=1.12),yaxis_title='Brier Score')
        chart(f,300,key='bt_brier');st.caption('Cuanto menor, mejor. No hay un baseline probabilístico equivalente; no comparar directamente eventos de frecuencia distinta.')
    st.subheader('Explorar un escenario histórico')
    options=list(map(tuple,scope[KEY].to_numpy()))
    season,cut=st.selectbox('Temporada y corte',options,format_func=lambda x:f'{x[0]} · J{x[1]} aprox.',key='bt_scenario')
    meta=m[(m.season==season)&(m.cut_target==cut)].iloc[0]
    q=t[(t.season==season)&(t.cut_target==cut)].copy()
    pos=p[(p.season==season)&(p.cut_target==cut)].copy()
    q['crest']=q.team_id.map(lambda x:image_uri('clubs',teams.get(x,np.nan)))
    q['color']=q.team_id.map(lambda x:club_color(teams.get(x,np.nan)))
    st.caption(f'Corte: {pd.Timestamp(meta.cut_date):%d/%m/%Y} · {int(meta.played)} jugados · {int(meta.pending)} pendientes · {number(meta.train_matches)} partidos de entrenamiento')
    a,b,c=st.columns(3)
    metric(a,'bt_detail_mae','MAE puntos',number(meta.ensemble_mae_points,2))
    metric(b,'bt_detail_rank','MAE posición',number(meta.ensemble_mae_position,2))
    metric(c,'bt_detail_rho','Spearman',number(meta.ensemble_spearman,3))
    with st.container(key='panel_bt_scatter'):
        st.subheader('Puntos reales y previstos');chart(point_comparison(q),460,key='bt_scatter',margin=dict(l=45,r=32,t=45,b=45))
    with st.container(key='panel_bt_table'):
        st.subheader('Comparación por equipo')
        cols={'crest':'Escudo','team_name':'Equipo','actual_position':'Pos. real','projected_rank':'Pos. prevista','baseline_rank':'Pos. PPG','current_points':'Pts corte','actual_points':'Pts reales','mean_points':'Pts previstos','baseline_points':'Pts PPG','points_error':'Error pts','points_p05':'P05','points_p95':'P95','covered_90':'Dentro intervalo'}
        show=q.sort_values('actual_position')[list(cols)].rename(columns=cols)
        cfg={'Escudo':st.column_config.ImageColumn('',width='small'),'Dentro intervalo':st.column_config.CheckboxColumn('Dentro intervalo')}
        cfg.update({k:st.column_config.NumberColumn(format='%.2f') for k in ['Pts previstos','Pts PPG','Error pts','P05','P95']})
        st.dataframe(show,hide_index=True,width='stretch',row_height=43,column_config=cfg,key='bt_table')
        st.download_button('Descargar comparación del escenario',q.drop(columns=['crest','color']).to_csv(index=False).encode('utf-8-sig'),file_name=f'backtesting_{season.replace("/","-")}_J{cut}.csv',mime='text/csv',key='bt_download')
    with st.container(key='panel_bt_pos'):
        st.subheader('Probabilidades de posición frente a resultado real');chart(position_heatmap(q,pos),650,key='bt_heatmap',margin=dict(l=15,r=28,t=45,b=40))
        st.caption('Círculo: posición final real reconstruida. Color: frecuencia de la posición en las simulaciones.')
    with st.expander('Metodología y limitaciones'):
        st.markdown('''- Ensemble congelado: Poisson 25%, Logística 25%, XGBoost 50%. Sin reoptimizar con el test.
- 50.000 simulaciones por corte. Los cortes son fechas reales próximas a 100, 200 y 300 partidos.
- Calendario definitivo conocido retrospectivamente; desempate aproximado, no clasificación oficial garantizada.
- Posición prevista = orden por posición media simulada. PPG = extrapolación de puntos por partido.
- MAE/RMSE y Spearman comparan puntos o posiciones finales. Brier binario promediado entre los 20 equipos.
- Cobertura empírica = proporción de equipos dentro de P05–P95. Los resultados de una temporada están correlacionados.
- Las fuerzas del equipo se congelan; no se modelan lesiones, cambios de entrenador o evolución futura del Elo.''')

render()
