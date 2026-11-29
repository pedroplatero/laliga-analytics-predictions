import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.dashboard_ui import hero,metric,chart,RED
from src.dashboard_predictive import read,RESULTS,team_name
hero('MODEL INTELLIGENCE','RENDIMIENTO PREDICTIVO','Evaluación temporal, calibración e interpretabilidad del Ensemble.')
test=read('final_test_metrics.csv','python -m src.final_evaluation')
r=test.loc[test.method=='Ensemble final'].iloc[0]
c=st.columns(4)
for col,k,label,v in zip(c,['acc','ll','bs','ece'],['Accuracy test','Log Loss','Brier Score','ECE macro'],[f'{r["Accuracy (%)"]:.2f}%',f'{r["Log Loss"]:.5f}',f'{r["Brier Score"]:.5f}',f'{r["ECE macro"]:.5f}']): metric(col,'model_'+k,label,v)
base=test.loc[test.method=='Baseline frecuencias'].iloc[0]
with st.container(key='panel_model_impact'):
    st.subheader('Valor añadido frente al baseline · Test 2025/26')
    cs=st.columns(3)
    for col,k,label,value in zip(cs,['acc','ll','brier'],['Accuracy adicional','Reducción Log Loss','Reducción Brier'],[f'{r["Accuracy (%)"]-base["Accuracy (%)"]:+.2f} pp',f'{1-r["Log Loss"]/base["Log Loss"]:.2%}',f'{1-r["Brier Score"]/base["Brier Score"]:.2%}']):
        with col: st.metric(label,value)
    st.caption('ECE se muestra por separado: no es una medida de discriminación. La comparación se realiza sobre los mismos partidos.')
a,b,c=st.tabs(['Comparación y test','Calibración','Interpretabilidad'])
with a:
    with st.container(key='panel_model_compare'):
        d=read('ensemble_validation_comparison.csv','python -m src.ensemble')
        choice=st.radio('Métrica',['Log Loss','Accuracy (%)','Brier Score','CV Log Loss'],horizontal=True)
        d=d.sort_values(choice,ascending=choice=='Accuracy (%)')
        fig=px.scatter(d,x=choice,y='Modelo',color='Modelo',text=choice,color_discrete_map={'Ensemble CV':RED,'Ensemble uniforme':'#f08b82','XGBoost':'#7364A7','Poisson':'#CB3524','Logistica':'#326EBC','Random Forest':'#008E53'})
        fig.update_traces(marker=dict(size=15,line=dict(width=1,color='white')),texttemplate='%{x:.4f}',textposition='middle right',cliponaxis=False)
        fig.update_layout(showlegend=False); fig.update_xaxes(title=choice); fig.update_yaxes(title=''); chart(fig,330,key='models_compare')
        st.caption('Validación 2024/25; no se ha utilizado el test para optimizar. Escala ampliada para distinguir diferencias pequeñas.')
    l,rcol=st.columns(2)
    with l:
        with st.container(key='panel_model_test'):
            st.subheader('Test 2025/26'); st.dataframe(test[['method','Accuracy (%)','Log Loss','Brier Score','ECE macro']].rename(columns={'method':'Modelo'}),hide_index=True,width='stretch',column_config={c:st.column_config.NumberColumn(format='%.4f') for c in ['Log Loss','Brier Score','ECE macro']})
            d=read('final_validation_test_comparison.csv','python -m src.final_evaluation')
            st.dataframe(d[["phase","Accuracy (%)","Log Loss","Brier Score","ECE macro"]].rename(columns={"phase":"Evaluación"}),hide_index=True,width='stretch')
    with rcol:
        with st.container(key='panel_model_confusion'):
            d=read('final_test_confusion_matrix.csv','python -m src.final_evaluation').set_index('Real').reindex(index=['H','D','A'],columns=['H','D','A'])
            d.index=['Local','Empate','Visitante']; d.columns=['Local','Empate','Visitante']; fig=px.imshow(d,text_auto=True,color_continuous_scale=['#FFFFFF',RED],labels={'x':'Predicción','y':'Real','color':'Partidos'}); chart(fig,320,key='model_confusion')
    with st.container(key='panel_model_current'):
        st.subheader('Rendimiento en la temporada actual')
        st.dataframe(read('forecast_current_metrics.csv','python -m src.forecast'),hide_index=True,width='stretch')
with b:
    d=read('calibration_reliability.csv','python -m src.calibration')
    phase=st.selectbox('Muestra',d.phase.unique().tolist(),index=len(d.phase.unique())-1)
    if st.checkbox('Mostrar test 2025/26',key='model_test_cal'):
        d=read('final_test_reliability.csv','python -m src.final_evaluation'); phase=d.phase.iloc[0]
    cls=st.radio('Clase',['H','D','A'],format_func=RESULTS.get,horizontal=True,key='model_cal_class')
    d=d[(d.phase==phase)&(d['class']==cls)&(d.n>0)]
    fig=px.line(d,x='mean_probability',y='observed_frequency',color='method',markers=True,hover_data=['n'],labels={'mean_probability':'Probabilidad predicha','observed_frequency':'Frecuencia real'},color_discrete_sequence=[RED,'#667085']); fig.add_scatter(x=[0,1],y=[0,1],mode='lines',line=dict(dash='dash',color='#A7AFBA'),name='Ideal'); fig.update_xaxes(range=[0,1],tickformat='.0%'); fig.update_yaxes(range=[0,1],tickformat='.0%'); chart(fig,450,key='model_cal_curve')
    st.dataframe(read('calibration_metrics.csv','python -m src.calibration'),hide_index=True,width='stretch')
    st.caption('Se conserva la temperatura 1 por el umbral de mejora establecido antes del experimento.')
with c:
    d=read('explainability_permutation.csv','python -m src.explainability')
    typ=st.radio('Nivel',['group','feature'],format_func=lambda x:'Grupos' if x=='group' else 'Variables',horizontal=True)
    d=d[d.type==typ].nlargest(20,'importance_mean').sort_values('importance_mean')
    fig=px.bar(d,x='importance_mean',y='name',orientation='h',error_x='importance_std',labels={'importance_mean':'Aumento medio del Log Loss','name':''},color_discrete_sequence=[RED]); chart(fig,530,key='model_importance')
    cases=read('explainability_shap_cases.csv','python -m src.explainability')
    groups=read('explainability_shap_groups.csv','python -m src.explainability')
    options=cases.drop_duplicates('case').set_index('case')
    case=st.selectbox('Caso histórico de validación',list(options.index),format_func=lambda k:f'{team_name(options.loc[k,"home_team_id"])} – {team_name(options.loc[k,"away_team_id"])} · {k}')
    cls=st.radio('Resultado',['H','D','A'],format_func=RESULTS.get,horizontal=True,key='model_shap_class')
    row=cases[(cases.case==case)&(cases['class']==cls)].iloc[0]
    st.caption(f'Referencia {row.base_probability:.2%} → predicción {row.predicted_probability:.2%}')
    d=groups[(groups.case==case)&(groups['class']==cls)].sort_values('shap_pp')
    fig=px.bar(d,x='shap_pp',y='group',orientation='h',text_auto='.2f',labels={'shap_pp':'Contribución (pp)','group':''}); fig.update_traces(marker_color=['#008E53' if v>=0 else RED for v in d.shap_pp]); chart(fig,410,key='model_shap')
    st.caption('Explicaciones históricas, no pronósticos actuales ni relaciones causales.')
