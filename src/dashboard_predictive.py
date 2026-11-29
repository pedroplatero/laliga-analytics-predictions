"""Utilidades para el dashboard predictivo. No modifica datos ni modelos."""
from html import escape
import numpy as np
import pandas as pd
import streamlit as st
from src.dashboard_ui import DATA, load, matches, standings, show_image, image_uri, image_path, club_color

PROBS = {'prob_champion':'Campeón','prob_top4':'Top 4','prob_top6':'Top 6','prob_top7':'Top 7','prob_relegation':'Descenso'}
RESULTS = {'H':'Victoria local','D':'Empate','A':'Victoria visitante'}

def read(name, command):
    if not (DATA/name).is_file():
        st.warning(f'Falta {name}. Genera los datos desde la terminal: `{command}`.')
        st.stop()
    return load(name)

def club_info():
    return standings().set_index('team_id')[['club','club_id']].rename(columns={'club':'team_name'})

def team_name(t):
    info=club_info()
    if t in info.index: return str(info.loc[t,'team_name'])
    if (DATA/'teams.csv').is_file():
        historical=load('teams.csv').set_index('team_id')
        if t in historical.index: return str(historical.loc[t,'team_name'])
    return str(t)

def color(t):
    info=club_info()
    return club_color(info.loc[t,'club_id']) if t in info.index else '#667085'

def crest(t, width=64):
    info=club_info()
    if t in info.index:
        show_image('clubs',info.loc[t,'club_id'],info.loc[t,'team_name'],width=width)
    else:
        st.caption(str(t))

def club_picker(key, allow_all=False, default=None, expanded=False):
    info=club_info().sort_values('team_name')
    ids=list(info.index)
    state=f'{key}_selected'
    if state not in st.session_state or st.session_state[state] not in ids+(['all'] if allow_all else []):
        st.session_state[state]=default if default in ids else ('all' if allow_all else ids[0])
    with st.expander('Seleccionar equipo por escudo', expanded=expanded):
        if allow_all and st.button('Todos los equipos',key=f'{key}_all',type='primary' if st.session_state[state]=='all' else 'secondary'):
            st.session_state[state]='all'
            st.rerun()
        for start in range(0,len(ids),10):
            for col,t in zip(st.columns(10,gap="small"),ids[start:start+10]):
                with col:
                    with st.container(key=f'club_{key}_{t}'):
                        crest(t,44)
                        if st.button(team_name(t),key=f'{key}_{t}',width='stretch',type='primary' if st.session_state[state]==t else 'secondary'):
                            st.session_state[state]=t
                            st.rerun()
    selected=st.session_state[state]
    st.caption('Filtro: '+('Todos los equipos' if selected=='all' else team_name(selected)))
    return selected

def current_predictions():
    p=read('predictions_current_future.csv','python -m src.forecast').copy()
    p['date']=pd.to_datetime(p['date'])
    actual=matches()
    pending=actual.loc[~actual.played]
    played=actual.loc[actual.played]
    cutoff=pd.to_datetime(p.snapshot_date).dt.normalize().unique()
    cols=['fixture_id','date','home_team_id','away_team_id']
    def keys(d):
        return set(zip(d.fixture_id.astype(str),pd.to_datetime(d.date).dt.normalize(),d.home_team_id,d.away_team_id))
    if len(cutoff)!=1 or played.empty or pd.Timestamp(cutoff[0])!=played.date.max().normalize() or len(p)!=len(pending) or keys(p)!=keys(pending):
        st.error('Predicciones desactualizadas o calendario distinto. Ejecuta forecast y simulation_stability de nuevo.')
        st.stop()
    return p.sort_values('date'),pd.Timestamp(cutoff[0])

def simulation_data():
    command='python -m src.simulation_stability --batches 5 --simulations 10000 --seed 42'
    p,cutoff=current_predictions()
    m=read('simulation_stability_metadata.csv',command).iloc[0]
    if pd.Timestamp(m.snapshot_date).normalize()!=cutoff or int(m.pending)!=len(p) or int(m.played)!=len(matches().query('played')):
        st.error('La simulación agrupada no corresponde al corte de las predicciones. Regenera simulation_stability.')
        st.stop()
    if (DATA/'predictions_current_future.csv').stat().st_mtime_ns > (DATA/'simulation_stability_metadata.csv').stat().st_mtime_ns:
        st.warning('Las predicciones se han guardado después de la simulación. Regenera la simulación para confirmar que corresponde a la última versión.')
    s=read('simulation_stability_summary.csv',command).sort_values('projected_rank')
    pos=read('simulation_stability_positions.csv',command)
    hist=read('simulation_stability_points.csv',command)
    st.caption(f'Corte de datos: {cutoff:%d/%m/%Y} · {int(m.simulations):,} simulaciones · {int(m.played)} jugados · {int(m.pending)} pendientes'.replace(',','.'))
    return s,pos,hist,m

def asset_status():
    from src.dashboard_ui import ASSETS
    inventory=ASSETS/'inventario_imagenes.csv'
    if not inventory.exists(): return
    inv=pd.read_csv(inventory)
    with st.expander('Recursos gráficos'):
        for kind,label in [('clubs','Escudos'),('players','Fotos')]:
            rows=inv[inv.kind==kind]
            n=sum(image_path(kind,i) is not None for i in rows.id)
            st.caption(f'{label}: {n}/{len(rows)} del inventario')
        st.code('python descargar_imagenes_laliga.py --all', language='powershell')
        st.caption('Descarga local de escudos y fotos; usa recursos con permiso. Si falta una imagen, se muestran iniciales.')

def pct(v): return f'{v:.2%}'

def team_table(s):
    info=club_info()
    df=s.copy()
    df['Escudo']=df.team_id.map(lambda t:image_uri('clubs',info.loc[t,'club_id']) if t in info.index else None)
    fields=['projected_rank','Escudo','team_name','current_points','mean_points','points_p05','points_p95','mean_position',*PROBS]
    names={'projected_rank':'Pos.','team_name':'Equipo','current_points':'Pts actuales','mean_points':'Pts previstos','points_p05':'P05','points_p95':'P95','mean_position':'Pos. media',**PROBS}
    df=df[fields].rename(columns=names)
    for c in PROBS.values(): df[c]*=100
    cfg={'Escudo':st.column_config.ImageColumn('',width='small'),**{c:st.column_config.ProgressColumn(c,min_value=0,max_value=100,format='%.2f%%') for c in PROBS.values()},**{c:st.column_config.NumberColumn(c,format='%.2f') for c in ['Pts previstos','P05','P95','Pos. media']}}
    st.dataframe(df,hide_index=True,width='stretch',row_height=40,height=515,column_config=cfg)

@st.cache_resource(show_spinner=False)
def production_model(signature):
    from src import prediction as pred, explainability as xai
    train=pred.cargar_dataset()
    predict,features,_=xai.entrenar_ensemble(train)
    return predict,features,train[features].sample(n=min(xai.BACKGROUND_SIZE,len(train)),random_state=xai.SEED),xai.agrupar_features(features)

@st.cache_data(show_spinner=False)
def future_shap(fixture_id, signature, expected):
    from src import explainability as xai
    predict,features,background,groups=production_model(signature)
    rows=pd.read_csv(DATA/'features_current_future.csv')
    row=rows.loc[rows.fixture_id.astype(str)==str(fixture_id)]
    if len(row)!=1: raise ValueError('No se encuentra una única fila de features para el encuentro.')
    base,final,phi=xai.shap_grupos(predict,row.iloc[0],background,groups)
    np.testing.assert_allclose(final,expected,rtol=1e-6,atol=1e-7)
    return base,final,pd.DataFrame(phi*100,index=list(groups),columns=['A','D','H'])
