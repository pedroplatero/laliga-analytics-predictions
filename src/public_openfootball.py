"""Public view using open data and the original V9 visual components.
The local V9 is untouched. No restricted datasets or proprietary assets are copied.
"""
from html import escape
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
from src.dashboard_ui import hero, sidebar_brand, chart, RED, INK, number
from src.dashboard_editorial import editorial_stat

REPO = 'https://github.com/openfootball/football.json'
RAW = 'https://raw.githubusercontent.com/openfootball/football.json/master'
TEXT_SOURCE = 'https://github.com/openfootball/espana/blob/master/2026-27/1-liga.txt'
PROJECT = 'https://github.com/pedroplatero/laliga-analytics-predictions'
# These five legacy array scores were checked against the public text edition.
VERIFIED_DRAWS = {
    ('2026-08-22', 'Valencia CF', 'RC Celta de Vigo'),
    ('2026-08-24', 'CA Osasuna', 'Levante UD'),
    ('2026-09-03', 'Real Sociedad de Fútbol', 'RC Celta de Vigo'),
    ('2026-09-06', 'Málaga CF', 'Levante UD'),
    ('2026-09-19', 'Athletic Club', 'Deportivo Alavés'),
}
COLORS = {'FC Barcelona':'#A50044','Real Madrid CF':'#7364A7','Club Atlético de Madrid':'#CB3524','Real Betis Balompié':'#008E53','Athletic Club':'#D71920','Real Sociedad de Fútbol':'#0055A5','RC Celta de Vigo':'#4299C7','Villarreal CF':'#B58B00','Valencia CF':'#E56A18','Sevilla FC':'#DF2534','RCD Espanyol de Barcelona':'#007FC8','Deportivo Alavés':'#005DAA','CA Osasuna':'#B90F28','Levante UD':'#8A2048','Getafe CF':'#1453A3','Rayo Vallecano de Madrid':'#EE252B','Real Racing Club de Santander':'#008C4A','RC Deportivo La Coruña':'#0067B1','Málaga CF':'#167CB4','Elche CF':'#008147'}
PHOTOS = [
    ('Raphinha','2021','Rccousins','Raphinha.jpg','https://upload.wikimedia.org/wikipedia/commons/f/fb/Raphinha.jpg'),
    ('Lamine Yamal','2026','Bryan Berlin / WikiPortraits','Lamine_Yamal_Argentina_v_Spain_19_July_2026-214.jpg','https://thumb.wikimedia.org/wikipedia/commons/thumb/b/b1/Lamine_Yamal_Argentina_v_Spain_19_July_2026-214.jpg/960px-Lamine_Yamal_Argentina_v_Spain_19_July_2026-214.jpg'),
    ('Kylian Mbappé','2026','Bryan Berlin / WikiPortraits','Kylian_Mbappe_France_v_Norway_26_June_26-041.jpg','https://thumb.wikimedia.org/wikipedia/commons/thumb/7/74/Kylian_Mbappe_France_v_Norway_26_June_26-041.jpg/500px-Kylian_Mbappe_France_v_Norway_26_June_26-041.jpg'),
]

def valid_score(ft):
    return isinstance(ft,list) and len(ft)==2 and all(type(v) is int and v>=0 for v in ft)

def parse_matches(payload, season):
    records=[]
    for match in payload['matches']:
        score=match.get('score')
        key=(match['date'],match['team1'],match['team2'])
        ft=score.get('ft') if isinstance(score,dict) else None
        if season=='2026-27' and key in VERIFIED_DRAWS and score==[0,0]:
            ft=score
        played=valid_score(ft)
        records.append(dict(jornada=match.get('round',''),fecha=key[0],local=key[1],visitante=key[2],goles_local=ft[0] if played else None,goles_visitante=ft[1] if played else None,disputado=played))
    df=pd.DataFrame(records)
    df['fecha']=pd.to_datetime(df.fecha, errors='raise')
    if len(df)!=380 or len(set(df.local)|set(df.visitante))!=20 or df.duplicated(['local','visitante']).any():
        raise ValueError('Calendario incompleto o estructura inesperada.')
    return df.sort_values('fecha').reset_index(drop=True)

@st.cache_data(ttl=3600, show_spinner=False)
def load_open_matches(season='2026-27'):
    r=requests.get(f'{RAW}/{season}/es.1.json', timeout=30)
    r.raise_for_status()
    return parse_matches(r.json(),season)

def standings(df, teams=None):
    teams=sorted(set(df.local)|set(df.visitante)) if teams is None else teams
    rows={t:dict(Equipo=t,PJ=0,PG=0,PE=0,PP=0,GF=0,GC=0,Pts=0) for t in teams}
    for m in df[df.disputado].itertuples(index=False):
        for team,gf,gc in [(m.local,int(m.goles_local),int(m.goles_visitante)),(m.visitante,int(m.goles_visitante),int(m.goles_local))]:
            x=rows[team]; x['PJ']+=1; x['GF']+=gf; x['GC']+=gc
            x['PG']+=int(gf>gc); x['PE']+=int(gf==gc); x['PP']+=int(gf<gc)
            x['Pts']+=3 if gf>gc else int(gf==gc)
    out=pd.DataFrame(rows.values()); out['DG']=out.GF-out.GC
    out=out.sort_values(['Pts','DG','GF','Equipo'],ascending=[False,False,False,True]).reset_index(drop=True)
    out.insert(0,'Pos.',out.index+1); return out

def current():
    try:
        df=load_open_matches()
    except (requests.RequestException,ValueError,KeyError,TypeError) as exc:
        st.error(f'No se ha podido cargar OpenFootball ({type(exc).__name__}). Vuelve a intentar más tarde.'); st.stop()
    played=df[df.disputado]
    cutoff=played.fecha.max().strftime('%d/%m/%Y') if not played.empty else 'Sin resultados'
    st.caption(f'Datos abiertos · Último resultado registrado: {cutoff} · {len(played)}/{len(df)} marcadores disponibles')
    if (~df.disputado & (df.fecha<pd.Timestamp.now().normalize())).any():
        st.warning('La fuente tiene partidos pasados sin marcador. La clasificación es parcial y no representa necesariamente la situación actual.')
    return df,played,standings(df)

def card(col,label,value,detail,accent=RED):
    with col: st.html(editorial_stat(label,value,detail,accent=accent))

def show_matches(df):
    d=df.copy(); d['Fecha']=d.fecha.dt.strftime('%d/%m/%Y')
    d['Resultado']=[f'{int(a)} – {int(b)}' if p else 'Sin resultado' for a,b,p in zip(d.goles_local,d.goles_visitante,d.disputado)]
    d=d.rename(columns={'jornada':'Jornada','local':'Local','visitante':'Visitante'})
    st.dataframe(d[['Fecha','Jornada','Local','Resultado','Visitante']],hide_index=True,width='stretch')

def overview():
    hero('SEASON OVERVIEW / 2026–27','EL FÚTBOL, DESDE LOS DATOS.','Análisis deportivo, rendimiento de equipos e inteligencia estadística.')
    df,p,t=current(); leader=t.iloc[0]; attack=t.loc[t.GF.idxmax()]
    cols=st.columns(4,gap='small')
    card(cols[0],'TEMPORADA',f'{len(p)}/{len(df)}','Marcadores disponibles')
    card(cols[1],'LÍDER DEL CORTE',f'{leader.Pts} pts',leader.Equipo,COLORS.get(leader.Equipo,RED))
    card(cols[2],'MEJOR ATAQUE',f'{attack.GF} GF',attack.Equipo,COLORS.get(attack.Equipo,RED))
    card(cols[3],'RITMO GOLEADOR',number((p.goles_local+p.goles_visitante).mean(),2),'Goles por encuentro')
    st.progress(len(p)/len(df),text=f'Cobertura de resultados · {len(p)/len(df):.1%}')
    left,right=st.columns([1.25,1],gap='medium')
    with left, st.container(key='panel_public_table'):
        st.subheader('La clasificación · Corte disponible')
        st.dataframe(t.head(10)[['Pos.','Equipo','PJ','DG','Pts']],hide_index=True,width='stretch',height=400)
    with right, st.container(key='panel_public_results'):
        st.subheader('Resultados de la competición')
        counts=[int((p.goles_local>p.goles_visitante).sum()),int((p.goles_local==p.goles_visitante).sum()),int((p.goles_local<p.goles_visitante).sum())]
        f=px.pie(names=['Local','Empate','Visitante'],values=counts,hole=.65,color_discrete_sequence=[RED,'#A7AFBA',INK]); f.update_layout(legend=dict(orientation='h',y=-.12)); chart(f,300,key='public_results')
    with st.container(key='panel_public_calendar'):
        st.subheader('Últimos marcadores registrados'); show_matches(p.tail(8).sort_values('fecha',ascending=False))
    st.caption('Consulta Modelos y Backtesting para conocer la evaluación original documentada; las predicciones por partido no se publican en esta versión.')

def ranking():
    hero('LEAGUE INTELLIGENCE','CLASIFICACIÓN','Puntos, goles y evolución por fecha.')
    df,p,t=current(); st.caption('Desempate provisional por puntos, diferencia de goles, goles a favor y nombre.')
    st.dataframe(t,hide_index=True,width='stretch',height=650)
    teams=t.Equipo.tolist(); selected=st.multiselect('Equipos para comparar',teams,default=teams[:5])
    if selected and not p.empty:
        rows=[]
        for date in sorted(p.fecha.unique()):
            h=standings(p[p.fecha<=date],teams); h['fecha']=date; rows.append(h)
        h=pd.concat(rows); h=h[h.Equipo.isin(selected)]
        fig=px.line(h,x='fecha',y='Pos.',color='Equipo',markers=True,color_discrete_map=COLORS); fig.update_yaxes(autorange='reversed',dtick=1); chart(fig,460,key='public_evolution')

def clubs():
    hero('CLUB INTELLIGENCE','EQUIPOS','Perfiles y comparaciones a partir de marcadores reales.')
    df,p,t=current(); team=st.selectbox('Selecciona un equipo',sorted(t.Equipo)); r=t[t.Equipo.eq(team)].iloc[0]
    st.subheader(team); cols=st.columns(4); c=COLORS.get(team,RED)
    for col,k,v in zip(cols,['PUNTOS','PARTIDOS','GOLES A FAVOR','GOLES EN CONTRA'],[r.Pts,r.PJ,r.GF,r.GC]):card(col,k,str(v),team,c)
    compare=st.selectbox('Comparar con',sorted(t.loc[~t.Equipo.eq(team),'Equipo']))
    d=t[t.Equipo.isin([team,compare])].copy(); d['Pts/PJ']=d.Pts.div(d.PJ.where(d.PJ>0)); d['GF/PJ']=d.GF.div(d.PJ.where(d.PJ>0)); d['GC/PJ']=d.GC.div(d.PJ.where(d.PJ>0)); long=d.melt(id_vars='Equipo',value_vars=['Pts/PJ','GF/PJ','GC/PJ'],var_name='Métrica',value_name='Valor')
    fig=px.bar(long,x='Métrica',y='Valor',color='Equipo',barmode='group',color_discrete_map=COLORS); chart(fig,350,key='public_compare')
    st.subheader('Calendario del equipo'); show_matches(df[df.local.eq(team)|df.visitante.eq(team)])

def calendar():
    hero('MATCH CENTRE','CALENDARIO','Calendario y resultados disponibles en la fuente.')
    df,p,t=current(); option=st.radio('Mostrar',['Todos','Con resultado','Sin resultado'],horizontal=True)
    show_matches(df if option=='Todos' else df[df.disputado.eq(option=='Con resultado')])

def portraits():
    hero('PLAYER EDITORIAL','JUGADORES','Selección de fotografías con licencia abierta.')
    st.info('Galería editorial, no ranking ni plantilla actual. Las estadísticas individuales todavía no están disponibles en una fuente autorizada para esta versión.')
    for col,(name,year,author,file,url) in zip(st.columns(3),PHOTOS):
        with col:
            with st.container(border=True):
                st.subheader(name); st.image(url,width=250)
                st.caption(f'Fotografía de {year}. {author}. [Archivo original](https://commons.wikimedia.org/wiki/File:{file}) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Sin modificaciones; se muestra una miniatura cuando está disponible.')
    st.caption('No se atribuyen estadísticas ni afiliaciones actuales a partir de estas fotografías. No existe patrocinio ni afiliación con los retratados.')

def history():
    hero('HISTORICAL INTELLIGENCE','HISTÓRICO','Resultados de temporadas abiertas y cobertura de cada fuente.')
    seasons=[f'{y}-{str(y+1)[-2:]}' for y in range(2019,2026)]
    season=st.selectbox('Temporada',seasons,index=len(seasons)-1)
    try: df=load_open_matches(season)
    except (requests.RequestException,ValueError,KeyError,TypeError) as exc: st.error(f'Fuente no disponible ({type(exc).__name__}).'); return
    p=df[df.disputado]; t=standings(df); st.caption(f'Marcadores disponibles: {len(p)}/{len(df)}. Solo se contabilizan resultados inequívocos.')
    if len(p)<len(df): st.warning('Temporada incompleta en la fuente; no se presenta como clasificación final oficial.')
    cols=st.columns(3); card(cols[0],'PARTIDOS',str(len(p)),'Marcadores disponibles'); card(cols[1],'GOLES',number((p.goles_local+p.goles_visitante).sum()),'Total registrado'); card(cols[2],'GOLES/PJ',number((p.goles_local+p.goles_visitante).mean(),2),'Promedio registrado')
    st.dataframe(t,hide_index=True,width='stretch',height=650)

def models():
    hero('MODEL INTELLIGENCE','MODELOS','Metodología y evaluación documentada del proyecto original.')
    st.info('Resultados retrospectivos de la V9 local, ya documentados en el README. No se recalculan a partir del calendario abierto de esta web.')
    cols=st.columns(3); card(cols[0],'ACCURACY TEST','51,84 %','Temporada 2025/26'); card(cols[1],'LOG LOSS','0,97133','Ensemble · test'); card(cols[2],'FEATURES','65 / 45','Desarrolladas / unión final')
    d=pd.DataFrame([['Poisson',25],['Logística multinomial',25],['XGBoost',50]],columns=['Modelo','Peso (%)']); chart(px.bar(d,x='Modelo',y='Peso (%)',color_discrete_sequence=[RED]),300,key='public_weights')
    m=pd.DataFrame([['Validación 2024/25','Ensemble',54.47,.97144,.57670],['Test 2025/26','Ensemble',51.84,.97133,.57596],['Test 2025/26','Baseline',48.95,1.05040,.63285]],columns=['Evaluación','Modelo','Accuracy (%)','Log loss','Brier'])
    st.dataframe(m,hide_index=True,width='stretch'); st.caption('La temporada de test no se usó para optimizar hiperparámetros, aunque se había explorado previamente. No es un test externo completamente ciego.')
    st.markdown(f'[Metodología completa y limitaciones]({PROJECT}#predictive-methodology)')

def backtesting():
    hero('MODEL INTELLIGENCE / HISTORICAL VALIDATION','BACKTESTING','Evaluación histórica documentada del proyecto original.')
    st.info('Métricas agregadas del README de la V9 local; no son predicciones calculadas con la fuente abierta de esta web.')
    rows=[['2024/25','J10',5.37,7.17,90],['2024/25','J20',6.48,7.69,65],['2024/25','J30',3.34,3.10,85],['2025/26','J10',4.30,8.46,95],['2025/26','J20',4.20,5.69,90],['2025/26','J30',3.21,3.66,85]]
    d=pd.DataFrame(rows,columns=['Temporada','Corte','Ensemble MAE','PPG MAE','Cobertura (%)']); cols=st.columns(3); card(cols[0],'SIMULACIONES','300.000','6 escenarios históricos'); card(cols[1],'MAE PUNTOS','4,48','Ensemble'); card(cols[2],'REDUCCIÓN MAE','24,82 %','Frente a PPG')
    d['Escenario']=d.Temporada+' '+d.Corte; long=d.melt(id_vars='Escenario',value_vars=['Ensemble MAE','PPG MAE'],var_name='Modelo',value_name='MAE puntos'); chart(px.bar(long,x='Escenario',y='MAE puntos',color='Modelo',barmode='group',color_discrete_sequence=[RED,'#A7AFBA']),390,key='public_backtest'); st.dataframe(d.drop(columns='Escenario'),hide_index=True,width='stretch')
    st.caption('La evaluación de 2024/25 es exploratoria. Cobertura media del intervalo del 90%: 85%. Seis escenarios dependientes; no garantizan rendimiento futuro.')
    st.markdown(f'[Evaluación y limitaciones completas]({PROJECT}#season-level-backtesting)')

def render():
    # Use explicit navigation before page.run(), rather than exposing the local pages automatically.
    page=st.navigation([
        st.Page(overview,title='Vista general',icon=':material/dashboard:',default=True),
        st.Page(ranking,title='Clasificación',icon=':material/leaderboard:'),
        st.Page(clubs,title='Equipos',icon=':material/shield:'),
        st.Page(portraits,title='Jugadores',icon=':material/person:'),
        st.Page(history,title='Histórico',icon=':material/history:'),
        st.Page(calendar,title='Calendario',icon=':material/calendar_month:'),
        st.Page(models,title='Modelos',icon=':material/analytics:'),
        st.Page(backtesting,title='Backtesting',icon=':material/fact_check:'),
    ],position='top')
    with st.sidebar:
        sidebar_brand(); st.divider(); st.caption('Versión pública · Datos abiertos'); st.markdown(f'[OpenFootball]({REPO}) · [Edición textual]({TEXT_SOURCE})'); st.markdown(f'[Código y documentación V9]({PROJECT})'); st.caption('Proyecto independiente, no afiliado a LaLiga. Predicciones por encuentro y Monte Carlo interactivo de la V9 local no disponibles en esta versión.'); st.caption('Fotografías: créditos y licencias en Jugadores.')
    page.run()
