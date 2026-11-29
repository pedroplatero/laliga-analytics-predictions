"""Visualizaciones editoriales basadas en resultados registrados; no modifica CSV."""
from html import escape
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from src.dashboard_ui import club_color, image_uri, image_markup, number, RED, INK


def evolution(matches, clubs):
    """Clasificación acumulada por fecha, sin atribuir jornadas no disponibles."""
    teams=clubs[['club_id','club']].drop_duplicates('club_id').copy()
    ids=list(teams.club_id)
    results=matches.loc[matches.played].copy()
    results['date']=pd.to_datetime(results.date).dt.normalize()
    results=results.sort_values(['date','fixture_id'])
    if results[['home_goals','away_goals']].isna().any().any():
        raise ValueError('Hay partidos jugados sin marcador.')
    points=dict.fromkeys(ids,0); gf=points.copy(); ga=points.copy(); pj=points.copy()
    out=[]
    for date, rows in results.groupby('date',sort=True):
        for r in rows.itertuples(index=False):
            h,a=r.home_id,r.away_id; x,y=int(r.home_goals),int(r.away_goals)
            if h not in points or a not in points: raise ValueError('Club no reconocido en el calendario.')
            points[h]+=3 if x>y else int(x==y); points[a]+=3 if y>x else int(x==y)
            gf[h]+=x; ga[h]+=y; gf[a]+=y; ga[a]+=x; pj[h]+=1; pj[a]+=1
        order=sorted(ids,key=lambda i:(-points[i],-(gf[i]-ga[i]),-gf[i],str(i)))
        for rank,i in enumerate(order,1):
            out.append(dict(date=date,club_id=i,rank=rank,points=points[i],played=pj[i],goal_difference=gf[i]-ga[i]))
    return pd.DataFrame(out,columns=['date','club_id','rank','points','played','goal_difference']).merge(teams,on='club_id',how='left')


def animation_figure(history, selected, weekly=True):
    d=history.copy()
    dates=sorted(d.date.unique())
    if weekly:
        dates=list(pd.Series(dates).groupby(pd.Series(dates).dt.to_period('W-SUN')).max())
        d=d[d.date.isin(dates)]
    dates=[pd.Timestamp(x) for x in dates]
    if not dates or not selected: raise ValueError('No hay fechas o equipos seleccionados.')
    series=[d[d.club_id==i].sort_values('date') for i in selected]
    def traces(date):
        out=[]
        for i,r in zip(selected,series):
            t=r[r.date<=date]
            out.append(go.Scatter(x=t.date,y=t['rank'],name=str(r.club.iloc[0]),mode='lines+markers',line=dict(color=club_color(i),width=2.8),marker=dict(size=6),customdata=t[['points','played']].to_numpy(),hovertemplate='%{fullData.name}<br>%{x|%d/%m/%Y}<br>Posición %{y}<br>%{customdata[0]} pts · %{customdata[1]} PJ<extra></extra>'))
        return out
    names=[x.strftime('%Y-%m-%d') for x in dates]
    # Abrir con todo el historial visible. Play vuelve al primer fotograma.
    fig=go.Figure(data=traces(dates[-1]),frames=[go.Frame(name=n,data=traces(date),traces=list(range(len(selected)))) for n,date in zip(names,dates)])
    opts=dict(frame=dict(duration=450,redraw=False),transition=dict(duration=180),mode='immediate')
    fig.update_layout(xaxis=dict(type='date',range=[dates[0]-pd.Timedelta(days=1),dates[-1]+pd.Timedelta(days=1)],title='Fecha',tickformat='%d/%m'),yaxis=dict(range=[20.6,.4],dtick=1,title='Posición'),legend=dict(orientation='h',y=1.02,x=0),updatemenus=[dict(type='buttons',direction='left',x=0,y=-.19,xanchor='left',yanchor='top',buttons=[dict(label='▶ Reproducir',method='animate',args=[names,opts]),dict(label='Ⅱ Pausa',method='animate',args=[[None],dict(mode='immediate',frame=dict(duration=0,redraw=False),transition=dict(duration=0))])])],sliders=[dict(active=len(dates)-1,currentvalue=dict(prefix='Corte: '),x=.30,len=.70,y=-.19,pad=dict(t=10),steps=[dict(label=date.strftime('%d/%m'),method='animate',args=[[n],dict(mode='immediate',frame=dict(duration=0,redraw=False),transition=dict(duration=0))]) for n,date in zip(names,dates)])])
    return fig


def crest_probability_chart(rows, field, club_ids):
    """Barras horizontales con logos locales; no depende de la red."""
    d=rows.sort_values(field,kind='stable').reset_index(drop=True)
    vals=d[field].astype(float)*100
    y=list(range(len(d)))
    fig=go.Figure(go.Bar(x=vals,y=y,orientation='h',marker_color=[club_color(club_ids.get(t)) for t in d.team_id],text=[f'{v:.2f}%' for v in vals],textposition='outside',cliponaxis=False,customdata=d.team_name,hovertemplate='%{customdata}<br>%{x:.3f}%<extra></extra>'))
    for j,t in enumerate(d.team_id):
        uri=image_uri('clubs',club_ids.get(t))
        if uri: fig.add_layout_image(dict(source=uri,xref='x',yref='y',x=-6,y=j,sizex=7,sizey=.68,xanchor='center',yanchor='middle',sizing='contain',layer='above'))
    fig.update_xaxes(range=[-11,110],tickvals=[0,25,50,75,100],ticksuffix='%',title='Probabilidad (%)')
    fig.update_yaxes(tickmode='array',tickvals=y,ticktext=d.team_name.tolist(),range=[-.55,len(d)-.45],automargin=True,showgrid=False)
    fig.update_layout(showlegend=False)
    return fig


def crest_scatter(clubs):
    d=clubs.dropna(subset=['xG/PJ','xGA/PJ']).copy()
    fig=go.Figure(go.Scatter(x=d['xG/PJ'],y=d['xGA/PJ'],mode='markers',marker=dict(size=14,color=[club_color(i) for i in d.club_id],opacity=.65),customdata=d[['club','points','xpts']].to_numpy(),hovertemplate='%{customdata[0]}<br>xG/PJ: %{x:.2f}<br>xGA/PJ: %{y:.2f}<br>Puntos: %{customdata[1]}<br>xPTS: %{customdata[2]:.2f}<extra></extra>'))
    if d.empty: return fig
    dx=max(float(d['xG/PJ'].max()-d['xG/PJ'].min()),.5); dy=max(float(d['xGA/PJ'].max()-d['xGA/PJ'].min()),.5)
    for _,r in d.iterrows():
        uri=image_uri('clubs',r.club_id)
        if uri: fig.add_layout_image(dict(source=uri,xref='x',yref='y',x=r['xG/PJ'],y=r['xGA/PJ'],sizex=dx*.075,sizey=dy*.09,xanchor='center',yanchor='middle',sizing='contain',layer='above'))
    fig.update_xaxes(title='xG por partido',range=[d['xG/PJ'].min()-dx*.1,d['xG/PJ'].max()+dx*.1])
    fig.update_yaxes(title='xGA por partido',range=[d['xGA/PJ'].max()+dy*.1,d['xGA/PJ'].min()-dy*.1])
    fig.add_vline(x=d['xG/PJ'].mean(),line_dash='dash',line_color='#A7AFBA'); fig.add_hline(y=d['xGA/PJ'].mean(),line_dash='dash',line_color='#A7AFBA')
    return fig


def editorial_stat(label, value, detail, row=None, accent=RED):
    logo=''
    if row is not None:
        accent=club_color(row.club_id); logo=image_markup('clubs',row.club_id,row.club,48)
    return f'<div class="la-editor-stat" style="--accent:{accent}"><div><small>{escape(str(label))}</small><strong>{escape(str(value))}</strong><span>{escape(str(detail))}</span></div>{logo}</div>'
