"""Métricas descriptivas para el comparador de clubes; sin dependencia de Streamlit."""
import pandas as pd

METRICS = {'Puntos/PJ':'points','GF/PJ':'goals_for','GC/PJ':'goals_against','xG/PJ':'xg','xGA/PJ':'xga','xPTS/PJ':'xpts'}

def club_rates(standings):
    data=standings.copy().set_index('team_id',verify_integrity=True)
    played=pd.to_numeric(data['played'],errors='coerce')
    rates=pd.DataFrame({label:pd.to_numeric(data[field],errors='coerce').div(played.where(played>0)) for label,field in METRICS.items()},index=data.index)
    # Los goles encajados y xGA se interpretan en sentido inverso.
    ranks=pd.DataFrame({label:rates[label].rank(pct=True,ascending=label not in ('GC/PJ','xGA/PJ'),method='average')*100 for label in rates},index=data.index)
    return rates,ranks
