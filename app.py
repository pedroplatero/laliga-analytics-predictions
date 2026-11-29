from src.update_status import mostrar_estado_actualizacion
import streamlit as st
from src.dashboard_ui import apply_style, matches, sidebar_brand

st.set_page_config(page_title="LaLiga Analytics", page_icon="⚽", layout="wide")
apply_style()
from pathlib import Path

if not (Path(__file__).resolve().parent / "data" / "processed" / "matches_current.csv").exists():
    from src.public_openfootball import render
    render()
    st.stop()

page = st.navigation([
        st.Page("pages/01_inicio.py", title="Vista general", icon=":material/dashboard:", default=True),
        st.Page("pages/02_clasificacion.py", title="Clasificación", icon=":material/leaderboard:"),
        st.Page("pages/03_equipos.py", title="Equipos", icon=":material/shield:"),
        st.Page("pages/04_jugadores.py", title="Jugadores", icon=":material/person:"),
        st.Page("pages/05_historico.py", title="Histórico", icon=":material/history:"),
        st.Page("pages/06_predicciones.py", title="Predicciones", icon=":material/query_stats:"),
        st.Page("pages/07_proyeccion.py", title="Proyección", icon=":material/emoji_events:"),
        st.Page("pages/08_montecarlo.py", title="Monte Carlo", icon=":material/insights:"),
        st.Page("pages/09_modelos.py", title="Modelos", icon=":material/analytics:"),
        st.Page("pages/10_backtesting.py", title="Backtesting", icon=":material/fact_check:"),
], position="top")

with st.sidebar:
    sidebar_brand()
    st.divider()
    st.caption("Fuentes: xGTables / Football-Data")
    played = matches().query("played")
    if not played.empty:
        st.caption(f"Último partido registrado: {played['date'].max():%d/%m/%Y}")
    st.caption("Proyecto independiente · No afiliado a LaLiga")
    from src.dashboard_predictive import asset_status
    asset_status()
    mostrar_estado_actualizacion()

page.run()
