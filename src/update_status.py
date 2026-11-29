"""Indicador de actualización para la barra lateral V8 (solo lectura)."""
import json
from pathlib import Path
import streamlit as st

STATE = Path(__file__).resolve().parents[1] / 'logs' / 'actualizacion'


def _read(name):
    try:
        return json.loads((STATE/name).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def mostrar_estado_actualizacion():
    last = _read('ultima_correcta.json')
    attempt = _read('ultimo_intento.json')
    with st.expander('Actualización de datos'):
        if last:
            st.success('Última publicación correcta')
            st.caption('Ejecutada: '+str(last.get('finished_at','')))
            st.caption('Corte de resultados: '+str(last.get('snapshot_date','')))
            st.caption(f"Nuevos partidos: {last.get('new_matches','—')} · Jugados: {last.get('played','—')}")
            st.caption(f"Simulaciones: {last.get('simulations',0):,}".replace(',','.'))
        else:
            st.caption('Todavía no hay una publicación registrada por el nuevo pipeline.')
        if attempt and attempt.get('state')=='failed':
            st.warning('Último intento fallido. Consulta el registro local.')
            st.caption(str(attempt.get('step','')))
        elif attempt and attempt.get('state')=='running':
            st.info('Actualización en curso o interrumpida; comprobar registro local.')
        elif attempt and attempt.get('state')=='dry_run_ok':
            st.info('Última prueba correcta; no se publicaron datos.')
        st.caption('Ejecuta actualizar_laliga.cmd con Streamlit detenido.')
