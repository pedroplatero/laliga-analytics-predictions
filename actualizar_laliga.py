"""Pipeline local de actualización. Ejecutar desde cualquier directorio.
No modifica los módulos existentes. Publica data/ solo tras validar todo el flujo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
STATE = ROOT / 'logs' / 'actualizacion'
RAW_NAMES = {'fixtures.csv', 'players.csv', 'standings.csv', 'sp1.csv'}
FROZEN = ('best_hyperparameters.csv', 'ensemble_selected_weights.csv',
          'calibration_selected.csv', 'final_test_metrics.csv',
          'final_test_predictions.csv')
ETL = ('matches_current.csv', 'standings_clean.csv', 'players_clean.csv',
       'standings_calculated.csv')
FEATURES = ('features_matches.csv', 'features_current_played.csv', 'ratings_elo_current.csv')
FORECAST = ('forecast_current_metrics.csv', 'forecast_current_played.csv',
            'features_current_future.csv', 'predictions_current_future.csv', 'future_score_probabilities.csv')
SIMULATION = ('simulation_summary.csv', 'simulation_position_probabilities.csv',
              'simulation_points_distribution.csv', 'simulation_metadata.csv')
STABILITY = ('simulation_stability_runs.csv', 'simulation_stability_comparison.csv',
             'simulation_stability_summary.csv', 'simulation_stability_positions.csv',
             'simulation_stability_points.csv', 'simulation_stability_metadata.csv')


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def retry_io(operation, *args):
    """Reintentar bloqueos transitorios sin ocultar errores permanentes."""
    for attempt in range(10):
        try:
            return operation(*args)
        except OSError as exc:
            if not (isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32, 33)) or attempt == 9:
                raise
            time.sleep(min(0.25 * 2 ** attempt, 2.0))


def write_json(path, data):
    # Nombre temporal exclusivo y en el mismo directorio: reemplazo atomico.
    fd, name = tempfile.mkstemp(prefix=path.stem + '_', suffix='.tmp', dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as out:
            json.dump(data, out, ensure_ascii=False, indent=2)
        retry_io(os.replace, tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as exc:
            print(f'[AVISO] No se pudo limpiar {tmp}: {exc}', file=sys.stderr)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_hashes(processed):
    return {f: sha(processed / f) for f in FROZEN}


def raw_signatures(stage):
    folder = stage / 'data' / 'raw' / 'actual'
    files = {p.name.lower(): p for p in folder.iterdir() if p.is_file()}
    require(RAW_NAMES <= files.keys(), 'Faltan CSV actuales en data/raw/actual: ' + str(RAW_NAMES - files.keys()))
    return {k: (files[k].stat().st_mtime_ns, sha(files[k])) for k in RAW_NAMES}


def read_matches(processed):
    df = pd.read_csv(processed / 'matches_current.csv', dtype={'fixture_id': str}, parse_dates=['date'])
    flags = df.played.astype(str).str.strip().str.lower().map({'true': True, 'false': False, '1': True, '0': False})
    require(flags.notna().all(), 'Estados played no válidos')
    df['played'] = flags.astype(bool)
    ids = set(df.home_team_id) | set(df.away_team_id)
    require(len(df) == 380 and len(ids) == 20 and df.fixture_id.is_unique and df.fixture_id.notna().all(), 'Calendario no válido')
    require(set(df.season) == {'2026/27'} and df.date.notna().all(), 'Temporada o fechas no válidas')
    df['date'] = df['date'].dt.normalize()
    require(set(zip(df.home_team_id, df.away_team_id)) == {(a,b) for a in ids for b in ids if a != b}, 'Calendario incompleto')
    played = df[df.played].copy()
    goals = played[['home_goals','away_goals']].to_numpy(float)
    require(len(played) > 0 and np.isfinite(goals).all() and (goals >= 0).all() and (goals == np.floor(goals)).all(), 'Marcadores no válidos')
    return df, played


def validate_etl(processed, previous):
    actual, played = read_matches(processed)
    keys = ['home_team_id', 'away_team_id']
    old = previous.set_index(keys)
    new = played.set_index(keys)
    require(old.index.isin(new.index).all(), 'Han desaparecido resultados conocidos: no se publica la descarga')
    corrections = int((old[['home_goals','away_goals']] != new.loc[old.index, ['home_goals','away_goals']]).any(axis=1).sum())
    # Comprobar que la clasificación y los marcadores corresponden al mismo estado.
    s = pd.read_csv(processed / 'standings_clean.csv').set_index('team_id')
    ids = set(actual.home_team_id) | set(actual.away_team_id)
    require(s.index.is_unique and set(s.index) == ids, 'Clasificación: equipos incorrectos')
    for team in ids:
        h = played[played.home_team_id == team]
        a = played[played.away_team_id == team]
        gf = np.r_[h.home_goals, a.away_goals]
        ga = np.r_[h.away_goals, a.home_goals]
        totals = {'played': len(gf), 'points': int(3*(gf>ga).sum()+(gf==ga).sum()),
                  'won': int((gf>ga).sum()), 'drawn': int((gf==ga).sum()), 'lost': int((gf<ga).sum()),
                  'goals_for': int(gf.sum()), 'goals_against': int(ga.sum())}
        for col, value in totals.items():
            require(s.loc[team,col] == value, f'Clasificación y resultados no sincronizados: {team}, {col}')
    cutoff = played.date.max().normalize()
    pending = actual[~actual.played]
    require(not pending.empty, 'Temporada finalizada: forecast actual necesita partidos pendientes')
    require(pending.date.min().normalize() > cutoff, 'Jornada parcial o aplazado antes del corte: forecast no admite pendientes en fechas ya jugadas. Reintentar tras sincronizar la jornada o revisar calendario.')
    return {'snapshot_date': str(cutoff.date()), 'played': len(played), 'pending': len(pending),
            'new_matches': len(played)-len(previous), 'corrected_scores': corrections}


def verify_outputs(processed, names, previous_signatures):
    for name in names:
        p = processed / name
        require(p.is_file() and p.stat().st_size > 0, f'No se generó {name}')
        sig = (p.stat().st_mtime_ns, sha(p))
        require(sig != previous_signatures.get(name), f'No se regeneró {name}; revisar salida del módulo')


def signatures(processed, names):
    return {name: ((processed/name).stat().st_mtime_ns, sha(processed/name))
            for name in names if (processed/name).is_file()}


def validate_final(processed, info, n, batches):
    actual, played = read_matches(processed)
    pending = actual[~actual.played]
    pred = pd.read_csv(processed/'predictions_current_future.csv', dtype={'fixture_id':str}, parse_dates=['date','snapshot_date'])
    require(pred.fixture_id.is_unique and set(pred.fixture_id) == set(pending.fixture_id), 'IDs de predicción desactualizados')
    pred['date'] = pred['date'].dt.normalize()
    idx = pred.set_index('fixture_id')
    p = pending.set_index('fixture_id')
    for col in ['date','home_team_id','away_team_id']:
        require(idx.loc[p.index,col].eq(p[col]).all(), f'Predicciones desactualizadas: {col}')
    require(pred.snapshot_date.dt.strftime('%Y-%m-%d').eq(info['snapshot_date']).all(), 'Fecha de corte incorrecta')
    probs = pred[['prob_home','prob_draw','prob_away']].to_numpy(float)
    require(np.isfinite(probs).all() and (probs>=0).all() and np.allclose(probs.sum(1),1,atol=1e-8,rtol=0), 'Probabilidades 1X2 inválidas')
    require(len(pd.read_csv(processed/'features_current_played.csv')) == len(played), 'Features jugados desactualizadas')
    require(len(pd.read_csv(processed/'features_current_future.csv')) == len(pending), 'Features futuras desactualizadas')
    ids = set(actual.home_team_id) | set(actual.away_team_id)
    for meta, summary, position, hist, count in [
        ('simulation_metadata.csv','simulation_summary.csv','simulation_position_probabilities.csv','simulation_points_distribution.csv',n),
        ('simulation_stability_metadata.csv','simulation_stability_summary.csv','simulation_stability_positions.csv','simulation_stability_points.csv',n*batches)]:
        m = pd.read_csv(processed/meta)
        require(len(m)==1, f'Metadatos inválidos: {meta}')
        r=m.iloc[0]
        require(str(r.snapshot_date)==info['snapshot_date'] and int(r.played)==len(played) and int(r.pending)==len(pending) and int(r.simulations)==count, f'Simulación desactualizada: {meta}')
        s=pd.read_csv(processed/summary)
        require(len(s)==20 and set(s.team_id)==ids, f'Resumen de equipos inválido: {summary}')
        for col,total in [('prob_champion',1),('prob_top4',4),('prob_top6',6),('prob_top7',7),('prob_relegation',3)]:
            require(s[col].between(0,1).all() and np.isclose(s[col].sum(),total,atol=1e-8,rtol=0), f'Probabilidades inválidas: {col}')
        z=pd.read_csv(processed/position)
        mat=z[[f'position_{i}' for i in range(1,21)]].to_numpy(float)
        require(len(z)==20 and set(z.team_id)==ids and (mat>=0).all() and np.allclose(mat.sum(0),1) and np.allclose(mat.sum(1),1), 'Matriz de posiciones inválida')
        h=pd.read_csv(processed/hist)
        require(set(h.team_id)==ids and h.groupby('team_id')['count'].sum().eq(count).all(), 'Distribución de puntos inválida')


def publish(root, stage, backup):
    # Windows puede impedir renombrar un directorio abierto: detener Streamlit.
    # La copia anterior se conserva completa, también después del éxito.
    require(not backup.exists(), 'Ya existe el directorio de respaldo')
    retry_io(os.replace, root/'data', backup)
    try:
        retry_io(os.replace, stage/'data', root/'data')
    except BaseException:
        retry_io(os.replace, backup, root/'data')
        raise


def run_step(stage, command, name, outputs, log, status):
    status['step']=name
    status['steps'].append({'name':name,'state':'running','started_at':now()})
    write_json(STATE/'ultimo_intento.json',status)
    processed=stage/'data'/'processed'
    before=signatures(processed, outputs)
    start=time.monotonic()
    print(f'\n--- {name} ---',flush=True)
    log.write(f'\n--- {name} ---\n'); log.flush()
    env=os.environ.copy(); env.pop('PYTHONPATH',None)
    env['PYTHONIOENCODING']='utf-8'; env['PYTHONUNBUFFERED']='1'
    proc=subprocess.Popen([sys.executable,*command],cwd=stage,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    try:
        for line in proc.stdout:
            print(line,end='',flush=True); log.write(line); log.flush()
        require(proc.wait()==0, f'Falló {name}: código {proc.returncode}')
    except BaseException:
        if proc.poll() is None:
            proc.terminate(); proc.wait()
        raise
    finally:
        proc.stdout.close()
    verify_outputs(processed,outputs,before)
    status['steps'][-1].update(state='ok',seconds=round(time.monotonic()-start,2),finished_at=now())
    write_json(STATE/'ultimo_intento.json',status)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sin-descarga',action='store_true',help='Usar CSV brutos locales; no contactar proveedores')
    parser.add_argument('--no-publicar',action='store_true',help='Probar todas las etapas sin reemplazar data/')
    parser.add_argument('--simulations',type=int,default=10000,help='Temporadas por lote')
    parser.add_argument('--batches',type=int,default=5)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    require(1000<=args.simulations<=20000 and 2<=args.batches<=20 and args.simulations*args.batches<=100000 and args.seed>=0,'Configuración Monte Carlo inválida')
    STATE.mkdir(parents=True,exist_ok=True)
    lock=STATE/'ejecucion.lock'
    try:
        lock.mkdir()
    except FileExistsError:
        print(f'Hay una ejecución activa o interrumpida: {lock}. No borrar sin comprobar los procesos.',file=sys.stderr)
        return 2
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    status={'run_id':stamp,'state':'running','started_at':now(),'download_requested':not args.sin_descarga,
            'dry_run':args.no_publicar,'simulations':args.simulations*args.batches,'steps':[]}
    logfile=STATE/f'{stamp}.log'; status['log']=str(logfile.relative_to(ROOT))
    backup=STATE/'backups'/stamp/'data'; stage=None; published=False
    try:
        write_json(STATE/'ultimo_intento.json',status)
        require((ROOT/'main.py').is_file() and (ROOT/'src').is_dir() and (ROOT/'data'/'processed').is_dir(),'Ejecutar en el proyecto LaLiga completo')
        _, previous=read_matches(ROOT/'data'/'processed')
        frozen=frozen_hashes(ROOT/'data'/'processed')
        stage=Path(tempfile.mkdtemp(prefix='laliga_stage_',dir=STATE))
        shutil.copy2(ROOT/'main.py',stage/'main.py')
        shutil.copytree(ROOT/'src',stage/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copytree(ROOT/'data',stage/'data')
        for name in ('.env','requirements.txt'):
            if (ROOT/name).is_file(): shutil.copy2(ROOT/name,stage/name)
        processed=stage/'data'/'processed'
        raw_before=raw_signatures(stage)
        with logfile.open('w',encoding='utf-8') as log:
            print('LALIGA | ACTUALIZACION CONTROLADA | '+stamp,flush=True)
            run_step(stage,['main.py']+([] if args.sin_descarga else ['--actualizar']), '01 - ETL y descarga' if not args.sin_descarga else '01 - ETL local', ETL,log,status)
            if not args.sin_descarga:
                raw_after=raw_signatures(stage)
                require(all(raw_after[k]!=raw_before[k] for k in RAW_NAMES),'No se confirmaron las cuatro descargas. Revisar log; no se publica una actualización posiblemente incompleta.')
            info=validate_etl(processed,previous); status.update(info)
            run_step(stage,['-m','src.features'],'02 - Feature Engineering y Elo',FEATURES,log,status)
            run_step(stage,['-m','src.forecast'],'03 - Predicciones',FORECAST,log,status)
            run_step(stage,['-m','src.simulation','--simulations',str(args.simulations),'--seed',str(args.seed)],'04 - Monte Carlo base',SIMULATION,log,status)
            run_step(stage,['-m','src.simulation_stability','--batches',str(args.batches),'--simulations',str(args.simulations),'--seed',str(args.seed)],'05 - Monte Carlo agrupado',STABILITY,log,status)
            status['step']='06 - Validación y publicación'
            validate_final(processed,info,args.simulations,args.batches)
            require(frozen_hashes(processed)==frozen,'Se modificaron archivos de evaluación o configuración congelada')
            if not args.no_publicar:
                backup.parent.mkdir(parents=True,exist_ok=True)
                status['backup']=str(backup.relative_to(ROOT))
                write_json(STATE/'ultimo_intento.json',status)
                publish(ROOT,stage,backup)
                published=True
            status.update(state='dry_run_ok' if args.no_publicar else 'success',finished_at=now(),step='Completado')
            if not args.no_publicar:
                write_json(STATE/'ultima_correcta.json',status)
            write_json(STATE/'ultimo_intento.json',status)
            message=f"[OK] {'Prueba sin publicar' if args.no_publicar else 'Datos publicados'} | Corte: {info['snapshot_date']} | Nuevos: {info['new_matches']} | Jugados: {info['played']} | Pendientes: {info['pending']} | Simulaciones: {status['simulations']}"
            print(message); log.write(message+'\n')
    except (Exception, KeyboardInterrupt) as exc:
        status.update(state='failed',finished_at=now(),error=str(exc),data_published=published)
        if status['steps'] and status['steps'][-1]['state']=='running': status['steps'][-1]['state']='failed'
        # Si una interrupción dejó data ausente tras el primer renombrado, restaurar.
        if not (ROOT/'data').exists() and backup.exists():
            try:
                retry_io(os.replace, backup, ROOT/'data')
            except OSError as restore_exc:
                print(f'[ERROR CRITICO] Restauracion pendiente. Copia anterior: {backup} | {restore_exc}', file=sys.stderr)
        try:
            write_json(STATE/'ultimo_intento.json',status)
        except OSError as state_exc:
            print(f'[AVISO] No se pudo registrar el estado: {state_exc}', file=sys.stderr)
        try:
            with logfile.open('a',encoding='utf-8') as log: log.write('\n[ERROR] '+str(exc)+'\n')
        except OSError as log_exc:
            print(f'[AVISO] No se pudo escribir el log: {log_exc}', file=sys.stderr)
        if published:
            print('[AVISO] Los datos nuevos ya fueron publicados; el error es posterior. Revisar registros antes de repetir.', file=sys.stderr)
        print('[ERROR] '+str(exc),file=sys.stderr)
        print('Consulta '+str(logfile),file=sys.stderr)
        return 1
    finally:
        if stage is not None: shutil.rmtree(stage,ignore_errors=True)
        try:
            retry_io(lock.rmdir)
        except OSError as exc:
            print(f'[AVISO] No se pudo retirar el bloqueo: {lock} | {exc}. Comprobar procesos antes de retirarlo manualmente.', file=sys.stderr)
            lock_cleanup_failed = True
        else:
            lock_cleanup_failed = False
    return 3 if lock_cleanup_failed else 0


if __name__=='__main__':
    raise SystemExit(main())
