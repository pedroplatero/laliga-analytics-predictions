"""Descarga imágenes por ID Sportmonks, sin modificar los CSV ni los modelos.
Uso: python descargar_imagenes_laliga.py --all
Los derechos de las imágenes pertenecen a sus titulares. Comprueba los permisos.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from io import BytesIO
import pandas as pd
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'assets'


def candidates(kind):
    if kind == 'clubs':
        paths = [ROOT/'data/processed/standings_clean.csv', ROOT/'data/raw/actual/standings.csv']
        id_col, name_col = 'club_id', 'club'
    else:
        paths = [ROOT/'data/processed/players_clean.csv', ROOT/'data/raw/actual/players.csv']
        id_col, name_col = 'player_id', 'player'
    for path in paths:
        if path.is_file():
            d = pd.read_csv(path)
            if {id_col, name_col} <= set(d):
                return [(kind,int(r[0]),str(r[1])) for r in d[[id_col,name_col]].dropna().drop_duplicates(id_col).itertuples(index=False,name=None)]
    d = pd.read_csv(ASSETS/'inventario_imagenes.csv')
    return [(kind,int(r.id),str(r.name)) for r in d[d.kind==kind].drop_duplicates('id').itertuples(index=False)]


def download(item):
    kind, ident, name = item
    target = ASSETS/kind/f'{ident}.png'
    for ext in ('png','jpg','jpeg','webp'):
        existing=target.with_suffix('.'+ext)
        if existing.is_file():
            try:
                with Image.open(existing) as im: im.verify()
                return kind,ident,name,'existing',''
            except Exception: pass
    folder = 'teams' if kind == 'clubs' else 'players'
    # Patrón observado en las rutas image_path publicadas por Sportmonks.
    url = f'https://cdn.sportmonks.com/images/soccer/{folder}/{ident % 32}/{ident}.png'
    try:
        with requests.get(url,timeout=(8,20),stream=True) as resp:
            resp.raise_for_status()
            if not resp.headers.get('Content-Type','').lower().startswith('image/'):
                raise ValueError('Respuesta no es imagen')
            payload=bytearray()
            for block in resp.iter_content(65536):
                payload.extend(block)
                if len(payload)>5_000_000: raise ValueError('Archivo demasiado grande')
        with Image.open(BytesIO(payload)) as im:
            im=im.convert('RGBA'); im.thumbnail((400,400))
            target.parent.mkdir(parents=True,exist_ok=True)
            tmp=target.with_suffix('.tmp'); im.save(tmp,format='PNG'); tmp.replace(target)
        return kind,ident,name,'downloaded',url
    except Exception as exc:
        return kind,ident,name,'failed',f'{url} | {exc}'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all',action='store_true',help='Escudos y fotos de jugadores')
    parser.add_argument('--players',action='store_true',help='Solo fotos de jugadores')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    kinds=['clubs','players'] if args.all else ['players'] if args.players else ['clubs']
    items=[x for k in kinds for x in candidates(k)]
    print(f'Recursos solicitados: {len(items)}',flush=True)
    print('Fuente: CDN Sportmonks. Verifica los derechos y las identidades de los recursos.',flush=True)
    rows=[]
    with ThreadPoolExecutor(max_workers=max(1,min(6,args.workers))) as pool:
        for row in pool.map(download,items):
            rows.append(row)
            if row[3]=='failed' or row[0]=='clubs' or len(rows)%25==0:
                print(f'[{len(rows)}/{len(items)}] {row[0]}/{row[1]} {row[2]}: {row[3]}',flush=True)
    d=pd.DataFrame(rows,columns=['kind','id','name','status','source_or_error'])
    ASSETS.mkdir(exist_ok=True)
    d.to_csv(ASSETS/'image_download_report.csv',index=False,encoding='utf-8-sig')
    print(d.groupby(['kind','status']).size().to_string())
    print('Informe: assets/image_download_report.csv')
    print('Si hay fallos, repite el comando o usa URLs autorizadas con descargar_recursos.py.')

if __name__=='__main__': main()
