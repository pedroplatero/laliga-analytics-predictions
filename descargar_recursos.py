"""Importa imágenes autorizadas desde un manifiesto de URLs, sin tocar los datos ETL.
El manifiesto usa las columnas kind,id,url (kind: clubs o players).
"""
import argparse
from pathlib import Path
from io import BytesIO
from urllib.parse import urlparse
import pandas as pd
import requests
from PIL import Image

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT/"assets"/"image_sources.csv")
    args=parser.parse_args()
    if not args.manifest.exists():
        parser.error("Crea assets/image_sources.csv con kind,id,url y URLs de imágenes que puedas utilizar.")
    data=pd.read_csv(args.manifest)
    for row in data.itertuples(index=False):
        try:
            if row.kind not in ("clubs","players") or urlparse(str(row.url)).scheme!="https":
                raise ValueError("kind o URL no válidos")
            target=ROOT/"assets"/row.kind/f"{int(row.id)}.png"
            if target.exists():
                continue
            with requests.get(row.url,timeout=(6,15),stream=True) as response:
                response.raise_for_status()
                if not response.headers.get("Content-Type","").lower().startswith("image/"):
                    raise ValueError("La respuesta no es una imagen")
                content=bytearray()
                for chunk in response.iter_content(65536):
                    content.extend(chunk)
                    if len(content)>5_000_000: raise ValueError("Imagen demasiado grande")
            with Image.open(BytesIO(content)) as im:
                im=im.convert("RGBA")
                im.thumbnail((400,400))
                target.parent.mkdir(parents=True,exist_ok=True)
                im.save(target)
            print(f"[OK] {row.kind}/{row.id}.png")
        except Exception as exc:
            print(f"[AVISO] {row.kind}/{row.id}: {exc}")

if __name__=="__main__":
    main()
