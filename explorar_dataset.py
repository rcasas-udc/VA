"""Muestra cómo está organizado el dataset, para rellenar la configuración de datos.py.

Uso: python explorar_dataset.py <carpeta_del_dataset>
"""

import json
import os
import sys
from collections import Counter

import numpy as np
from skimage import io

EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def main(raiz):
    print('== Carpetas y número de archivos ==')
    imagenes = {}
    for carpeta, _, archivos in os.walk(raiz):
        tipos = Counter(os.path.splitext(a)[1].lower() for a in archivos)
        if archivos:
            print(f'  {os.path.relpath(carpeta, raiz)}: {dict(tipos)}  p. ej. {sorted(archivos)[:3]}')
        imgs = sorted(a for a in archivos if a.lower().endswith(EXT))
        if imgs:
            imagenes[carpeta] = imgs

    print('\n== Archivos JSON ==')
    for carpeta, _, archivos in os.walk(raiz):
        for a in archivos:
            if a.lower().endswith('.json'):
                ruta = os.path.join(carpeta, a)
                with open(ruta) as f:
                    datos = json.load(f)
                print(f'  {os.path.relpath(ruta, raiz)}  ({type(datos).__name__}, {len(datos)} elementos)')
                muestra = datos[:2] if isinstance(datos, list) else dict(list(datos.items())[:2])
                print('   ', json.dumps(muestra, ensure_ascii=False)[:500])

    print('\n== Primeras imágenes de cada carpeta ==')
    for carpeta, imgs in imagenes.items():
        for a in imgs[:2]:
            im = io.imread(os.path.join(carpeta, a))
            valores = np.unique(im)
            desc = (f'valores {valores.tolist()}' if len(valores) <= 6
                    else f'{len(valores)} valores distintos, rango [{im.min()}, {im.max()}]')
            print(f'  {os.path.relpath(os.path.join(carpeta, a), raiz)}: forma {im.shape}, '
                  f'tipo {im.dtype}, {desc}')
    print('\nLa carpeta del GT es la que tiene pocos valores distintos (3: fondo, disco y copa).')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print(__doc__)
    else:
        main(sys.argv[1])
