"""Carga del dataset, máscaras del ground truth y conjunto de test (Persona A)."""

import json
import os
import random

import numpy as np
from scipy import ndimage as ndi
from skimage import io, img_as_float

# --- Configuración: ajustar tras ejecutar explorar_dataset.py ---------------
RUTA_DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset')  # carpeta 'dataset' junto al código
ARCHIVO_INDICE = 'index.json'     # JSON de índice, relativo a RUTA_DATASET
CARPETA_IMAGENES = 'Images'       # relativa a RUTA_DATASET
CARPETA_GT = 'Masks'              # relativa a RUTA_DATASET

# Valores del GT (dataset de la práctica: 0 fondo, 1 anillo, 2 copa). None = automático.
GT_FONDO = 0
GT_DISCO = 1                      # anillo del disco (sin la copa)
GT_COPA = 2

ARCHIVO_TEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_ids.json')
# ----------------------------------------------------------------------------

EXTENSIONES = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def _buscar_archivo(carpeta, id_):
    """Archivo de imagen de `carpeta` cuyo nombre (sin extensión) es `id_`."""
    for ext in EXTENSIONES:
        for e in (ext, ext.upper()):
            ruta = os.path.join(carpeta, id_ + e)
            if os.path.isfile(ruta):
                return ruta
    return None


def _leer_indice():
    """Devuelve una lista de (id, etiqueta) a partir del JSON de índice.

    Admite los formatos más habituales. Si el vuestro es distinto, es la única
    función que hay que adaptar.
    """
    with open(os.path.join(RUTA_DATASET, ARCHIVO_INDICE)) as f:
        datos = json.load(f)

    claves_id = ('id', 'image', 'imagen', 'img', 'file', 'filename', 'name', 'ImgName')
    claves_etq = ('label', 'glaucoma', 'etiqueta', 'Label', 'class', 'Glaucoma')

    def id_de(valor):
        return os.path.splitext(os.path.basename(str(valor)))[0]

    if isinstance(datos, dict):
        # Formato del dataset de la práctica: metadatos + {id: {"id", "label", ...}}
        registros = {k: v for k, v in datos.items() if isinstance(v, dict)}
        if registros and all(any(c in v for c in claves_etq) for v in registros.values()):
            return [(id_de(v.get('id', k)), int(next(v[c] for c in claves_etq if c in v)))
                    for k, v in registros.items()]
        listas = [v for v in datos.values() if isinstance(v, list)]
        if len(datos) and all(isinstance(v, (int, float, bool)) for v in datos.values()):
            return [(id_de(k), int(v)) for k, v in datos.items()]
        if all(isinstance(v, dict) for v in datos.values()):
            pares = []
            for k, v in datos.items():
                etq = next((v[c] for c in claves_etq if c in v), None)
                pares.append((id_de(k), int(etq)))
            return pares
        if len(listas) == 1:
            datos = listas[0]

    if isinstance(datos, list) and datos and isinstance(datos[0], dict):
        pares = []
        for d in datos:
            id_ = next((d[c] for c in claves_id if c in d), None)
            etq = next((d[c] for c in claves_etq if c in d), None)
            if id_ is None or etq is None:
                raise ValueError(f'No reconozco las claves del JSON: {list(d)}. '
                                 'Adapta _leer_indice() en datos.py.')
            pares.append((id_de(id_), int(etq)))
        return pares

    raise ValueError('Formato de JSON no reconocido. Adapta _leer_indice() en datos.py.')


def cargar_dataset():
    """Lista de entradas del dataset, sin cargar las imágenes (ocupan mucho).

    Cada entrada: {"id", "ruta_imagen", "ruta_gt", "glaucoma"}.
    Las imágenes se leen bajo demanda con leer_imagen() y leer_gt().
    """
    entradas = []
    for id_, etq in _leer_indice():
        ruta_img = _buscar_archivo(os.path.join(RUTA_DATASET, CARPETA_IMAGENES), id_)
        ruta_gt = _buscar_archivo(os.path.join(RUTA_DATASET, CARPETA_GT), id_)
        if ruta_img is None or ruta_gt is None:
            raise FileNotFoundError(f'No encuentro la imagen o el GT de "{id_}". '
                                    'Revisa la configuración de datos.py.')
        entradas.append({'id': id_, 'ruta_imagen': ruta_img,
                         'ruta_gt': ruta_gt, 'glaucoma': etq})
    return entradas


def leer_imagen(entrada):
    """Imagen RGB (alto, ancho, 3) en float [0, 1]."""
    img = io.imread(entrada['ruta_imagen'])
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    return img_as_float(img[..., :3])


def leer_gt(entrada):
    """GT tal cual viene (alto, ancho), un solo canal."""
    gt = io.imread(entrada['ruta_gt'])
    if gt.ndim == 3:
        gt = gt[..., 0]
    return gt


def mascaras_gt(gt):
    """Máscaras booleanas (disco completo, copa) a partir del GT.

    Con GT_FONDO/GT_DISCO/GT_COPA a None, el fondo es el valor más frecuente y
    la copa es el valor más alejado del fondo (está rodeada por el anillo).
    """
    if None not in (GT_FONDO, GT_DISCO, GT_COPA):
        return (gt == GT_DISCO) | (gt == GT_COPA), gt == GT_COPA

    valores, cuentas = np.unique(gt, return_counts=True)
    fondo = valores[np.argmax(cuentas)]
    disco = gt != fondo
    otros = [v for v in valores if v != fondo]
    if len(otros) == 1:
        return disco, np.zeros_like(disco)

    # Profundidad de cada píxel dentro del disco: la copa es la zona más interior.
    profundidad = ndi.distance_transform_edt(disco)
    medias = {v: profundidad[gt == v].mean() for v in otros}
    copa_valor = max(medias, key=medias.get)
    return disco, gt == copa_valor


def centro_gt(gt):
    """Centroide (fila, col) del disco según el GT."""
    disco, _ = mascaras_gt(gt)
    filas, cols = np.nonzero(disco)
    return int(round(filas.mean())), int(round(cols.mean()))


def crear_test(entradas, fraccion=0.2, semilla=2627):
    """Elige el conjunto de test estratificado por etiqueta y lo guarda.

    No sobrescribe un test_ids.json existente: el test se fija una sola vez.
    """
    if os.path.exists(ARCHIVO_TEST):
        raise FileExistsError(f'{ARCHIVO_TEST} ya existe: el test no se vuelve a crear.')
    rng = random.Random(semilla)
    ids = []
    for etq in sorted({e['glaucoma'] for e in entradas}):
        grupo = sorted(e['id'] for e in entradas if e['glaucoma'] == etq)
        n = max(1, round(len(grupo) * fraccion))
        ids += rng.sample(grupo, n)
    with open(ARCHIVO_TEST, 'w') as f:
        json.dump({'semilla': semilla, 'fraccion': fraccion, 'ids': sorted(ids)}, f, indent=2)
    return sorted(ids)


def ids_test():
    with open(ARCHIVO_TEST) as f:
        return json.load(f)['ids']


def dividir(entradas):
    """(desarrollo, test): las entradas separadas según test_ids.json."""
    test = set(ids_test())
    return ([e for e in entradas if e['id'] not in test],
            [e for e in entradas if e['id'] in test])
