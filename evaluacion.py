"""Objetivo 4: métricas y tablas de evaluación (Persona A).

Todas las métricas comparan con el GT. Las funciones de tabla leen los archivos de
resultados descritos en el CONTRATO, así que evalúan cualquier alternativa.
"""

import csv
import os

import numpy as np
from skimage import io

from datos import leer_gt, mascaras_gt, centro_gt
from cdr import calcular_cdr
from localizacion import recortar_roi, tam_roi


# ---------------------------------------------------------------- 4a. Localización

def error_localizacion(centro_pred, gt, tam=None):
    disco, _ = mascaras_gt(gt)
    real = centro_gt(gt)
    radio = np.sqrt(disco.sum() / np.pi)
    dist = float(np.hypot(centro_pred[0] - real[0], centro_pred[1] - real[1]))
    _, (f0, c0, f1, c1) = recortar_roi(np.empty(gt.shape), centro_pred,
                                       tam_roi(gt) if tam is None else tam)
    fuera = disco.copy()
    fuera[f0:f1, c0:c1] = False
    f = int(np.clip(centro_pred[0], 0, gt.shape[0] - 1))
    c = int(np.clip(centro_pred[1], 0, gt.shape[1] - 1))
    return {
        'distancia_px': dist,
        'distancia_radios': float(dist / radio),        # 1 = un radio de disco
        'centro_en_disco': bool(disco[f, c]),
        'disco_en_roi': not fuera.any(),                # el disco del GT cabe entero en la ROI
    }


# ---------------------------------------------------------------- 4b. Segmentación

def metricas_segmentacion(pred, real):
    pred, real = pred.astype(bool), real.astype(bool)
    tp = np.logical_and(pred, real).sum()
    fp = np.logical_and(pred, ~real).sum()
    fn = np.logical_and(~pred, real).sum()
    return {
        'dice': 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0,
        'iou': tp / (tp + fp + fn) if (tp + fp + fn) else 1.0,
        'precision': tp / (tp + fp) if (tp + fp) else float('nan'),
        'sensibilidad': tp / (tp + fn) if (tp + fn) else float('nan'),
    }


# ---------------------------------------------------------------- 4c. CDR

def error_cdr(cdr_pred, cdr_real):
    return {'error_abs': abs(cdr_pred - cdr_real), 'error': cdr_pred - cdr_real}


def auc(puntuaciones, etiquetas):
    """Área bajo la curva ROC (equivale al test de Mann-Whitney): probabilidad de que una
    imagen con glaucoma tenga mayor CDR que una normal."""
    p = np.asarray(puntuaciones, float)
    y = np.asarray(etiquetas)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    mayor = (pos[:, None] > neg[None, :]).sum()
    empate = (pos[:, None] == neg[None, :]).sum()
    return float((mayor + 0.5 * empate) / (len(pos) * len(neg)))


# ---------------------------------------------------------------- Tablas

def _resumen(filas, metricas):
    """Media ± desviación de cada métrica, para todas, normales y glaucoma."""
    tabla = []
    for nombre, grupo in (('todas', filas),
                          ('normal', [f for f in filas if f['glaucoma'] == 0]),
                          ('glaucoma', [f for f in filas if f['glaucoma'] == 1])):
        fila = {'grupo': nombre, 'n': len(grupo)}
        for m in metricas:
            v = np.array([float(f[m]) for f in grupo], float)
            v = v[~np.isnan(v)]
            fila[m] = f'{v.mean():.3f} ± {v.std():.3f}' if len(v) else '-'
        tabla.append(fila)
    return tabla


def imprimir_tabla(tabla, titulo=''):
    if titulo:
        print(f'\n{titulo}')
    cols = list(tabla[0])
    anchos = [max(len(str(c)), *(len(str(f[c])) for f in tabla)) for c in cols]
    print('  '.join(str(c).ljust(a) for c, a in zip(cols, anchos)))
    for f in tabla:
        print('  '.join(str(f[c]).ljust(a) for c, a in zip(cols, anchos)))


def guardar_tabla(tabla, ruta):
    os.makedirs(os.path.dirname(ruta) or '.', exist_ok=True)
    with open(ruta, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(tabla[0]))
        w.writeheader()
        w.writerows(tabla)


def evaluar_localizacion(archivo_csv, entradas):
    """Lee resultados/localizacion_<metodo>.csv y evalúa las `entradas` indicadas."""
    with open(archivo_csv) as f:
        pred = {r['id']: (int(r['fila']), int(r['col'])) for r in csv.DictReader(f)}
    faltan = [e['id'] for e in entradas if e['id'] not in pred]
    if faltan:
        raise KeyError(f'{archivo_csv} no tiene resultados de {faltan[:5]}... '
                       'Ejecuta antes "localizar" con el mismo --conjunto.')
    filas = []
    for e in entradas:
        m = error_localizacion(pred[e['id']], leer_gt(e))
        filas.append({'id': e['id'], 'glaucoma': e['glaucoma'], **m})
    tabla = _resumen(filas, ['distancia_px', 'distancia_radios', 'centro_en_disco', 'disco_en_roi'])
    return tabla, filas


def evaluar_segmentacion(carpeta, entradas):
    """Lee resultados/segmentacion_<metodo>_<roi>/ y evalúa disco, copa y CDR."""
    with open(os.path.join(carpeta, 'cdr.csv')) as f:
        cdrs = {r['id']: float(r['cdr']) for r in csv.DictReader(f)}
    faltan = [e['id'] for e in entradas if e['id'] not in cdrs]
    if faltan:
        raise KeyError(f'{carpeta} no tiene resultados de {faltan[:5]}... '
                       'Ejecuta antes "segmentar" con el mismo --conjunto.')
    filas = []
    for e in entradas:
        disco_r, copa_r = mascaras_gt(leer_gt(e))
        disco_p = io.imread(os.path.join(carpeta, f"{e['id']}_disco.png")) > 127
        copa_p = io.imread(os.path.join(carpeta, f"{e['id']}_copa.png")) > 127
        md = metricas_segmentacion(disco_p, disco_r)
        mc = metricas_segmentacion(copa_p, copa_r)
        cdr_real = calcular_cdr(disco_r, copa_r)
        filas.append({'id': e['id'], 'glaucoma': e['glaucoma'],
                      'dice_disco': md['dice'], 'iou_disco': md['iou'],
                      'dice_copa': mc['dice'], 'iou_copa': mc['iou'],
                      'cdr_pred': cdrs[e['id']], 'cdr_real': cdr_real,
                      **error_cdr(cdrs[e['id']], cdr_real)})
    tabla = _resumen(filas, ['dice_disco', 'iou_disco', 'dice_copa', 'iou_copa',
                             'cdr_pred', 'cdr_real', 'error_abs'])
    pred = np.array([f['cdr_pred'] for f in filas])
    real = np.array([f['cdr_real'] for f in filas])
    ok = ~np.isnan(pred)
    extra = {
        'correlacion_cdr': float(np.corrcoef(pred[ok], real[ok])[0, 1]) if ok.sum() > 1 else float('nan'),
        'auc_cdr_pred': auc(pred[ok], [f['glaucoma'] for f, o in zip(filas, ok) if o]),
        'auc_cdr_real': auc(real, [f['glaucoma'] for f in filas]),
    }
    return tabla, filas, extra
