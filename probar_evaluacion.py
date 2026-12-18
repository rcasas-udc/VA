"""Comprueba que las métricas funcionan usando el GT alterado como falsa predicción.

No necesita la segmentación de B: si las métricas están bien, el GT tal cual da
Dice = 1 y error de CDR = 0, y las alteraciones empeoran los valores como se espera.

Uso: python probar_evaluacion.py [número de imágenes]
"""

import sys

import numpy as np
from scipy import ndimage as ndi

import datos
import evaluacion as ev
from cdr import calcular_cdr


def alteraciones(m):
    return {
        'igual': m,
        'erosionada 5': ndi.binary_erosion(m, iterations=5),
        'dilatada 5': ndi.binary_dilation(m, iterations=5),
        'desplazada 20': np.roll(m, 20, axis=1),
        'vacía': np.zeros_like(m),
    }


def main(n):
    desarrollo, _ = datos.dividir(datos.cargar_dataset())
    for e in desarrollo[:n]:
        gt = datos.leer_gt(e)
        disco, copa = datos.mascaras_gt(gt)
        cdr_real = calcular_cdr(disco, copa)
        print(f'\n{e["id"]} (glaucoma={e["glaucoma"]}, CDR real {cdr_real:.3f})')
        for nombre, copa_alt in alteraciones(copa).items():
            m = ev.metricas_segmentacion(copa_alt, copa)
            c = calcular_cdr(disco, copa_alt)
            print(f'  copa {nombre:14s} Dice {m["dice"]:.3f}  IoU {m["iou"]:.3f}  '
                  f'CDR {c:.3f}  error {abs(c - cdr_real):.3f}')
        centro = datos.centro_gt(gt)
        for desp in (0, 30, 100):
            r = ev.error_localizacion((centro[0], centro[1] + desp), gt)
            print(f'  centro desplazado {desp:3d} px -> {r}')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
