"""Visualización de resultados (para analizar errores y para la memoria)."""

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from datos import mascaras_gt, centro_gt
from localizacion import recortar_roi


def ver_localizacion(imagen, gt, centro, titulo='', ruta=None):
    """Imagen con el contorno del disco del GT (verde), el centro real (+ verde),
    el centro predicho (x roja) y la ROI recortada (recuadro amarillo)."""
    disco, _ = mascaras_gt(gt)
    _, (f0, c0, f1, c1) = recortar_roi(imagen, centro)
    real = centro_gt(gt)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(imagen)
    ax.contour(disco, levels=[0.5], colors='lime', linewidths=1)
    ax.plot(real[1], real[0], '+', color='lime', ms=14, mew=2)
    ax.plot(centro[1], centro[0], 'x', color='red', ms=14, mew=2)
    ax.add_patch(plt.Rectangle((c0, f0), c1 - c0, f1 - f0, fill=False, ec='yellow', lw=1.5))
    ax.set_title(titulo)
    ax.axis('off')
    _mostrar_o_guardar(fig, ruta)


def ver_segmentacion(imagen, disco_r, copa_r, disco_p, copa_p, caja=None, titulo='', ruta=None):
    """Contornos reales (verde) y predichos (rojo) de disco y copa, ampliados a la ROI."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(imagen)
    for m, c, est in ((disco_r, 'lime', '-'), (copa_r, 'lime', '--'),
                      (disco_p, 'red', '-'), (copa_p, 'red', '--')):
        if m.any():
            ax.contour(m, levels=[0.5], colors=c, linestyles=est, linewidths=1.2)
    if caja is not None:
        f0, c0, f1, c1 = caja
        ax.set_xlim(c0, c1)
        ax.set_ylim(f1, f0)
    ax.set_title(titulo)
    ax.axis('off')
    _mostrar_o_guardar(fig, ruta)


def ver_mapas(imagen, mapas, titulos, ruta=None):
    """Varias imágenes/mapas en fila (p. ej. los mapas intermedios de la localización)."""
    fig, axs = plt.subplots(1, len(mapas) + 1, figsize=(4 * (len(mapas) + 1), 4))
    axs[0].imshow(imagen)
    axs[0].set_title('Imagen')
    for ax, m, t in zip(axs[1:], mapas, titulos):
        ax.imshow(m, cmap='gray')
        ax.set_title(t)
    for ax in axs:
        ax.axis('off')
    _mostrar_o_guardar(fig, ruta)


def _mostrar_o_guardar(fig, ruta):
    fig.tight_layout()
    if ruta:
        os.makedirs(os.path.dirname(ruta) or '.', exist_ok=True)
        fig.savefig(ruta, dpi=110)
        plt.close(fig)
    elif matplotlib.get_backend().lower() != 'agg':
        plt.show()
    else:
        plt.close(fig)
