"""Objetivo 2: segmentación de disco y copa dentro de la ROI (Persona B).

Plantilla preparada por A con la interfaz del CONTRATO. B implementa segmentar().
Mientras tanto, main.py puede usar el GT como "segmentación perfecta" (--seg gt)
para probar el resto de la cadena.
"""

import numpy as np


def segmentar(roi, metodo='base'):
    """Segmenta disco y copa en una ROI RGB float [0, 1].

    Devuelve (disco, copa): máscaras booleanas DEL TAMAÑO DE LA ROI.
    El disco incluye la copa.
    """
    raise NotImplementedError('segmentar() está pendiente (Persona B).')


def a_imagen_completa(mascara_roi, caja, forma_imagen):
    """Coloca una máscara de la ROI en una máscara del tamaño de la imagen."""
    f0, c0, f1, c1 = caja
    completa = np.zeros(forma_imagen[:2], dtype=bool)
    completa[f0:f1, c0:c1] = mascara_roi
    return completa
