"""Objetivo 3: cálculo del CDR (Persona B).

Versión base ya hecha por A, porque la evaluación necesita el CDR del GT. B puede
mejorarla (por ejemplo, quedarse solo con la componente principal de cada máscara
o ajustar una elipse) sin cambiar la firma.
"""

import numpy as np


def altura_vertical(mascara):
    """Número de filas que ocupa la máscara (0 si está vacía)."""
    filas = np.nonzero(mascara.any(axis=1))[0]
    return 0 if len(filas) == 0 else int(filas[-1] - filas[0] + 1)


def calcular_cdr(disco, copa):
    """CDR vertical = altura de la copa / altura del disco. NaN si no hay disco."""
    h_disco = altura_vertical(disco)
    if h_disco == 0:
        return float('nan')
    return altura_vertical(copa) / h_disco
