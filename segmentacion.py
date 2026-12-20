"""Objetivo 2: segmentación de disco y copa dentro de la ROI (Persona B).

Plantilla preparada por A con la interfaz del CONTRATO. B implementa segmentar().
Mientras tanto, main.py puede usar el GT como "segmentación perfecta" (--seg gt)
para probar el resto de la cadena.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology
from skimage.measure import regionprops


def segmentar(roi, metodo='base'):
    """Segmenta disco y copa en una ROI RGB float [0, 1].

    Devuelve (disco, copa): máscaras booleanas DEL TAMAÑO DE LA ROI.
    El disco incluye la copa.
    """
    if metodo not in ('base', 'elipse'):
        raise ValueError(f'Método de segmentación desconocido: {metodo}')
    roi = np.asarray(roi)
    if roi.ndim != 3 or roi.shape[2] != 3:
        raise ValueError('roi debe ser una imagen RGB con forma (alto, ancho, 3)')
    if roi.shape[0] == 0 or roi.shape[1] == 0:
        raise ValueError('roi no puede estar vacía')

    alto, ancho = roi.shape[:2]
    lado = min(alto, ancho)
    gris = roi.mean(axis=2)
    sigma = max(1.0, lado * 0.012)
    gris_suave = ndi.gaussian_filter(gris, sigma=sigma)

    # El disco destaca como una zona amplia y relativamente brillante.
    # Otsu separa este nivel del fondo retiniano; las operaciones morfológicas
    # eliminan ruido y cierran pequeños huecos dentro del disco.
    nivel = filters.threshold_otsu(gris_suave)
    disco = gris_suave >= nivel
    disco = morphology.closing(
        disco, footprint=morphology.disk(max(1, round(lado * 0.018)))
    )
    disco = _eliminar_objetos_pequenos(disco, max(16, round(lado * lado * 0.002)))
    disco = ndi.binary_fill_holes(disco)
    disco = _componente_cercana(disco, (alto / 2.0, ancho / 2.0))

    # Si Otsu produce una región demasiado pequeña o incoherente, se usa un
    # umbral percentil y se conserva solo el área central más brillante.
    filas, cols = np.nonzero(disco)
    if len(filas) == 0:
        disco = gris_suave >= np.percentile(gris_suave, 68)
        disco = morphology.closing(
            disco, footprint=morphology.disk(max(1, round(lado * 0.018)))
        )
        disco = ndi.binary_fill_holes(disco)
        disco = _componente_cercana(disco, (alto / 2.0, ancho / 2.0))

    filas, cols = np.nonzero(disco)
    if len(filas) == 0:
        yy, xx = np.ogrid[:alto, :ancho]
        disco = ((yy - alto / 2.0) / (lado * 0.42)) ** 2 + (
            (xx - ancho / 2.0) / (lado * 0.42)
        ) ** 2 <= 1

    disco = morphology.closing(
        disco, footprint=morphology.disk(max(1, round(lado * 0.012)))
    )
    disco = ndi.binary_fill_holes(disco)

    # En estas retinografías la copa es más roja y brillante que el anillo
    # neuroretiniano. Se separa dentro del disco usando el canal rojo,
    # suavizado a la escala de la ROI, y se conserva la región central.
    rojo_suave = ndi.gaussian_filter(roi[..., 0], sigma=sigma)
    valores_copa = rojo_suave[disco]
    if len(valores_copa) > 0:
        # El percentil 68 conserva aproximadamente la zona central roja más
        # intensa y evita que Otsu incluya gran parte del anillo como copa.
        nivel_copa = float(np.percentile(valores_copa, 68))
        copa = disco & (rojo_suave >= nivel_copa)
    else:
        copa = np.zeros_like(disco, dtype=bool)

    copa = morphology.closing(
        copa, footprint=morphology.disk(max(1, round(lado * 0.012)))
    )
    copa = _eliminar_objetos_pequenos(copa, max(9, round(lado * lado * 0.0008)))
    copa = ndi.binary_fill_holes(copa)
    copa = _componente_cercana(copa, (alto / 2.0, ancho / 2.0))
    copa &= disco

    if not copa.any():
        yy, xx = np.ogrid[:alto, :ancho]
        copa = disco & (((yy - alto / 2.0) / (lado * 0.22)) ** 2 + (
            (xx - ancho / 2.0) / (lado * 0.22)
        ) ** 2 <= 1)

    disco = disco.astype(bool)
    copa = copa.astype(bool)

    if metodo == 'elipse':
        disco_elipse = _ajustar_elipse(disco)
        copa_elipse = _ajustar_elipse(copa)
        if copa_elipse is not None:
            copa = copa_elipse & disco_elipse
        else:
            copa = _ajustar_elipse(disco, factor=0.45)
        disco = disco_elipse if disco_elipse is not None else disco

    return disco, copa


def _ajustar_elipse(mascara, factor=1.0):
    """Ajusta una elipse por PCA a la componente principal de una máscara."""
    mascara = mascara.astype(bool)
    etiquetas = ndi.label(mascara)[0]
    propiedades = regionprops(etiquetas)
    if not propiedades:
        return None

    componente = max(propiedades, key=lambda p: p.area)
    filas, cols = np.nonzero(etiquetas == componente.label)
    if len(filas) < 3:
        return None

    centro = np.array([filas.mean(), cols.mean()])
    coordenadas = np.column_stack((filas, cols)) - centro
    covarianza = np.cov(coordenadas, rowvar=False)
    autovalores, autovectores = np.linalg.eigh(covarianza)
    indices = np.argsort(autovalores)[::-1]
    autovalores = autovalores[indices]
    autovectores = autovectores[:, indices]
    semieje_mayor = 2.0 * np.sqrt(max(autovalores[0], 1e-9)) * factor
    semieje_menor = 2.0 * np.sqrt(max(autovalores[1], 1e-9)) * factor

    yy, xx = np.ogrid[:mascara.shape[0], :mascara.shape[1]]
    dy = np.broadcast_to(yy - centro[0], mascara.shape)
    dx = np.broadcast_to(xx - centro[1], mascara.shape)
    coordenadas_grid = np.stack((dy, dx), axis=-1)
    eje_mayor = coordenadas_grid @ autovectores[:, 0]
    eje_menor = coordenadas_grid @ autovectores[:, 1]
    elipse = (
        (eje_mayor / semieje_mayor) ** 2
        + (eje_menor / semieje_menor) ** 2
        <= 1
    )
    return elipse


def _eliminar_objetos_pequenos(mascara, area_minima):
    """Mantiene en la máscara únicamente componentes con área suficiente."""
    mascara = mascara.astype(bool)
    etiquetas, n = ndi.label(mascara)
    if n == 0:
        return np.zeros_like(mascara, dtype=bool)

    tamanos = np.bincount(etiquetas.ravel())
    conservar = tamanos >= area_minima
    conservar[0] = False
    return conservar[etiquetas]


def _componente_cercana(mascara, centro):
    """Devuelve la componente más grande cercana al centro de la ROI."""
    mascara = mascara.astype(bool)
    alto, ancho = mascara.shape
    etiquetas, n = ndi.label(mascara)
    if n == 0:
        return np.zeros_like(mascara, dtype=bool)

    mejor = None
    mejor_puntuacion = None
    fila_centro, col_centro = centro
    for i in range(1, n + 1):
        componente = etiquetas == i
        filas, cols = np.nonzero(componente)
        area = len(filas)
        distancia = np.sqrt(
            (filas.mean() - fila_centro) ** 2
            + (cols.mean() - col_centro) ** 2
        )
        lado = max(alto, ancho)
        puntuacion = area / (1.0 + distancia / (0.25 * lado))
        if mejor_puntuacion is None or puntuacion > mejor_puntuacion:
            mejor_puntuacion = puntuacion
            mejor = componente
    return mejor


def a_imagen_completa(mascara_roi, caja, forma_imagen):
    """Coloca una máscara de la ROI en una máscara del tamaño de la imagen."""
    f0, c0, f1, c1 = caja
    completa = np.zeros(forma_imagen[:2], dtype=bool)
    completa[f0:f1, c0:c1] = mascara_roi
    return completa
