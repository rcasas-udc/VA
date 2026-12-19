"""Objetivo 1: localización del disco óptico y recorte de la ROI (Persona A)."""

import numpy as np
from scipy import ndimage as ndi
from skimage import morphology, transform

ANCHO_TRABAJO = 512     # la localización se hace sobre la imagen reducida a este ancho
RADIO_DISCO = 0.06      # radio aproximado del disco, como fracción del ancho (ajustar con el GT)
FRAC_ROI = 0.27         # lado de la ROI como fracción del ancho (ajustar con estimar_frac_roi)


def _reducir(imagen):
    escala = ANCHO_TRABAJO / imagen.shape[1]
    alto = round(imagen.shape[0] * escala)
    return transform.resize(imagen, (alto, ANCHO_TRABAJO), anti_aliasing=True), escala


def mascara_fov(imagen):
    """Campo de visión: la zona circular de retina, sin el fondo negro ni su borde."""
    fov = imagen[..., 0] > 0.1
    etiquetas, n = ndi.label(fov)
    if n > 1:
        tamanos = ndi.sum(fov, etiquetas, range(1, n + 1))
        fov = etiquetas == (np.argmax(tamanos) + 1)
    margen = max(1, round(0.02 * imagen.shape[1]))
    return ndi.binary_erosion(fov, iterations=margen)


def _normalizar(mapa, fov):
    v = mapa[fov]
    return np.where(fov, (mapa - v.min()) / (v.max() - v.min() + 1e-9), 0.0)


def mapa_brillo(img):
    """Brillo suavizado a escala del disco: los vasos y detalles pequeños desaparecen."""
    fov = mascara_fov(img)
    gris = img.mean(axis=2)
    sigma = RADIO_DISCO * img.shape[1] / 2
    return _normalizar(ndi.gaussian_filter(np.where(fov, gris, gris[fov].mean()), sigma), fov), fov


def mapa_vasos(img, fov):
    """Densidad de vasos: los vasos son oscuros y finos en el canal verde.

    El top-hat negro (cierre menos imagen) resalta estructuras oscuras más estrechas que
    el elemento estructurante; después se suaviza para obtener densidad local.
    """
    verde = img[..., 1]
    radio_vaso = max(2, round(0.012 * img.shape[1]))
    vasos = morphology.black_tophat(verde, morphology.disk(radio_vaso))
    vasos = np.where(fov, vasos, 0)
    sigma = RADIO_DISCO * img.shape[1]
    return _normalizar(ndi.gaussian_filter(vasos, sigma), fov)


def mapa_contraste(img, fov, k=4):
    """Brillo relativo al fondo local: brillo a escala del disco dividido entre el brillo a
    una escala k veces mayor. Una zona amplia iluminada de más se divide por sí misma y
    queda cerca de 1; el disco, pequeño y mucho más claro que su entorno, destaca."""
    gris = img.mean(axis=2)
    gris = np.where(fov, gris, gris[fov].mean())
    sigma = RADIO_DISCO * img.shape[1] / 2
    cociente = ndi.gaussian_filter(gris, sigma) / (ndi.gaussian_filter(gris, sigma * k) + 1e-3)
    return _normalizar(cociente, fov)


def localizar(imagen, metodo='base'):
    """Centro aproximado (fila, col) del disco óptico, en coordenadas de la imagen original.

    metodo:
      'base'  : máximo del brillo suavizado (el disco es la zona brillante más grande).
      'vasos' : brillo combinado con densidad de vasos (los vasos convergen en el disco),
                para no confundirse con reflejos o lesiones brillantes.
      'contraste': brillo dividido entre el fondo local, para no confundirse con zonas
                amplias iluminadas de más (los fallos observados del método base).
      'contraste_vasos': contraste combinado con densidad de vasos. El contraste evita los
                fallos por iluminación y los vasos reducen el desvío sistemático del
                centro hacia el lado pálido del disco.
    """
    img, escala = _reducir(imagen)
    brillo, fov = mapa_brillo(img)

    if metodo == 'base':
        puntuacion = brillo
    elif metodo == 'vasos':
        puntuacion = brillo * mapa_vasos(img, fov)
    elif metodo == 'contraste':
        puntuacion = mapa_contraste(img, fov)
    elif metodo == 'contraste_vasos':
        puntuacion = mapa_contraste(img, fov) * mapa_vasos(img, fov)
    else:
        raise ValueError(f'Método de localización desconocido: {metodo}')

    fila, col = np.unravel_index(np.argmax(puntuacion), puntuacion.shape)
    return int(round(fila / escala)), int(round(col / escala))


def estimar_parametros(entradas, margen=1.5):
    """Mide en el GT de `entradas` (¡solo desarrollo, nunca test!) el tamaño de los discos.

    Devuelve el radio medio del disco y la fracción de ROI que contiene el disco más
    grande con un margen para errores de localización. Sirve para fijar RADIO_DISCO y
    FRAC_ROI con datos en lugar de a ojo.
    """
    from datos import leer_gt, mascaras_gt
    radios, diametros = [], []
    for e in entradas:
        gt = leer_gt(e)
        disco, _ = mascaras_gt(gt)
        filas, cols = np.nonzero(disco)
        ancho = gt.shape[1]
        radios.append(np.sqrt(disco.sum() / np.pi) / ancho)
        diametros.append(max(np.ptp(filas), np.ptp(cols)) / ancho)
    return {'radio_disco_medio': float(np.mean(radios)),
            'diametro_max': float(np.max(diametros)),
            'frac_roi': float(np.max(diametros) * margen)}


def tam_roi(imagen, frac=None):
    return int(round((FRAC_ROI if frac is None else frac) * imagen.shape[1]))


def recortar_roi(imagen, centro, tam=None):
    """ROI cuadrada centrada en `centro`, desplazada si hace falta para no salir de la imagen.

    Devuelve (roi, caja) con caja = (fila_ini, col_ini, fila_fin, col_fin), fin exclusivo.
    """
    tam = tam_roi(imagen) if tam is None else tam
    alto, ancho = imagen.shape[:2]
    tam = min(tam, alto, ancho)
    f0 = int(np.clip(centro[0] - tam // 2, 0, alto - tam))
    c0 = int(np.clip(centro[1] - tam // 2, 0, ancho - tam))
    caja = (f0, c0, f0 + tam, c0 + tam)
    return imagen[f0:f0 + tam, c0:c0 + tam], caja
