"""Programa principal: ejecuta cada paso, guarda resultados y los evalúa.

Uso (por defecto sobre el conjunto de desarrollo; el test solo con --conjunto test):

  python main.py crear-test                         fija test_ids.json (una sola vez)
  python main.py parametros                         mide el tamaño de los discos en el GT
  python main.py localizar --metodo base            -> resultados/localizacion_base.csv
  python main.py evaluar-loc --metodo base          tabla de la localización
  python main.py ver-loc --metodo base --peores 5   guarda las peores localizaciones
  python main.py mapas --id <id>                    mapas intermedios de la localización
  python main.py segmentar --seg base --roi gt      -> resultados/segmentacion_base_gt/
  python main.py evaluar-seg --seg base --roi gt    tablas de disco, copa y CDR

--roi: 'gt' (ROI perfecta, centro del GT) o un método de localización ya ejecutado.
--seg: un método de segmentar() o 'gt' (máscaras del GT: comprueba la cadena, Dice = 1).
"""

import argparse
import csv
import os

import numpy as np
from skimage import io

import datos
import evaluacion as ev
import localizacion as loc
import visualizar as vis
from cdr import calcular_cdr
from segmentacion import segmentar, a_imagen_completa

RESULTADOS = 'resultados'


def elegir_conjunto(nombre):
    entradas = datos.cargar_dataset()
    if nombre == 'todo':
        return entradas
    desarrollo, test = datos.dividir(entradas)
    return test if nombre == 'test' else desarrollo


def ruta_loc(metodo):
    return os.path.join(RESULTADOS, f'localizacion_{metodo}.csv')


def leer_centros(metodo):
    with open(ruta_loc(metodo)) as f:
        return {r['id']: (int(r['fila']), int(r['col'])) for r in csv.DictReader(f)}


def cmd_localizar(a, entradas):
    os.makedirs(RESULTADOS, exist_ok=True)
    previos = leer_centros(a.metodo) if os.path.exists(ruta_loc(a.metodo)) else {}
    for i, e in enumerate(entradas, 1):
        previos[e['id']] = loc.localizar(datos.leer_imagen(e), a.metodo)
        print(f'  [{i}/{len(entradas)}] {e["id"]}: {previos[e["id"]]}')
    with open(ruta_loc(a.metodo), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'fila', 'col'])
        for id_, (fila, col) in sorted(previos.items()):
            w.writerow([id_, fila, col])
    print('Guardado en', ruta_loc(a.metodo))


def cmd_evaluar_loc(a, entradas):
    tabla, filas = ev.evaluar_localizacion(ruta_loc(a.metodo), entradas)
    ev.imprimir_tabla(tabla, f'Localización "{a.metodo}" ({a.conjunto})')
    ev.guardar_tabla(tabla, os.path.join(RESULTADOS, f'tabla_loc_{a.metodo}_{a.conjunto}.csv'))
    ev.guardar_tabla(filas, os.path.join(RESULTADOS, f'detalle_loc_{a.metodo}_{a.conjunto}.csv'))


def cmd_ver_loc(a, entradas):
    _, filas = ev.evaluar_localizacion(ruta_loc(a.metodo), entradas)
    centros = leer_centros(a.metodo)
    por_id = {e['id']: e for e in entradas}
    peores = sorted(filas, key=lambda f: -f['distancia_px'])[:a.peores]
    for f in peores:
        e = por_id[f['id']]
        ruta = os.path.join(RESULTADOS, f'ver_loc_{a.metodo}', f'{e["id"]}.png')
        vis.ver_localizacion(datos.leer_imagen(e), datos.leer_gt(e), centros[e['id']],
                             f'{e["id"]}: {f["distancia_px"]:.0f} px', ruta)
        print('Guardado', ruta)


def cmd_mapas(a, entradas):
    e = next(x for x in datos.cargar_dataset() if x['id'] == a.id)
    img, _ = loc._reducir(datos.leer_imagen(e))
    brillo, fov = loc.mapa_brillo(img)
    vasos = loc.mapa_vasos(img, fov)
    vis.ver_mapas(img, [brillo, vasos, brillo * vasos, loc.mapa_contraste(img, fov)],
                  ['Brillo (base)', 'Densidad de vasos', 'Brillo × vasos (vasos)',
                   'Brillo / fondo (contraste)'],
                  os.path.join(RESULTADOS, f'mapas_{a.id}.png'))


def cmd_segmentar(a, entradas):
    carpeta = os.path.join(RESULTADOS, f'segmentacion_{a.seg}_{a.roi}')
    os.makedirs(carpeta, exist_ok=True)
    centros = None if a.roi == 'gt' else leer_centros(a.roi)
    cdrs = []
    for i, e in enumerate(entradas, 1):
        img, gt = datos.leer_imagen(e), datos.leer_gt(e)
        centro = datos.centro_gt(gt) if a.roi == 'gt' else centros[e['id']]
        roi, caja = loc.recortar_roi(img, centro)
        if a.seg == 'gt':
            disco_gt, copa_gt = datos.mascaras_gt(gt)
            f0, c0, f1, c1 = caja
            disco_roi, copa_roi = disco_gt[f0:f1, c0:c1], copa_gt[f0:f1, c0:c1]
        else:
            disco_roi, copa_roi = segmentar(roi, a.seg)
        disco = a_imagen_completa(disco_roi, caja, img.shape)
        copa = a_imagen_completa(copa_roi, caja, img.shape)
        io.imsave(os.path.join(carpeta, f'{e["id"]}_disco.png'), (disco * 255).astype(np.uint8),
                  check_contrast=False)
        io.imsave(os.path.join(carpeta, f'{e["id"]}_copa.png'), (copa * 255).astype(np.uint8),
                  check_contrast=False)
        cdrs.append((e['id'], calcular_cdr(disco, copa)))
        print(f'  [{i}/{len(entradas)}] {e["id"]}: CDR {cdrs[-1][1]:.3f}')
    with open(os.path.join(carpeta, 'cdr.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'cdr'])
        w.writerows(cdrs)
    print('Guardado en', carpeta)


def cmd_evaluar_seg(a, entradas):
    carpeta = os.path.join(RESULTADOS, f'segmentacion_{a.seg}_{a.roi}')
    tabla, filas, extra = ev.evaluar_segmentacion(carpeta, entradas)
    ev.imprimir_tabla(tabla, f'Segmentación "{a.seg}" con ROI "{a.roi}" ({a.conjunto})')
    print('  ' + '   '.join(f'{k}: {v:.3f}' for k, v in extra.items()))
    nombre = f'{a.seg}_{a.roi}_{a.conjunto}'
    ev.guardar_tabla(tabla, os.path.join(RESULTADOS, f'tabla_seg_{nombre}.csv'))
    ev.guardar_tabla(filas, os.path.join(RESULTADOS, f'detalle_seg_{nombre}.csv'))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('orden', choices=['crear-test', 'parametros', 'localizar', 'evaluar-loc',
                                     'ver-loc', 'mapas', 'segmentar', 'evaluar-seg'])
    p.add_argument('--conjunto', default='desarrollo', choices=['desarrollo', 'test', 'todo'])
    p.add_argument('--metodo', default='base', help='método de localización')
    p.add_argument('--seg', default='base', help="método de segmentación o 'gt'")
    p.add_argument('--roi', default='gt', help="'gt' o un método de localización")
    p.add_argument('--peores', type=int, default=5)
    p.add_argument('--id', help='id de una imagen (para mapas)')
    a = p.parse_args()

    if a.orden == 'crear-test':
        ids = datos.crear_test(datos.cargar_dataset())
        print(f'Test con {len(ids)} imágenes guardado en {datos.ARCHIVO_TEST}')
        return
    if a.orden == 'parametros':
        desarrollo, _ = datos.dividir(datos.cargar_dataset())
        print(loc.estimar_parametros(desarrollo))
        return

    entradas = elegir_conjunto(a.conjunto)
    {'localizar': cmd_localizar, 'evaluar-loc': cmd_evaluar_loc, 'ver-loc': cmd_ver_loc,
     'mapas': cmd_mapas, 'segmentar': cmd_segmentar,
     'evaluar-seg': cmd_evaluar_seg}[a.orden](a, entradas)


if __name__ == '__main__':
    main()
