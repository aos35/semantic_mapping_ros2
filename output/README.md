# output

Aquí guardan sus resultados `run.sh`, `run_comparativa.sh` y `evaluate.sh`. La
carpeta se monta dentro del contenedor como `/home/developer/output`.

El repositorio incluye los resultados de las **ejecuciones finales** sobre Keble
College 02, que son los que recoge la memoria. Los mapas `.ply` no se suben,
porque ocupan cientos de MB (están en `.gitignore`). Para obtenerlos hay que
repetir la ejecución.

## Contenido

```
output/
├── segformer_completo/        ejecución con SegFormer   ┐
├── yolo_completo/             ejecución con YOLO11-seg  ├ bag completo al 5 % de velocidad
├── sam3_completo/             ejecución con SAM 3       ┘ (RATE=0.05 ./run_comparativa.sh)
├── comparativa_completa/      comparación de los tres modelos
└── evaluacion_geometrica/     evaluación frente al TLS (bash evaluate.sh)
```

### `segformer_completo/`, `yolo_completo/`, `sam3_completo/`

Las tres ejecuciones reciben exactamente los mismos datos. Se hicieron al 5 %
de velocidad para que SAM 3, el más lento, pudiera procesar el mayor número
posible de imágenes.

| Fichero | Contenido |
|---|---|
| `stats.json` | Barridos integrados, número de voxels, % etiquetado, confianza media, tiempo del mapper y voxels por clase |
| `segmentation_stats.json` | Imágenes segmentadas, lotes, tiempo total y velocidad (img/s) |
| `trajectory.csv` | Trayectoria de rko_lio (`t, x, y, z`, sistema `odom`) |

Resumen:

| | SegFormer | YOLO11-seg | SAM 3 |
|---|---|---|---|
| Barridos integrados | 3 003 | 3 001 | 1 976 |
| Voxels | 3,01 M | 3,03 M | 2,51 M |
| Etiquetado | 100 % | 0,7 % | 96,2 % |
| Confianza media | 95,5 % | 97,5 % | 98,4 % |
| Imágenes segmentadas | 5 998 | 5 987 | 3 241 |
| Velocidad | 8,9 img/s | 8,5 img/s | 0,54 img/s |

### `comparativa_completa/`

Generado con `tools/comparar_mapas.py` a partir de las tres carpetas anteriores.

| Fichero | Contenido |
|---|---|
| `comparativa_mapas.png` / `.pdf` | Vista en planta de los tres mapas semánticos, coloreados por clase |
| `comparativa_metricas.csv` | Tabla con las métricas de cada modelo |

### `evaluacion_geometrica/`

Generado con `evaluate.sh`, que compara cada mapa con el modelo del escáner
láser terrestre (TLS) de Keble College que proporciona el OSD.

```
evaluacion_geometrica/
├── alignment/
│   ├── alignment_gt.png       trayectoria de rko_lio alineada con la referencia oficial
│   └── alignment_hba.png      ídem con la trayectoria HBA
└── <modelo>/
    ├── evaluacion_<modelo>_roi/   solo la región del patio (la que usa la memoria)
    └── evaluacion_<modelo>_tls/   frente al TLS completo
```

En cada carpeta de evaluación:

| Fichero | Contenido |
|---|---|
| `map_metrics.json` | Precisión y completitud (media, mediana, RMSE y percentil 95), *precision*, *recall* y F-score a 10, 20 y 30 cm, y la transformación aplicada al mapa con su ATE |
| `map_metrics.csv` | *Precision*, *recall* y F-score por umbral |
| `map_error.png` | Planta del mapa coloreada según su distancia al TLS (solo en `_roi`) |
| `completeness_error.png` | Planta del TLS coloreada según su distancia al mapa |

Resultados en la región del patio:

| | SegFormer | YOLO11-seg | SAM 3 |
|---|---|---|---|
| Precisión, mediana | 22,7 cm | 22,8 cm | 20,3 cm |
| Completitud, mediana | 8,6 cm | 8,6 cm | 8,8 cm |
| *Recall* a 30 cm | 78,7 % | 78,8 % | 77,7 % |
| F-score a 30 cm | 69,4 % | 69,2 % | 71,7 % |

La geometría es casi la misma en los tres modelos, porque sale del mismo
LiDAR. La precisión algo mejor de SAM 3 se debe a que integra menos barridos,
no a que segmente mejor.

`evaluate.sh` también genera `ate_gt.json` (error de la trayectoria frente a la
referencia oficial) y `map_error.ply`, que no se incluyen en el repositorio.

## Ejecuciones nuevas

`./run.sh` escribe directamente en `output/` y sobrescribe la ejecución
anterior. Para conservar varias, usa una subcarpeta distinta en cada una:

```bash
./run.sh output_dir:=/home/developer/output/mi_prueba     # → output/mi_prueba/
```

`run_comparativa.sh` crea siempre una carpeta nueva `output/comparativa_<fecha>/`.
