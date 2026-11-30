# semantic_mapping_ros2

Mapa semántico 3D de entornos urbanos a partir de LiDAR + cámaras del
**Oxford Spires Dataset**, sobre **ROS 2 Jazzy** y la odometría LiDAR-inercial
**rko_lio**.
Robótica Inteligente — Práctica II, Opción 4 (Universidad de Alicante, 2026/27).

## Pipeline

```
 ros2 bag play ──/hesai/pandar────────────┬──────────────► rko_lio ──TF odom→pandar──┐
   (--clock)   ──/alphasense_driver_ros/imu┘                                          │
               ──/alphasense_driver_ros/cam{0,1,2}/…/compressed                       │
                        │                       │                                     ▼
                        ▼                       ▼                              semantic_mapper
              segmentation_node ──labels──► cloud_projector ──/semantic_mapping/cloud──►  (voxels + votos)
              (SegFormer / YOLO / SAM 3)             (LiDAR → píxel)                         │
                                                                     /semantic_mapping/map, *.ply
```

| Nodo | Qué hace |
|---|---|
| `segmentation_node` | Segmenta las 3 cámaras (SegFormer-Cityscapes, YOLO11-seg o SAM 3) y publica `/semantic_mapping/camX/labels` (mono8) y `labels_viz`. |
| `cloud_projector` | Transforma cada scan al frame de cada cámara con `T_cam_lidar`, proyecta con la K y el modelo ojo de pez equidistante y asigna a cada punto color y etiqueta. Si un punto lo ven dos cámaras, se queda con la de menor ángulo al eje óptico. |
| `semantic_mapper` | Lleva cada nube etiquetada al frame `odom` con la pose de rko_lio y la fusiona en un mapa voxelizado (0,15 m) con votación por clase (equivale a la actualización bayesiana con un modelo de sensor simétrico). Descarta cielo y personas. Servicio `~/save`. |

Clases: las 19 de Cityscapes (calzada, acera, edificio, vegetación, señal, coche…).

## Ejecución (un único comando)

Requisitos: Docker con soporte GPU NVIDIA (`nvidia-container-toolkit` o Docker Desktop + WSL2).

```bash
# El bag debe estar en ../1710255615_2024-03-12-15-00-16 o indicarse con BAG_DIR
./run.sh                      # mapa semántico completo (SegFormer)
./run.sh mode:=color          # paso 1: nube coloreada con el píxel
./run.sh backend:=yolo        # segmentación con YOLO11-seg
./run.sh rate:=0.5 rviz:=false
```

La primera vez se construye la imagen base de la asignatura (`docker/Dockerfile.base`,
copia literal del Dockerfile del curso) y encima la del proyecto (`docker/Dockerfile`:
PyTorch CUDA, transformers, ultralytics y pesos de los modelos).

Al terminar el bag el sistema se cierra solo y deja en `./output`:

| Fichero | Contenido |
|---|---|
| `semantic_map.ply` | Mapa coloreado por clase (+ campos `label`, `confidence`) |
| `rgb_map.ply` | Mismo mapa con el color real de las imágenes |
| `trajectory.csv` | Trayectoria de rko_lio |
| `stats.json` | Voxels por clase, % etiquetado, confianza media, tiempos |

## Experimento con SAM 3

Mantén el repositorio y el rosbag como carpetas hermanas dentro de `~/ros2_ws`.
El lanzador monta en modo de solo lectura la caché de SAM 3 de la prueba 2D
(`~/ros2_ws/.cache_sam3`; cambia la ruta con `SAM3_CACHE_DIR` si hace falta).
Para SAM 3 se construye una imagen con Transformers 5.0 y PyTorch CUDA 12.8.

```bash
bash run.sh backend:=sam3 rviz:=false start_delay:=45 duration:=30 \
    output_dir:=/home/developer/output/sam3_prueba
```

`duration` indica los segundos de la grabación que se reproducen. Omítelo para
el rosbag completo. En la comparativa utiliza la misma grabación y la misma
velocidad para los tres modelos. Guarda cada ejecución en una carpeta de
salida distinta. `segmentation_stats.json` recoge el tiempo de procesamiento
del nodo, y `stats.json` recoge los datos del mapa.

Tras las tres ejecuciones, instala Matplotlib en tu entorno de Python y usa:

```bash
python tools/comparar_mapas.py --segformer output/segformer --yolo output/yolo \
    --sam3 output/sam3
```

Si dispones de la trayectoria de referencia de esa grabación, indica
`--gt /ruta/a/hba-tum.txt` para usar el marco de referencia de la figura
original. Las clases de SAM 3 y sus prompts se definen en `Sam3Segmenter.PROMPTS`.


## Evaluación geométrica del mapa

Se evalúa la geometría de los mapas reconstruidos frente al modelo de
referencia obtenido mediante escaneo láser terrestre (TLS) del Oxford
Spires Dataset, correspondiente a la secuencia `2024-03-12-keble-college-02`.

### Datos de referencia

Descargar del Oxford Spires Dataset:

- `gt-tum.txt`: trayectoria de referencia de Keble College 02.
- `merged-cloud-10cm-normals.pcd`: mapa TLS de Keble College.

Guardar ambos archivos en `../ground_truth/`, fuera del repositorio.
La ruta puede modificarse mediante la variable de entorno `GT_DIR`.

### Dependencias

La evaluación se realiza offline, sin necesidad de ejecutar ROS 2 ni
los modelos de segmentación.

```bash
conda create -n map_eval python=3.11 -y
conda activate map_eval
pip install numpy scipy matplotlib open3d
```

### Ejecución

Los mapas `semantic_map.ply` y sus correspondientes trayectorias
`trajectory.csv` deben estar disponibles en:

- `output/segformer_completo/`
- `output/yolo_completo/`
- `output/sam3_completo/`

Para reproducir la evaluación de los tres modelos:

```bash
bash evaluate.sh
```

Se aplica la calibración extrínseca base-LiDAR a la trayectoria de
referencia y se calcula la transformación rígida mediante Umeyama
para expresar los mapas en el sistema de coordenadas del TLS.

Mediante búsquedas de vecinos próximos (KD-tree) se calculan las
métricas Accuracy, Completeness, Precision, Recall y F-score para
umbrales de 10, 20 y 30 cm.

Se realizan dos evaluaciones: frente al TLS completo y dentro de
una región de interés (ROI) común a los tres modelos, delimitada
por X = [-105, 5], Y = [-95, 25] y Z = [-15, 40] metros.

Los resultados se guardan en `output/evaluacion_geometrica/`:

| Fichero | Contenido |
|---|---|
| `ate_gt.json` | Evaluación de trayectoria frente al GT corregido |
| `map_metrics.json` | Métricas geométricas y transformación aplicada |
| `map_metrics.csv` | Precision, Recall y F-score por umbral |
| `map_error.png` | Distribución espacial del error de precisión |
| `completeness_error.png` | Distribución espacial del error de completitud |
| `map_error.ply` | Nube de puntos coloreada según el error geométrico |

Los archivos PLY generados no se incluyen en el repositorio debido
a su tamaño.


## Utilidades sin ROS

```bash
# Validar la calibración / figuras para la memoria
python3 tools/project_frame.py --bag ../1710255615_2024-03-12-15-00-16 \
    --calib semantic_mapping_bringup/config/calibration --scan 600 --color depth --out proj.jpg
# Tests de proyección y del mapa voxelizado
python3 -m pytest semantic_mapping/test
```

## Notas sobre los datos

* El bag no contiene `/tf`: los extrínsecos IMU-LiDAR para rko_lio vienen de la
  configuración oficial de rko_lio para Oxford Spires (`config/rko_lio_oxford_spires.yaml`)
  y los LiDAR-cámara de `config/calibration/cam-lidar-imu.yaml` (DiffCal).
* El frame del Hesai (`pandar`) está girado 180° en z respecto al vehículo:
  lo que está delante es −x del LiDAR.
* Cámaras: 1440×1080, ojo de pez equidistante (Kalibr), 20 Hz. LiDAR: 10 Hz.

## Estructura

```
semantic_mapping/            nodos y lógica (projection.py y voxel_map.py no dependen de ROS)
semantic_mapping_bringup/    launch, params.yaml, calibración, config rko_lio, RViz
docker/                      Dockerfile.base (curso), Dockerfile (proyecto), entrypoint
tools/                       herramientas offline
docs/memoria/                LaTeX de la memoria
output/evaluacion_geometrica/ resultados y figuras de evaluación geométrica
evaluate.sh                   lanzador de la evaluación geométrica offline

```
