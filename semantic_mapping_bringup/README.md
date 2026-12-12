# semantic_mapping_bringup

Paquete ROS 2 con lo necesario para lanzar el sistema completo: el *launch*,
los parámetros, la calibración del OSD, la configuración de rko_lio y la de RViz.
No contiene código de los nodos, que está en
[`semantic_mapping`](../semantic_mapping/README.md).

## Launch

```bash
ros2 launch semantic_mapping_bringup semantic_mapping.launch.py [argumentos]
```

Normalmente no se llama a mano: `run.sh` lo ejecuta dentro del contenedor y le
pasa los argumentos que reciba.

El *launch* arranca, en este orden:

1. **rko_lio** en modo *online*, con `config/rko_lio_oxford_spires.yaml`.
2. **segmentation_node** (solo en `mode:=semantic`), **cloud_projector** y **semantic_mapper**.
3. **RViz** con `rviz/semantic_mapping.rviz`.
4. Tras `start_delay` segundos, **`ros2 bag play --clock`**. Todos los nodos usan
   `use_sim_time`, así que trabajan con el tiempo de la grabación.

Cuando el bag termina, espera 5 s a que se vacíen las colas y cierra todo. Al
cerrarse, `semantic_mapper` guarda los resultados.

| Argumento | Por defecto | Significado |
|---|---|---|
| `mode` | `semantic` | `semantic`: mapa semántico. `color`: solo nube coloreada, sin segmentación |
| `backend` | `segformer` | `segformer`, `yolo` o `sam3` |
| `model` | (vacío) | Ruta o nombre del modelo; vacío usa el del backend |
| `rate` | `1.0` | Velocidad de reproducción del bag |
| `duration` | `-1.0` | Segundos del bag que se reproducen (-1: completo) |
| `start_delay` | `15.0` | Segundos de espera antes de reproducir el bag, mientras se carga el modelo (45 para SAM 3) |
| `rviz` | `true` | Abrir RViz |
| `shutdown_on_bag_end` | `true` | Cerrar todo al terminar el bag |
| `output_dir` | `/home/developer/output` | Carpeta de resultados dentro del contenedor (montada en `output/`) |
| `bag_path` | `/data/bag` | Ruta del bag dentro del contenedor (lo monta `docker-compose.yml`) |

rko_lio también declara argumentos llamados `mode` y `rviz`. Por eso se incluye
dentro de un `GroupAction` con ámbito propio: si no, los argumentos chocarían
con los nuestros.

## Configuración

| Fichero | Contenido |
|---|---|
| `config/params.yaml` | Parámetros de los tres nodos (explicados en `semantic_mapping/README.md`) |
| `config/rko_lio_oxford_spires.yaml` | Configuración oficial de rko_lio para el OSD: tópicos, extrínseca IMU→LiDAR y `base_frame: pandar` |
| `config/calibration/cam0.yaml`, `cam1.yaml`, `cam2.yaml` | Intrínsecos de las cámaras (Kalibr, modelo equidistante, 1440×1080) |
| `config/calibration/cam-lidar-imu.yaml` | Extrínsecos `T_cam_lidar` de cada cámara (DiffCal) |
| `config/calibration/imu.yaml` | Parámetros de ruido de la IMU |
| `rviz/semantic_mapping.rviz` | Mapa, barrido actual, odometría y un panel por cámara con su segmentación |

El bag no contiene `/tf`, así que todas las transformaciones entre sensores
salen de estos ficheros. El LiDAR (`pandar`) está girado 180° en z respecto al
vehículo: lo que está delante del vehículo es −x en el LiDAR.

Cámaras: `cam0` es la frontal, `cam1` la izquierda y `cam2` la derecha.
