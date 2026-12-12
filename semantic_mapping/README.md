# semantic_mapping

Paquete ROS 2 (`ament_python`) con los tres nodos del sistema y la lógica que
usan. La proyección, el mapa voxelizado y las etiquetas están en módulos sin
dependencias de ROS, para poder probarlos aislados.

## Nodos

### `segmentation_node`

Segmenta las imágenes de las tres cámaras en la GPU y publica un mapa de
etiquetas por cámara.

- **Suscribe:** `/alphasense_driver_ros/camX/debayered/image/compressed` (20 Hz)
- **Publica:** `/semantic_mapping/camX/labels` (`Image` mono8, un id de clase por
  píxel, 255 = sin etiqueta) y `/semantic_mapping/camX/labels_viz` (bgr8, para RViz)

Funcionamiento:

- Decodifica cada JPEG directamente a media resolución (720×540).
- Segmenta como máximo 10 imágenes por segundo y cámara (`max_rate_hz`). Es la
  frecuencia del LiDAR, y cada barrido solo necesita una etiqueta por cámara.
- Junta las imágenes pendientes de las tres cámaras en un único lote de GPU (FP16).
- Publica las etiquetas con el mismo *timestamp* que la imagen original, para que
  el proyector las asocie sin ambigüedad.
- Al cerrarse escribe `segmentation_stats.json`.

Modelos (`backend`):

| `backend` | Modelo | Clases |
|---|---|---|
| `segformer` (defecto) | `nvidia/segformer-b2-finetuned-cityscapes-1024-1024` | Las 19 de Cityscapes, en todos los píxeles |
| `yolo` | `yolo11m-seg.pt` (COCO) | Solo objetos: persona, coche, camión, autobús, tren, moto, bici, semáforo, señal de stop. El resto queda sin etiqueta |
| `sam3` | `facebook/sam3` (acceso restringido) | 10 conceptos de texto (`Sam3Segmenter.PROMPTS`), umbral 0,5. Lo que no supera el umbral queda sin etiqueta |

### `cloud_projector`

Proyecta cada barrido del LiDAR sobre las cámaras y asigna a cada punto un
color y una clase.

- **Suscribe:** `/hesai/pandar` (10 Hz), las imágenes comprimidas y `/semantic_mapping/camX/labels`
- **Publica:** `/semantic_mapping/cloud` (`PointCloud2` con campos `x, y, z, rgb, label`, en el sistema del LiDAR)

Funcionamiento:

1. Transforma los puntos a cada cámara con `T_cam_lidar` (calibración DiffCal del OSD).
2. Proyecta con el modelo ojo de pez equidistante de Kalibr. Un punto es válido
   si está delante de la cámara (z > 0,5 m), a menos de 85° del eje óptico y
   dentro de la imagen.
3. Si varias cámaras ven el punto, se queda con la de menor ángulo al eje
   óptico, porque ahí la distorsión es menor.
4. Descarta los puntos que no ve ninguna cámara y los que están a más de 60 m.

Para sincronizar, asocia cada barrido con la imagen y la etiqueta más cercanas
en tiempo (como máximo 80 ms de diferencia). Los barridos esperan en una cola
hasta que llegan las etiquetas, como mucho 0,8 s. Con `use_labels:=false`
(modo color) no espera a la segmentación.

### `semantic_mapper`

Integra las nubes etiquetadas en un mapa global de voxels.

- **Suscribe:** `/semantic_mapping/cloud` y la TF `odom → pandar` de rko_lio
- **Publica:** `/semantic_mapping/map` (`PointCloud2`, cada 3 s)
- **Servicio:** `~/save` (`std_srvs/Trigger`) guarda el mapa en cualquier momento.
  Al cerrarse lo guarda automáticamente.

Funcionamiento:

- Lleva cada nube al sistema `odom` con la pose de rko_lio en el instante del barrido.
- Cada voxel de 15 cm acumula el color medio y un histograma de votos por clase.
  La clase final es la más votada, que equivale a la estimación bayesiana MAP
  con un modelo de sensor simétrico. La confianza es la fracción de votos de
  esa clase.
- Descarta cielo (no puede tener retornos del LiDAR), personas y ciclistas
  (son dinámicos y dejarían rastros).
- Al exportar, solo guarda los voxels con al menos 2 observaciones.

Salida en `output_dir`: `semantic_map.ply`, `rgb_map.ply`, `trajectory.csv` y `stats.json`.

## Parámetros

Los valores usados están en
[`../semantic_mapping_bringup/config/params.yaml`](../semantic_mapping_bringup/config/params.yaml).
Los más relevantes:

| Nodo | Parámetro | Valor | Significado |
|---|---|---|---|
| segmentation_node | `backend` | `segformer` | Modelo de segmentación |
| segmentation_node | `max_rate_hz` | 10 | Imágenes por segundo y cámara que se segmentan |
| segmentation_node | `decode_reduce` | 2 | Factor de reducción al decodificar el JPEG |
| cloud_projector | `max_time_diff` | 0,08 s | Diferencia máxima entre barrido e imagen |
| cloud_projector | `label_wait` | 0,8 s | Espera máxima a las etiquetas |
| cloud_projector | `max_range` | 60 m | Alcance máximo de los puntos |
| cloud_projector | `drop_unseen` | true | Descartar los puntos que no ve ninguna cámara |
| semantic_mapper | `voxel_size` | 0,15 m | Tamaño del voxel |
| semantic_mapper | `exclude_labels` | [10, 11, 12] | Clases descartadas: cielo, persona, ciclista |
| semantic_mapper | `min_hits` | 2 | Observaciones mínimas para exportar un voxel |

## Módulos

| Fichero | Contenido | ¿Usa ROS? |
|---|---|---|
| `projection.py` | Modelo de cámara ojo de pez, carga de la calibración y fusión entre cámaras | No |
| `voxel_map.py` | Mapa voxelizado con votos por clase y exportación a PLY | No |
| `labels.py` | Las 19 clases de Cityscapes, su paleta y la conversión desde COCO | No |
| `segmenters.py` | Los tres modelos de segmentación (`SegFormerSegmenter`, `YoloSegmenter`, `Sam3Segmenter`) | No |
| `ros_utils.py` | Conversión entre mensajes ROS 2 y arrays de NumPy, sin `cv_bridge` | Sí |
| `*_node.py` | Los tres nodos | Sí |

## Tests

```bash
python3 -m pytest semantic_mapping/test
```

Hay 7 tests:

- La proyección coincide con `cv2.fisheye.projectPoints` (error menor de 10⁻³ píxeles).
- La calibración real se carga, con el giro de 180° del LiDAR.
- La fusión entre cámaras se queda con la cámara más centrada.
- Cada voxel elige la clase más votada.
- El mapa crece correctamente.
