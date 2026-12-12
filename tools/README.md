# tools

Scripts fuera de línea, sin ROS. Los lanzadores de la raíz los ejecutan dentro
del contenedor:

- `run_comparativa.sh` usa `eval_trajectory.py` y `comparar_mapas.py`.
- `evaluate.sh` usa `convert_gt_to_lidar.py`, `eval_trajectory.py` y
  `eval_map.py`, a través de `evaluar_mapas.sh`.

También se pueden lanzar a mano, desde la raíz del repositorio, para analizar
una ejecución concreta.

| Script | Para qué sirve | Dependencias |
|---|---|---|
| `project_frame.py` | Validar la calibración proyectando un barrido sobre las tres cámaras | numpy, opencv |
| `eval_trajectory.py` | Error de la odometría (ATE) frente a una trayectoria de referencia | numpy, matplotlib |
| `convert_gt_to_lidar.py` | Pasar la trayectoria oficial del OSD del sistema `base` al del LiDAR | numpy, scipy |
| `eval_map.py` | Precisión geométrica de un mapa frente al modelo TLS | numpy, scipy, matplotlib, open3d |
| `comparar_mapas.py` | Figura y tabla comparativa de los tres modelos | numpy, matplotlib |
| `evaluar_mapas.sh` | Parte de `evaluate.sh` que se ejecuta dentro del contenedor. No se lanza a mano | — |

Para lanzarlos a mano dentro del contenedor, con todas las dependencias ya instaladas:

```bash
MAPPING_BUILD_TARGET=eval MAPPING_IMAGE=ri-semantic-mapping-eval \
  SKIP_BUILD=1 docker compose run --rm --entrypoint bash semantic_mapping
cd ~/ros2_ws/src/semantic_mapping_ros2     # el repositorio (solo lectura)
python3 tools/eval_trajectory.py --est ~/output/segformer_completo/trajectory.csv --gt ...
```

Dentro del contenedor, `output/` está en `~/output`. Para usar ficheros de
`../ground_truth/`, añade `-v "$(realpath ../ground_truth)":/data/ground_truth:ro`
a `docker compose run`.

O en el equipo, si se prefiere: `pip install numpy scipy matplotlib opencv-python open3d`.

---

## `project_frame.py`: validar la calibración

Lee un barrido y las imágenes más cercanas directamente del bag (SQLite, sin
ROS) y dibuja los puntos proyectados sobre las cámaras izquierda, frontal y derecha.

```bash
python3 tools/project_frame.py --bag ../1710255615_2024-03-12-15-00-16 \
    --calib semantic_mapping_bringup/config/calibration \
    --scan 600 --color depth --out proyeccion.jpg
```

- `--color depth` colorea los puntos por distancia sobre la imagen. Si la
  calibración es correcta, los puntos siguen los bordes de paredes y suelo.
- `--color image` pinta cada punto con el color de su píxel sobre fondo negro.
- `--scan` indica el número de barrido (de 0 a 3006).

## `eval_trajectory.py`: error de la odometría

Empareja por *timestamp* (tolerancia de 50 ms) la trayectoria de rko_lio con la
de referencia, las alinea con Umeyama en SE(3), sin escala, y calcula el ATE:
RMSE, media, mediana, máximo, componentes horizontal y vertical, error al final
del recorrido y longitud recorrida.

```bash
python3 tools/eval_trajectory.py --est output/trajectory.csv \
    --gt ../ground_truth/hba-tum.txt --out output/ate.png > output/ate.json
```

Imprime las métricas en JSON y, con `--out`, guarda la figura de la trayectoria
alineada y del error a lo largo del recorrido.

El OSD da dos referencias para esta secuencia, las dos en formato TUM:

- `hba-tum.txt`: trayectoria optimizada por ajuste de haces LiDAR.
- `gt-tum.txt`: trayectoria de referencia oficial, registrada contra el modelo
  TLS. Está en el sistema `base`, así que antes hay que convertirla con
  `convert_gt_to_lidar.py`.

## `convert_gt_to_lidar.py`

Aplica la calibración oficial `T_base_lidar` (giro de 180° en z y 12,4 cm en
vertical) para expresar la trayectoria oficial en el sistema del LiDAR, que es
el de la trayectoria de rko_lio:

```bash
python3 tools/convert_gt_to_lidar.py --gt ../ground_truth/gt-tum.txt \
    --out ../ground_truth/gt-lidar-tum.txt
```

## `eval_map.py`: geometría del mapa frente al TLS

1. Lleva el mapa (`semantic_map.ply`) al sistema del modelo TLS. Usa la
   transformación de Umeyama que alinea `trajectory.csv` con la trayectoria oficial.
2. Calcula con un KD-tree dos distancias al vecino más cercano:
   - **Precisión** (*accuracy*): de cada voxel del mapa al TLS. Indica cuánto se
     equivocan los puntos del mapa.
   - **Completitud** (*completeness*): de cada punto del TLS al mapa. Indica qué
     parte de la escena real se ha reconstruido.
3. A partir de ellas obtiene *precision*, *recall* y F-score a cada umbral.

```bash
python3 tools/eval_map.py --map output/segformer_completo/semantic_map.ply \
    --reference ../ground_truth/merged-cloud-10cm-normals.pcd \
    --est output/segformer_completo/trajectory.csv \
    --gt ../ground_truth/gt-lidar-tum.txt \
    --out output/evaluacion_geometrica/segformer/evaluacion_segformer_roi \
    --roi -105 5 -95 25 -15 40
```

- `--roi XMIN XMAX YMIN YMAX ZMIN ZMAX` restringe la evaluación a una caja, en
  metros y en el sistema del TLS. La usada contiene el patio y sus fachadas.
- `--full-reference` compara con todo el TLS. Incluye otros patios del college
  que el recorrido no visita, así que la completitud sale muy baja.
- `--thresholds-cm` fija los umbrales (por defecto 10, 20 y 30).

Genera `map_metrics.json`, `map_metrics.csv`, `map_error.png`,
`completeness_error.png` y `map_error.ply`.

`evaluate.sh`, en la raíz del repositorio, ejecuta dentro del contenedor la
conversión y las dos evaluaciones (TLS completo y región del patio) para los
tres modelos.

## `comparar_mapas.py`: comparativa de modelos

Genera la vista en planta de los tres mapas y una tabla con las métricas de cada
modelo (voxels, % etiquetado, clases presentes, voxels de coche y de tren,
imágenes procesadas, velocidad y barridos integrados). Guarda
`comparativa_mapas.pdf`, `comparativa_mapas.png` y `comparativa_metricas.csv`:

```bash
python3 tools/comparar_mapas.py --segformer output/segformer_completo \
    --yolo output/yolo_completo --sam3 output/sam3_completo \
    --out output/comparativa_completa --gt ../ground_truth/hba-tum.txt
```

`--gt` es opcional. Si se indica, se usa para nivelar los mapas con la gravedad
en la figura.
