# semantic_mapping_ros2

Mapa semántico 3D de un entorno urbano a partir del LiDAR, la IMU y las tres
cámaras ojo de pez del **Oxford Spires Dataset** (OSD), sobre **ROS 2 Jazzy** y
la odometría LiDAR-inercial **rko_lio**.

Robótica Inteligente, Práctica II, Opción 4: *Interpretación y Representación
Semántica del Entorno*. Universidad de Alicante, curso 2026/27.

Autores: Stefania Bianchi Morales, Sara Mora García, Alejandro Operé Sirvent y
Celia Ribes Flor.

---

## Índice

1. [Qué hace](#qué-hace)
2. [Requisitos y datos](#requisitos-y-datos)
3. [Ejecución con un único comando](#ejecución-con-un-único-comando)
4. [Comparativa de modelos](#comparativa-de-modelos-segformer-yolo11-seg-y-sam-3)
5. [Evaluación](#evaluación)
6. [Resultados](#resultados)
7. [Estructura del repositorio](#estructura-del-repositorio)
8. [Problemas conocidos](#problemas-conocidos)

---

## Qué hace

El sistema reproduce la grabación del OSD y, mientras se reproduce:

1. **rko_lio** calcula la pose del LiDAR a partir de las nubes y la IMU.
2. **segmentation_node** segmenta en la GPU las imágenes de las tres cámaras
   con un modelo preentrenado: SegFormer (Cityscapes, por defecto),
   YOLO11-seg (COCO) o SAM 3 (conceptos de texto).
3. **cloud_projector** proyecta cada barrido del LiDAR sobre las cámaras con el
   modelo ojo de pez equidistante y asigna a cada punto un color y una clase.
4. **semantic_mapper** lleva cada nube etiquetada al sistema `odom` con la pose
   de rko_lio y la integra en un mapa de voxels de 15 cm. Cada voxel guarda los
   votos de cada clase y se queda con la más votada.

El resultado se ve en directo en RViz y, al terminar el bag, se guarda en
`output/` como nube `.ply`, trayectoria y estadísticas.

```
 ros2 bag play ──/hesai/pandar───────────────┬──────────► rko_lio ──TF odom→pandar──┐
   (--clock)   ──/alphasense_driver_ros/imu──┘                                      │
               ──/alphasense_driver_ros/cam{0,1,2}/…/compressed                     │
                        │                       │                                   ▼
                        ▼                       ▼                            semantic_mapper
              segmentation_node ──labels──► cloud_projector ──/semantic_mapping/cloud──► (voxels + votos)
              (SegFormer / YOLO / SAM 3)    (LiDAR → píxel)                           │
                                                                  /semantic_mapping/map, *.ply
```

Los detalles de cada nodo (tópicos, parámetros, algoritmos) están en
[`semantic_mapping/README.md`](semantic_mapping/README.md), y los del *launch* y
la configuración en
[`semantic_mapping_bringup/README.md`](semantic_mapping_bringup/README.md).

---

## Requisitos y datos

**Equipo**

- Docker con acceso a una GPU NVIDIA: Linux con `nvidia-container-toolkit`, o
  Windows con Docker Desktop y WSL2.
- Driver NVIDIA compatible con CUDA 12.8 (versión 570 o superior). Se ha probado
  con una RTX 5070 Laptop (8 GB).
- Espacio en disco para el bag (12 GB) y las imágenes Docker (PyTorch con CUDA ocupa varios GB).

**Datos**

Se usa la secuencia **`2024-03-12-keble-college-02`** del OSD (patio de Keble
College, 289 m, unos 5 minutos). El bag que proporciona el profesorado se llama
`1710255615_2024-03-12-15-00-16` y debe quedar **junto al repositorio**, no dentro:

```
carpeta_de_trabajo/
├── semantic_mapping_ros2/                 ← este repositorio
├── 1710255615_2024-03-12-15-00-16/        ← bag (metadata.yaml + .db3)
└── ground_truth/                          ← solo para la evaluación (opcional)
```

Si el bag está en otro sitio, indica su ruta con `BAG_DIR=/ruta/al/bag`.

### En Windows (WSL2 + Docker Desktop)

- Abre **Docker Desktop** y espera a que indique *Engine running*. En
  *Settings → Resources → WSL integration*, activa tu distribución de Ubuntu.
- Ejecuta todos los comandos desde la **terminal de WSL (Ubuntu)**, no desde
  PowerShell: los scripts son de bash.
- **Copia el bag al sistema de ficheros de WSL.** Leerlo desde el disco de
  Windows (`/mnt/c/...`) es demasiado lento, y el bag se reproduce con retraso
  (aviso *Message queue starved*):

  ```bash
  mkdir -p ~/datos
  cp -r /mnt/c/ruta/al/1710255615_2024-03-12-15-00-16 ~/datos/
  BAG_DIR=~/datos/1710255615_2024-03-12-15-00-16 ./run.sh
  ```

- En un portátil, conéctalo a la corriente y ponlo en modo de máximo
  rendimiento: la velocidad de la GPU decide cuántos barridos se integran.

---

## Ejecución con un único comando

```bash
cd semantic_mapping_ros2
./run.sh
```

`run.sh` hace todo el proceso:

1. La primera vez construye la imagen de la asignatura (`ri-jazzy-base`) y,
   encima, la del proyecto, con PyTorch y los pesos de SegFormer y YOLO11-seg ya
   descargados. Necesita conexión a Internet y tarda un rato; después no se repite.
2. Arranca el contenedor con GPU, compila los dos paquetes ROS 2 y lanza el
   sistema completo con RViz.
3. A los 15 s (lo que tarda en cargar el modelo) empieza a reproducir el bag en
   tiempo real.
4. Cuando el bag termina (unos 5 minutos), guarda los resultados y se cierra solo.

Para una prueba rápida antes de la ejecución completa: `./run.sh duration:=30`.

Cualquier argumento se pasa al *launch*:

| Comando | Qué hace |
|---|---|
| `./run.sh` | Mapa semántico con SegFormer (configuración principal) |
| `./run.sh mode:=color` | Solo nube coloreada con las imágenes, sin segmentación |
| `./run.sh backend:=yolo` | Segmentación con YOLO11-seg |
| `./run.sh backend:=sam3` | Segmentación con SAM 3 (ver más abajo; muy lento) |
| `./run.sh rate:=0.5` | Reproduce el bag a la mitad de velocidad |
| `./run.sh duration:=30` | Reproduce solo los primeros 30 s (prueba rápida) |
| `./run.sh rviz:=false` | Sin interfaz gráfica |
| `./run.sh output_dir:=/home/developer/output/prueba` | Guarda los resultados en `output/prueba/` |

**Qué se ve en RViz:** el mapa semántico creciendo (se actualiza cada 3 s), el
barrido actual etiquetado, la odometría de rko_lio y tres paneles con la
segmentación de las cámaras izquierda, frontal y derecha.

**Qué queda en `output/`:**

| Fichero | Contenido |
|---|---|
| `semantic_map.ply` | Mapa coloreado por clase, con los campos `label` y `confidence` por voxel |
| `rgb_map.ply` | El mismo mapa con el color real de las imágenes |
| `trajectory.csv` | Trayectoria de rko_lio (`t, x, y, z`) |
| `stats.json` | Voxels por clase, % etiquetado, confianza media, barridos integrados, tiempos |
| `segmentation_stats.json` | Imágenes segmentadas y velocidad del modelo (solo en modo semántico) |

Los `.ply` se pueden abrir con CloudCompare o MeshLab.

**Cómo saber si la ejecución ha ido bien.** Con SegFormer en tiempo real, en
`stats.json` deberías ver valores parecidos a estos (dos ejecuciones nuestras):

| Campo | Valor esperado |
|---|---|
| `labeled_ratio` | 1.0 |
| `mean_confidence_labeled` | ≈ 0,955 |
| `voxels` | 2,6–2,8 M |
| `scans_integrated` | 2 150–2 550 de 3 007 (depende de la velocidad de la GPU) |

El error de la trayectoria frente a `hba-tum.txt` debe salir en torno a 11–12 cm (ver *Evaluación*).

### SAM 3

Los pesos de SAM 3 (`facebook/sam3`) son de **acceso restringido** en Hugging
Face y no se incluyen en la imagen. Para usarlo:

1. Solicita acceso en <https://huggingface.co/facebook/sam3> con tu cuenta.
2. Descarga los pesos a una caché local, fuera del repositorio:

   ```bash
   pip install -U huggingface_hub
   huggingface-cli login
   huggingface-cli download facebook/sam3 --cache-dir ~/sam3_cache
   ```

3. Lanza indicando esa caché:

   ```bash
   SAM3_CACHE_DIR=~/sam3_cache ./run.sh backend:=sam3 start_delay:=45
   ```

`run.sh` construye una variante de la imagen con Transformers 5.0 y monta la
caché en solo lectura. SAM 3 procesa unas 0,5 imágenes por segundo, así que en
tiempo real solo integra una pequeña parte de los barridos. Para un mapa
completo, usa la comparativa al 5 % de velocidad.

---

## Comparativa de modelos (SegFormer, YOLO11-seg y SAM 3)

`run_comparativa.sh` ejecuta los tres modelos sobre la misma grabación y a la
misma velocidad, calcula el ATE de cada uno y genera la figura comparativa:

```bash
SAM3_CACHE_DIR=~/sam3_cache RATE=0.05 ./run_comparativa.sh
```

| Variable | Por defecto | Significado |
|---|---|---|
| `RATE` | `1.0` | Velocidad del bag. Con `0.05` (la usada en la memoria) cada modelo tarda unos 100 minutos |
| `DURATION` | completo | Segundos del bag que se reproducen; `DURATION=30` sirve como prueba rápida |
| `MODELS` | `segformer yolo sam3` | Modelos a ejecutar |
| `GT` | `../ground_truth/hba-tum.txt` | Trayectoria de referencia para el ATE (si no existe, se omite) |

Los resultados quedan en `output/comparativa_<fecha>/`, con una subcarpeta por
modelo y otra `comparativa/` con la figura y la tabla.

---

## Evaluación

Las dos evaluaciones se ejecutan también dentro de Docker, después de las
ejecuciones y sin ROS.

**1. Odometría (ATE).** `run_comparativa.sh` ya calcula el ATE de cada modelo
frente a `hba-tum.txt` y lo guarda en `ate.json`, junto a cada ejecución.

**2. Geometría del mapa frente al escáner láser (TLS).** Compara cada mapa con
el modelo TLS de Keble College y calcula precisión, completitud, *precision*,
*recall* y F-score a 10, 20 y 30 cm, frente al TLS completo y dentro de una
región que contiene el patio. También calcula el ATE frente a la referencia oficial:

```bash
bash evaluate.sh                         # los tres modelos
MODELS="segformer" bash evaluate.sh      # solo uno
```

La primera vez construye una variante de la imagen con Open3D
(`ri-semantic-mapping-eval`). No hace falta instalar nada en el equipo.

Necesita, en `../ground_truth/` (o en la carpeta que indique `GT_DIR`):

| Fichero | Dónde está en el OSD |
|---|---|
| `gt-tum.txt` | `2024-03-12-keble-college-02/processed/trajectory/` |
| `hba-tum.txt` | Misma carpeta (solo para `eval_trajectory.py` y la comparativa) |
| `merged-cloud-10cm-normals.pcd` | Modelo TLS de Keble College |

y los mapas (`semantic_map.ply` y `trajectory.csv`) en
`output/segformer_completo/`, `output/yolo_completo/` y
`output/sam3_completo/`, que genera `run_comparativa.sh` (hay que renombrar sus
carpetas o copiar los ficheros ahí). La explicación de cada herramienta está en
[`tools/README.md`](tools/README.md).

---

## Resultados

Resultados sobre Keble College 02. Los ficheros de cada ejecución están en
[`output/`](output/README.md).

| | SegFormer | YOLO11-seg | SAM 3 |
|---|---|---|---|
| ATE frente a la referencia oficial (cm) | 8,7 | 8,7 | 8,8 |
| Mapa etiquetado (%) | 100 | 0,7 | 96,2 |
| Confianza media de votación (%) | 95,5 | 97,5 | 98,4 |
| F-score a 30 cm frente al TLS (%) | 69,4 | 69,2 | 71,7 |
| Velocidad de segmentación (img/s) | 8,9 | 8,5 | 0,54 |
| Barridos integrados | 3 003 / 3 007 | 3 001 / 3 007 | 1 976 / 3 007 |

Bag al 5 % de velocidad. A esa velocidad las imágenes llegan de una en una, así
que SegFormer no aprovecha los lotes; en tiempo real, con lotes de tres
imágenes, llega a 19,5 img/s.

- **SegFormer** es la única opción que funciona en tiempo real y etiqueta toda
  la escena.
- **YOLO11-seg** solo reconoce objetos discretos (coches, personas…). Edificios,
  vegetación y calzada no existen en COCO.
- **SAM 3** produce el mapa más limpio, pero es unas 17 veces más lento que SegFormer.

La "confianza" es la fracción de votos de la clase ganadora en cada voxel. Mide
el acuerdo entre observaciones, no la exactitud, porque el OSD no tiene
anotaciones semánticas.

---

## Estructura del repositorio

```
semantic_mapping_ros2/
├── run.sh                      lanzador principal (un único comando)
├── run_comparativa.sh          ejecuta y compara los tres modelos
├── evaluate.sh                 evaluación geométrica frente al TLS (en Docker)
├── docker-compose.yml          contenedor con GPU, bag y output montados
├── docker/                     imágenes Docker y perfil de Fast DDS        → docker/README.md
├── semantic_mapping/           paquete ROS 2: los tres nodos y la lógica   → semantic_mapping/README.md
├── semantic_mapping_bringup/   paquete ROS 2: launch, parámetros, calibración, RViz
│                                                                           → semantic_mapping_bringup/README.md
├── tools/                      scripts fuera de línea (evaluación, figuras) → tools/README.md
└── output/                     resultados de las ejecuciones finales        → output/README.md
```

**Tests** de la proyección y del mapa voxelizado (no necesitan ROS ni GPU):

```bash
python3 -m pytest semantic_mapping/test
```

---

## Problemas conocidos

| Síntoma | Causa y solución |
|---|---|
| `No encuentro el bag en …` | El bag no está junto al repositorio. Usa `BAG_DIR=/ruta/al/bag ./run.sh` |
| `The command 'docker' could not be found in this WSL 2 distro` | Docker Desktop está cerrado o sin integración con WSL. Ábrelo y activa la integración (ver *En Windows*) |
| `Message queue starved` en bucle | El bag se lee demasiado lento, normalmente porque está en `/mnt/c`. Cópialo al disco de WSL (ver *En Windows*) |
| Se integran menos barridos de lo esperado (`scans_integrated` en `stats.json`) | La segmentación no llega a 30 img/s. Es normal que no se integren todos (en nuestro equipo, entre el 72 % y el 84 %); el mapa sale completo igualmente. Para integrar más: portátil enchufado y en máximo rendimiento, o `rate:=0.5` |
| `process has died … exit code -11` de `online_node` o `rviz2` al terminar | Fallo de rko_lio y RViz al recibir la señal de cierre, cuando ya han terminado su trabajo. No afecta: el mapa se guarda justo después (*voxels guardados en …*) |
| `could not select device driver "nvidia"` | Docker no ve la GPU. Instala `nvidia-container-toolkit` (Linux) o activa WSL2 en Docker Desktop (Windows) |
| `no kernel image is available` / `sm_120` | GPU demasiado nueva para el PyTorch instalado. La imagen ya usa PyTorch 2.7.1 + CUDA 12.8; actualiza el driver |
| RViz no se abre | Falta el servidor gráfico. En Linux ejecuta `xhost +local:` (run.sh lo intenta); si no, usa `rviz:=false` |
| rko_lio pierde barridos o el ICP falla | Pérdida de nubes grandes en DDS. Comprueba que el contenedor usa `docker/fastdds_shm.xml` (lo configura `docker-compose.yml`) |
| `bash\r: No such file or directory` | Los `.sh` tienen saltos de línea de Windows. `.gitattributes` lo evita en un clon nuevo: vuelve a clonar el repositorio |
