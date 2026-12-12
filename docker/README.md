# docker

El sistema se ejecuta dentro del contenedor normalizado de la asignatura,
ampliado con una capa propia para la visión por computador. No hace falta
construir nada a mano: `run.sh` lo hace la primera vez.

## Imágenes

| Imagen | Fichero | Contenido |
|---|---|---|
| `ri-jazzy-base` | `Dockerfile.base` | Copia literal del Dockerfile de la asignatura: Ubuntu 24.04, ROS 2 Jazzy y rko_lio. No se modifica |
| `ri-semantic-mapping` | `Dockerfile`, etapa `baseline` | Lo anterior más PyTorch 2.7.1 (CUDA 12.8), Transformers, Ultralytics y los pesos de SegFormer-B2 y YOLO11m-seg ya descargados, para que el experimento no necesite red |
| `ri-semantic-mapping-sam3` | `Dockerfile`, etapa `sam3` | Igual, pero con Transformers 5.0, que es la primera versión con SAM 3. Solo se construye con `backend:=sam3` |
| `ri-semantic-mapping-eval` | `Dockerfile`, etapa `eval` | La imagen del proyecto más Open3D, para la evaluación geométrica. Solo se construye con `evaluate.sh` |

Los pesos de SAM 3 son de acceso restringido y no se meten en la imagen. Se
montan en solo lectura desde la caché que indique `SAM3_CACHE_DIR` (ver el
README principal).

## Ficheros

| Fichero | Para qué |
|---|---|
| `Dockerfile.base` | Imagen de la asignatura, sin cambios |
| `Dockerfile` | Capa del proyecto (etapas `baseline`, `sam3` y `eval`) |
| `requirements.txt` | Dependencias de Python con versiones fijadas (ver abajo) |
| `entrypoint.sh` | Compila los dos paquetes con `colcon` al arrancar y ejecuta el comando recibido. Con `SKIP_BUILD=1` no compila |
| `fastdds_shm.xml` | Perfil de Fast DDS con memoria compartida (ver abajo) |

El `docker-compose.yml` de la raíz:

- Monta el repositorio en `~/ros2_ws/src` (solo lectura), el bag en `/data/bag`
  y `output/` para los resultados.
- Da acceso a todas las GPU NVIDIA.
- Usa la red y la memoria compartida del equipo (`network_mode: host`,
  `ipc: host`).
- Configura la pantalla para RViz, en Linux y en WSLg.

## Decisiones de versiones

- **PyTorch 2.7.1 con CUDA 12.8.** Las GPU Blackwell (RTX 50xx, `sm_120`) no
  funcionan con versiones anteriores. En GPU más antiguas también funciona.
- **`numpy<2`.** ROS 2 Jazzy está compilado contra NumPy 1.26.
- **`setuptools==68.1.2`.** Es la versión de Ubuntu 24.04. Una más nueva rompe
  la compilación de paquetes `ament_python` con `colcon`.
- **`transformers<5`** en la imagen principal, que es con la que se probaron
  SegFormer y YOLO11-seg. La 5.0 solo se instala en la etapa de SAM 3.

## Fast DDS con memoria compartida

Cada nube del LiDAR ocupa unos 2,9 MB. Con la configuración por defecto, Fast
DDS la manda por UDP en fragmentos, y dentro de Docker se pierden algunos:
rko_lio llegaba a recibir solo uno de cada 10–60 barridos y el ICP acababa
fallando. `fastdds_shm.xml` cambia el transporte a memoria compartida con
segmentos de 64 MB y deja UDP como respaldo. `docker-compose.yml` lo activa con
`FASTRTPS_DEFAULT_PROFILES_FILE`.
