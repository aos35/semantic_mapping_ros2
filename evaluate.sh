#!/usr/bin/env bash
# Evaluación geométrica de los mapas frente al modelo TLS del OSD, dentro del
# contenedor Docker (imagen del proyecto + Open3D).
#
#     bash evaluate.sh                         # los tres modelos
#     MODELS="segformer" bash evaluate.sh      # solo uno
#     GT_DIR=/ruta/ground_truth bash evaluate.sh
#
# Necesita en GT_DIR (por defecto ../ground_truth): gt-tum.txt y
# merged-cloud-10cm-normals.pcd, y los mapas en output/<modelo>_completo/.
# Resultados en output/evaluacion_geometrica/.
set -euo pipefail
cd "$(dirname "$0")"

GT_DIR="${GT_DIR:-../ground_truth}"
MODELS="${MODELS:-segformer yolo sam3}"

# Comprobaciones en el equipo, antes de arrancar Docker
for f in gt-tum.txt merged-cloud-10cm-normals.pcd; do
  if [[ ! -f "$GT_DIR/$f" ]]; then
    echo "Falta $GT_DIR/$f (descárgalo del Oxford Spires Dataset o indica GT_DIR)." >&2
    exit 1
  fi
done
for m in $MODELS; do
  for f in semantic_map.ply trajectory.csv; do
    if [[ ! -f "output/${m}_completo/$f" ]]; then
      echo "Falta output/${m}_completo/$f (genera los mapas con run_comparativa.sh)." >&2
      exit 1
    fi
  done
done
GT_DIR="$(realpath "$GT_DIR")"

if ! docker image inspect ri-jazzy-base >/dev/null 2>&1; then
  echo ">> Construyendo la imagen base de la asignatura (solo la primera vez)"
  docker build -t ri-jazzy-base -f docker/Dockerfile.base docker
fi
export MAPPING_BUILD_TARGET=eval MAPPING_IMAGE=ri-semantic-mapping-eval
docker compose build
SKIP_BUILD=1 docker compose run --rm \
  -v "$GT_DIR":/data/ground_truth:ro \
  -e MODELS="$MODELS" \
  --entrypoint bash semantic_mapping \
  /home/developer/ros2_ws/src/semantic_mapping_ros2/tools/evaluar_mapas.sh
