#!/usr/bin/env bash
# Reproduce el experimento completo con un único comando:
#     ./run.sh                      # mapa semántico (SegFormer)
#     ./run.sh mode:=color          # paso 1: nube coloreada con la imagen
#     ./run.sh backend:=yolo        # segmentación con YOLO-seg
#     ./run.sh backend:=sam3        # segmentación guiada por texto
# Cualquier argumento se pasa tal cual al launch. Resultados en ./output
set -euo pipefail
cd "$(dirname "$0")"

export BAG_DIR="${BAG_DIR:-$(realpath ../1710255615_2024-03-12-15-00-16)}"
if [ ! -f "$BAG_DIR/metadata.yaml" ]; then
  echo "No encuentro el bag en $BAG_DIR. Exporta BAG_DIR=/ruta/al/bag" >&2
  exit 1
fi
mkdir -p output
launch_args=("$@")
for arg in "$@"; do
  if [[ "$arg" == backend:=sam3 ]]; then
    export SAM3_CACHE_DIR="${SAM3_CACHE_DIR:-$HOME/ros2_ws/.cache_sam3}"
    sam3_repo="models--facebook--sam3"
    sam3_ref="$SAM3_CACHE_DIR/$sam3_repo/refs/main"
    if [[ ! -s "$sam3_ref" ]]; then
      echo "No encuentro SAM 3 en $SAM3_CACHE_DIR. Comprueba la caché de la prueba 2D." >&2
      exit 1
    fi
    read -r sam3_revision < "$sam3_ref" || [[ -n "$sam3_revision" ]]
    sam3_snapshot="$sam3_repo/snapshots/$sam3_revision"
    if [[ ! -s "$SAM3_CACHE_DIR/$sam3_snapshot/config.json" ||
          ! -s "$SAM3_CACHE_DIR/$sam3_snapshot/model.safetensors" ]]; then
      echo "Faltan archivos de SAM 3 en $SAM3_CACHE_DIR/$sam3_snapshot." >&2
      exit 1
    fi
    export MAPPING_BUILD_TARGET=sam3 MAPPING_IMAGE=ri-semantic-mapping-sam3
    launch_args=(model:=/data/sam3_cache/"$sam3_snapshot" "${launch_args[@]}")
    break
  fi
done

if ! docker image inspect ri-jazzy-base >/dev/null 2>&1; then
  echo ">> Construyendo la imagen base de la asignatura (solo la primera vez)"
  docker build -t ri-jazzy-base -f docker/Dockerfile.base docker
fi
xhost +local: >/dev/null 2>&1 || true
docker compose build
docker compose run --rm semantic_mapping \
  ros2 launch semantic_mapping_bringup semantic_mapping.launch.py "${launch_args[@]}"
