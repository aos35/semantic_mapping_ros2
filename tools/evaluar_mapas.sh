#!/usr/bin/env bash
# Parte de evaluate.sh que se ejecuta DENTRO del contenedor. No lo lances a mano:
# usa "bash evaluate.sh" desde la raíz del repositorio.
set -euo pipefail

TOOLS=/home/developer/ros2_ws/src/semantic_mapping_ros2/tools
OUTPUT=/home/developer/output           # = output/ del repositorio
GT_DIR=/data/ground_truth               # = GT_DIR del equipo (solo lectura)
OUT="$OUTPUT/evaluacion_geometrica"
REFERENCE="$GT_DIR/merged-cloud-10cm-normals.pcd"
GT=/tmp/gt-lidar-tum.txt
MODELS="${MODELS:-segformer yolo sam3}"

# Conversión de la trayectoria de referencia al sistema del LiDAR
python3 "$TOOLS/convert_gt_to_lidar.py" --gt "$GT_DIR/gt-tum.txt" --out "$GT"

for modelo in $MODELS; do
    echo "Evaluando $modelo"
    INPUT="$OUTPUT/${modelo}_completo"
    DEST="$OUT/$modelo"
    mkdir -p "$DEST"

    # Error de la trayectoria frente a la referencia oficial
    python3 "$TOOLS/eval_trajectory.py" --est "$INPUT/trajectory.csv" --gt "$GT" \
        | tee "$DEST/ate_gt.json"

    # Geometría frente al TLS completo
    python3 "$TOOLS/eval_map.py" --map "$INPUT/semantic_map.ply" --reference "$REFERENCE" \
        --est "$INPUT/trajectory.csv" --gt "$GT" \
        --out "$DEST/evaluacion_${modelo}_tls" --full-reference

    # Geometría dentro de la región del patio
    python3 "$TOOLS/eval_map.py" --map "$INPUT/semantic_map.ply" --reference "$REFERENCE" \
        --est "$INPUT/trajectory.csv" --gt "$GT" \
        --out "$DEST/evaluacion_${modelo}_roi" --roi -105 5 -95 25 -15 40

    # Figura redundante: en el TLS completo solo interesa la completitud
    rm -f "$DEST/evaluacion_${modelo}_tls/map_error.png"
done

echo "Evaluación geométrica finalizada: output/evaluacion_geometrica/"
