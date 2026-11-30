
#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

GT_DIR="${GT_DIR:-../ground_truth}"
OUT="output/evaluacion_geometrica"
REFERENCE="$GT_DIR/merged-cloud-10cm-normals.pcd"
GT="$GT_DIR/gt-lidar-tum.txt"

# Conversion de la trayectoria de referencia al frame LiDAR
python tools/convert_gt_to_lidar.py \
    --gt "$GT_DIR/gt-tum.txt" \
    --out "$GT"

# Evaluacion de los tres modelos
for modelo in segformer yolo sam3; do

    echo "Evaluando $modelo"

    INPUT="output/${modelo}_completo"
    DEST="$OUT/$modelo"

    mkdir -p "$DEST"

    # Evaluacion de trayectoria
    python tools/eval_trajectory.py \
        --est "$INPUT/trajectory.csv" \
        --gt "$GT" \
        | tee "$DEST/ate_gt.json"

    # Evaluacion geometrica frente al TLS completo
    python tools/eval_map.py \
        --map "$INPUT/semantic_map.ply" \
        --reference "$REFERENCE" \
        --est "$INPUT/trajectory.csv" \
        --gt "$GT" \
        --out "$DEST/evaluacion_${modelo}_tls" \
        --full-reference

    # Evaluacion geometrica dentro de la ROI
    python tools/eval_map.py \
        --map "$INPUT/semantic_map.ply" \
        --reference "$REFERENCE" \
        --est "$INPUT/trajectory.csv" \
        --gt "$GT" \
        --out "$DEST/evaluacion_${modelo}_roi" \
        --roi -105 5 -95 25 -15 40

    # Eliminar figura redundante
    rm -f "$DEST/evaluacion_${modelo}_tls/map_error.png"

done

echo "Evaluacion geometrica finalizada."
