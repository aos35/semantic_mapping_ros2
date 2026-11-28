#!/usr/bin/env bash
# Ejecuta SegFormer, YOLO11-seg y SAM 3 sobre la MISMA grabación y a la MISMA
# velocidad, y genera la comparativa y el ATE de cada ejecución.
#
#     ./run_comparativa.sh                       # bag completo a tiempo real
#     RATE=0.5 ./run_comparativa.sh              # más lento (recomendado si SAM 3 no llega)
#     DURATION=30 ./run_comparativa.sh           # solo los primeros 30 s (prueba rápida)
#     MODELS="segformer yolo" ./run_comparativa.sh
#
# Resultados en output/comparativa_<fecha>/{segformer,yolo,sam3,comparativa}
set -euo pipefail
cd "$(dirname "$0")"

RATE="${RATE:-1.0}"
DURATION="${DURATION:--1.0}"
MODELS="${MODELS:-segformer yolo sam3}"
NAME="comparativa_$(date +%Y%m%d_%H%M)"
HOST_OUT="output/$NAME"
CONT_OUT="/home/developer/output/$NAME"
GT="${GT:-../ground_truth/hba-tum.txt}"

mkdir -p "$HOST_OUT"
echo "== Comparativa en $HOST_OUT (rate=$RATE, duration=$DURATION, modelos: $MODELS)"
{ echo "rate=$RATE"; echo "duration=$DURATION"; echo "models=$MODELS"; date; } > "$HOST_OUT/config.txt"

for m in $MODELS; do
  delay=15
  [[ "$m" == sam3 ]] && delay=45      # SAM 3 tarda más en cargar
  echo; echo "================  $m  ================"
  ./run.sh backend:="$m" rviz:=false rate:="$RATE" duration:="$DURATION" \
           start_delay:="$delay" output_dir:="$CONT_OUT/$m" 2>&1 | tee "$HOST_OUT/$m.log" || true
  if [[ ! -f "$HOST_OUT/$m/stats.json" ]]; then
    echo "!! $m no ha generado resultados; revisa $HOST_OUT/$m.log" >&2
    exit 1
  fi
done

echo; echo "================  evaluación  ================"
extra=()
if [[ -f "$GT" ]]; then
  cp "$GT" "$HOST_OUT/hba-tum.txt"
  extra=(--gt "$CONT_OUT/hba-tum.txt")
fi
# Se evalúa dentro del contenedor (ya tiene numpy, OpenCV y Matplotlib).
eval_cmd="cd /home/developer/ros2_ws/src/semantic_mapping_ros2/tools"
for m in $MODELS; do
  if [[ -f "$GT" ]]; then
    eval_cmd+=" && echo '--- ATE $m' && python3 eval_trajectory.py --est $CONT_OUT/$m/trajectory.csv --gt $CONT_OUT/hba-tum.txt --out $CONT_OUT/$m/ate.png > $CONT_OUT/$m/ate.json && cat $CONT_OUT/$m/ate.json"
  fi
done
if [[ " $MODELS " == *" segformer "* && " $MODELS " == *" yolo "* && " $MODELS " == *" sam3 "* ]]; then
  eval_cmd+=" && python3 comparar_mapas.py --segformer $CONT_OUT/segformer --yolo $CONT_OUT/yolo --sam3 $CONT_OUT/sam3 --out $CONT_OUT/comparativa ${extra[*]:-}"
fi
SKIP_BUILD=1 docker compose run --rm --entrypoint bash semantic_mapping -c \
  "source /opt/ros/jazzy/setup.bash && $eval_cmd"

echo; echo "== Listo: $HOST_OUT"
ls "$HOST_OUT" "$HOST_OUT/comparativa" 2>/dev/null || true
