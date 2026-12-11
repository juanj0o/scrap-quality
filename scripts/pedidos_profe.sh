#!/usr/bin/env bash
# Corre todo lo que pidió el profesor en la defensa y junta los resultados en un solo archivo.
#
#   bash scripts/pedidos_profe.sh <DOES.zip> [carpeta de la corrida does-i-full-cuda-s0-7fbf039]
#
# Sin la carpeta de la corrida del experimento I, saltea sus mapas y hace el resto.
# 1. Mapas Grad-CAM y LayerCAM de las confusiones sobre la corrida del experimento I (minutos).
# 2. Dos corridas con data augmentation en E40 y E5H (alrededor de una hora cada una en GPU).
# 3. Mapas de las confusiones más frecuentes de cada corrida nueva.
# 4. Empaqueta todo en resultados-pedidos-profe.tar.gz.
#
# Volver a lanzarlo con los mismos argumentos reutiliza las corridas completas
# y sigue las cortadas desde su última época completa (--resume).
# Reservá un OUT distinto para cada configuración de prueba.
# Variables opcionales: OUT (carpeta de salida, por defecto experiments), DEVICE (cuda),
# EXTRA (argumentos que se agregan a cada entrenamiento, p. ej. para una prueba rápida).
set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
  sed -n 2,6p "$0"
  exit 1
fi
DATA=$1
BASE_RUN=${2:-}
OUT=${OUT:-experiments}
DEVICE=${DEVICE:-cuda}
extra_args=()
if [ -n "${EXTRA:-}" ]; then
  read -r -a extra_args <<< "$EXTRA"
  for arg in "${extra_args[@]}"; do
    case "$arg" in
      --skip-test)
        echo "Los mapas requieren test. Usá scrap_quality.train para --skip-test." >&2
        exit 1 ;;
      --out|--out=*|--run-id|--run-id=*)
        echo "Configurá la carpeta de salida con OUT." >&2
        exit 1 ;;
    esac
  done
fi
MANIFEST=${MANIFEST:-manifests/does-v1/tiles.csv}
PY=${PYTHON:-python}

if [ -n "$BASE_RUN" ]; then
  for f in best.pt predictions.csv config.json metrics.json; do
    [ -f "$BASE_RUN/$f" ] || { echo "falta $BASE_RUN/$f"; exit 1; }
  done
fi
[ -f "$DATA" ] || [ -d "$DATA" ] || { echo "no encuentro el dataset en $DATA"; exit 1; }

explain() {
  for method in gradcam layercam; do
    echo "== mapas $method de las confusiones en $1"
    "$PY" -m scrap_quality.explain "$1" --method "$method" --confusions --data "$DATA" --manifest "$MANIFEST" --device "$DEVICE"
  done
}

COMMON=(--data "$DATA" --manifest "$MANIFEST" --out "$OUT"
        --model preact_resnet18 --labels with_bg --img-size 256 --batch-size 32
        --epochs 50 --device "$DEVICE" --workers 4 --seed 0 --optimizer adam --lr 0.001
        --weight-decay 0 --loss ce --select-by accuracy
        --augment flip_rot90_crop --augment-classes E40,E5H)

run_complete() {
  local file
  for file in config.json history.csv metrics.json predictions.csv best.pt; do
    [ -s "$1/$file" ] || return 1
  done
}

train() {
  local run_id=$1
  shift
  local run_dir="$OUT/$run_id"
  local stamp="$run_dir/.pedidos-profe-args"
  local args=("${COMMON[@]}" "$@" ${extra_args[@]+"${extra_args[@]}"})
  local signature
  signature=$(printf '%q ' "${args[@]}")
  if run_complete "$run_dir"; then
    if [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$signature" ]; then
      echo "== $run_id ya terminó, la salteo"
      return
    fi
    echo "Ya existe una corrida completa en $run_dir con otra configuración o sin registro. Elegí otro OUT." >&2
    exit 1
  fi
  echo "== entrenando $run_id ($(date '+%H:%M'))"
  "$PY" -m scrap_quality.train --run-id "$run_id" "${args[@]}" --resume
  run_complete "$run_dir" || { echo "Faltan archivos de $run_id" >&2; exit 1; }
  printf '%s\n' "$signature" > "$stamp.tmp"
  mv "$stamp.tmp" "$stamp"
}

[ -n "$BASE_RUN" ] && explain "$BASE_RUN"
# 1. igual que el experimento I más aumentación en E40 y E5H: cambia una sola cosa
train does-i-augrare-s0 --class-weights inverse
# 2. sobremuestreo con aumentación en lugar de pesos en la loss
train does-i-augrare-sqrt-s0 --class-weights none --sampler sqrt
explain "$OUT/does-i-augrare-s0"
explain "$OUT/does-i-augrare-sqrt-s0"

# Incluir los pesos para que los mapas puedan regenerarse.
PACK=$(mktemp -d)
mkdir -p "$PACK/resultados-pedidos-profe"
for run in ${BASE_RUN:+"$BASE_RUN"} "$OUT/does-i-augrare-s0" "$OUT/does-i-augrare-sqrt-s0"; do
  name=$(basename "$run")
  [ "$run" = "$BASE_RUN" ] && name=does-i-full-cuda-s0-7fbf039
  mkdir -p "$PACK/resultados-pedidos-profe/$name"
  for f in config.json history.csv metrics.json predictions.csv best.pt explain; do
    [ -e "$run/$f" ] && cp -R "$run/$f" "$PACK/resultados-pedidos-profe/$name/"
  done
done
tar -czf resultados-pedidos-profe.tar.gz -C "$PACK" resultados-pedidos-profe
rm -rf "$PACK"
echo "== listo ($(date '+%H:%M')): mandale resultados-pedidos-profe.tar.gz a Julia"
