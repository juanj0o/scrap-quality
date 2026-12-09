#!/usr/bin/env bash
# Corre todo lo que pidió el profesor en la defensa y junta los resultados en un solo archivo.
#
#   bash scripts/pedidos_profe.sh <DOES.zip> [carpeta de la corrida does-i-full-cuda-s0-7fbf039]
#
# Sin la carpeta de la corrida del experimento I, saltea sus mapas y hace el resto.
# 1. Mapas Grad-CAM y LayerCAM de las confusiones sobre la corrida del experimento I (minutos).
# 2. Dos corridas con data augmentation en E40 y E5H (alrededor de una hora cada una en GPU).
# 3. Los mismos mapas sobre las corridas nuevas, para ver si cambió lo que mira.
# 4. Empaqueta todo en resultados-pedidos-profe.tar.gz.
#
# Para que siga si se corta la conexión al servidor:
#   nohup bash scripts/pedidos_profe.sh <zip> <corrida> > pedidos_profe.log 2>&1 &
#   tail -f pedidos_profe.log
#
# Si se corta a mitad, volver a lanzarlo: saltea las corridas que ya terminaron.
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
EXTRA=${EXTRA:-}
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
    $PY -m scrap_quality.explain "$1" --method "$method" --confusions --data "$DATA" --manifest "$MANIFEST" --device "$DEVICE"
  done
}

COMMON=(--data "$DATA" --manifest "$MANIFEST" --out "$OUT"
        --model preact_resnet18 --labels with_bg --img-size 256 --batch-size 32
        --epochs 50 --device "$DEVICE" --workers 4 --seed 0 --optimizer adam --lr 0.001
        --weight-decay 0 --loss ce --select-by accuracy
        --augment flip_rot90_crop --augment-classes E40,E5H)

train() {
  local run_id=$1; shift
  if [ -f "$OUT/$run_id/metrics.json" ]; then
    echo "== $run_id ya terminó, la salteo"
    return
  fi
  echo "== entrenando $run_id ($(date '+%H:%M'))"
  # shellcheck disable=SC2086  # EXTRA se parte en argumentos a propósito
  $PY -m scrap_quality.train --run-id "$run_id" "${COMMON[@]}" "$@" $EXTRA
}

[ -n "$BASE_RUN" ] && explain "$BASE_RUN"
# 1. igual que el experimento I más aumentación en E40 y E5H: cambia una sola cosa
train does-i-augrare-s0 --class-weights inverse
# 2. sobremuestreo con aumentación en lugar de pesos en la loss
train does-i-augrare-sqrt-s0 --class-weights none --sampler sqrt
explain "$OUT/does-i-augrare-s0"
explain "$OUT/does-i-augrare-sqrt-s0"

# best.pt pesa ~1,5 MB: va también, así los mapas se pueden volver a hacer en otra compu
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
