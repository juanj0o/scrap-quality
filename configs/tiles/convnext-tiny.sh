#!/usr/bin/env bash
# Ejecutar desde la raíz del repositorio con el entorno de entrenamiento activo.
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "Uso: bash configs/tiles/convnext-tiny.sh {smoke|full} RUTA_DOES CARPETA_SALIDA" >&2
  exit 2
fi

mode=$1
data=$2
out=$3
manifest=${MANIFEST:-manifests/does-v1/tiles.csv}
run_id="does-convnext-tiny-$mode-s0"

case "$mode" in
  smoke) schedule=(--epochs 2 --frozen-epochs 1 --max-per-class 8 --workers 0 --skip-test) ;;
  full) schedule=(--epochs 50 --frozen-epochs 5 --workers 4) ;;
  *) echo "Modo desconocido: $mode. Usá smoke o full." >&2; exit 2 ;;
esac

if [ ! -f "$data" ] && [ ! -d "$data" ]; then
  echo "No encuentro el dataset en $data." >&2
  exit 1
fi
if [ ! -f "$manifest" ]; then
  echo "No encuentro el manifiesto en $manifest. Ejecutá desde la raíz del repositorio." >&2
  exit 1
fi

mkdir -p -- "$out"
if ! mkdir -- "$out/$run_id"; then
  echo "No pude crear $out/$run_id. Usá una carpeta de salida nueva para otro intento." >&2
  exit 1
fi

exec "${PYTHON:-python}" -m scrap_quality.train \
  --run-id "$run_id" --data "$data" --manifest "$manifest" --out "$out" \
  --model convnext_tiny --pretrained --labels with_bg --img-size 256 --batch-size 32 \
  --device "${DEVICE:-cuda}" --seed 0 --optimizer adam --lr 0.001 --weight-decay 0 \
  --finetune-lr-factor 0.1 --loss ce --class-weights inverse --augment none \
  --sampler shuffle --select-by accuracy "${schedule[@]}"
