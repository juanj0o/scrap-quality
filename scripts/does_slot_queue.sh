#!/usr/bin/env bash
# Trabajador remoto. El coordinador local lo lanza dentro de tmux.
set -euo pipefail

if [ "$#" -lt 5 ] || [ "$#" -gt 7 ]; then
  echo "Uso: does_slot_queue.sh SLOT SALIDA ZIP PYTHON DEADLINE_EPOCH [supervised|detached] [noche-1112|final|semillas]" >&2
  exit 2
fi
slot=$1
out=$2
data=$3
python=$4
deadline=$5
mode=${6:-supervised}
queue=${7:-noche-1112}
case "$mode" in supervised|detached) ;; *) exit 2 ;; esac
case "$queue" in noche-1112|final|semillas) ;; *) exit 2 ;; esac
export PYTHONPATH=src PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
export TORCH_HOME="$HOME/scratch/work/cache/torch"
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
trap 'status=$?; printf "%s\n" "$status" > "$out/queue.exit.tmp"; mv "$out/queue.exit.tmp" "$out/queue.exit"' EXIT
deferred=0
log() { printf '%s %s\n' "$(date '+%F %T %z')" "$*"; }

common=(--data "$data" --out "$out" --device cuda --batch-size 32 --img-size 256
        --epochs 50 --workers 4 --seed 0 --optimizer adam --lr 0.001
        --weight-decay 0 --select-by accuracy)
supervise() {
  local id=$1 pid status=0 now heartbeat
  shift
  setsid "$@" &
  pid=$!
  trap 'kill -TERM -- "-$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; exit 1' HUP INT TERM
  while kill -0 "$pid" 2>/dev/null; do
    now=$(date +%s)
    heartbeat=$now
    if [ "$mode" = supervised ]; then
      heartbeat=$(cat "$out/heartbeat" 2>/dev/null || true)
    fi
    if [[ ! "$heartbeat" =~ ^[0-9]+$ ]] || (( now >= deadline || now - heartbeat > 360 )); then
      log "Se alcanzó el límite de la sesión o se perdió contacto con el coordinador en $id."
      kill -TERM -- "-$pid" 2>/dev/null || true
      sleep 10
      kill -KILL -- "-$pid" 2>/dev/null || true
      break
    fi
    sleep 5
  done
  wait "$pid" || status=$?
  trap - HUP INT TERM
  if ((status != 0)); then
    log "$id salió con código $status"
    return "$status"
  fi
}

run() {
  local id=$1 minimum_minutes=$2 now
  shift 2
  now=$(date +%s)
  if (( deadline - now < minimum_minutes * 60 )); then
    log "Se pospone $id por falta de tiempo en la sesión."
    deferred=1
    return
  fi
  mkdir "$out/$id"
  log "Inicio $id"
  supervise "$id" "$python" -m scrap_quality.train "${common[@]}" --run-id "$id" "$@" >"$out/$id/train.log" 2>&1
  local file
  for file in config.json history.csv metrics.json predictions.csv best.pt; do
    test -s "$out/$id/$file"
  done
  (cd "$out/$id" && sha256sum config.json history.csv metrics.json predictions.csv best.pt train.log > SHA256SUMS)
  tar -czf "$out/$id.tar.gz.part" -C "$out" "$id"
  mv "$out/$id.tar.gz.part" "$out/$id.tar.gz"
  log "Listo $id"
}

campaign=$(dirname "$out")
log "Preparación del slot $slot"
supervise "preparación" bash scripts/does_slot_setup.sh "$data" "$python" "$campaign"
python=$(cat "$campaign/python-path")
log "Slot $slot listo para entrenar"

case "$queue:$slot" in
  noche-1112:1)
    run does-iv-s0 75 --model preact_resnet18 --class-weights none
    run does-v-resnet50-s0 160 --model resnet50 --pretrained --class-weights none
    run does-focal-g2-s0 75 --model preact_resnet18 --class-weights inverse --loss focal --focal-gamma 2
    run does-ii-iii-raw-s0 25 --model preact_resnet18 --unit raw --labels grades \
      --manifest manifests/does-v1/raw.csv --test-tiles-manifest manifests/does-v1/tiles.csv --class-weights inverse
    ;;
  noche-1112:2)
    run does-convnext-tiny-smoke-s0 15 --model convnext_tiny --pretrained --class-weights inverse \
      --epochs 2 --frozen-epochs 1 --max-per-class 8 --workers 0 --skip-test
    run does-convnext-tiny-full-s0 250 --model convnext_tiny --pretrained --class-weights inverse --frozen-epochs 5
    run does-resnet18-ft-s0 100 --model resnet18 --pretrained --class-weights inverse --frozen-epochs 5
    ;;
  # tanda final: cada corrida cambia una sola cosa respecto de una ya hecha
  final:1)
    # CNN propia, clásica y moderna, con la receta del experimento I
    run does-texture-cnn-s0 80 --model texture_cnn --class-weights inverse
    run does-mini-convnext-s0 80 --model mini_convnext --class-weights inverse
    # extracción de características: la red base nunca se entrena
    run does-convnext-tiny-frozen-s0 100 --model convnext_tiny --pretrained --class-weights inverse --frozen-epochs 50
    run does-resnet18-frozen-s0 50 --model resnet18 --pretrained --class-weights inverse --frozen-epochs 50
    run does-resnet18-scratch-s0 75 --model resnet18 --class-weights inverse
    # desbalance sobre PreActResNet18: aumentación en todas las clases, sobremuestreo y lo que pidió el profe
    run does-aug-s0 75 --model preact_resnet18 --class-weights inverse --augment flip_rot90
    run does-sqrt-s0 75 --model preact_resnet18 --class-weights none --sampler sqrt
    run does-i-augrare-s0 75 --model preact_resnet18 --class-weights inverse \
      --augment flip_rot90_crop --augment-classes E40,E5H
    run does-i-augrare-sqrt-s0 75 --model preact_resnet18 --class-weights none --sampler sqrt \
      --augment flip_rot90_crop --augment-classes E40,E5H
    ;;
  final:2)
    # variantes del mejor modelo (ConvNeXt-Tiny con fine-tuning)
    run does-convnext-tiny-ft-noweights-s0 250 --model convnext_tiny --pretrained --class-weights none --frozen-epochs 5
    run does-convnext-tiny-ft-aug-s0 250 --model convnext_tiny --pretrained --class-weights inverse --frozen-epochs 5 \
      --augment flip_rot90
    run does-convnext-tiny-ft-s1 250 --model convnext_tiny --pretrained --class-weights inverse --frozen-epochs 5 --seed 1
    ;;
  # semillas 1 y 2 de las comparaciones centrales, con la receta exacta de la semilla 0
  semillas:1)
    run does-i-s1 75 --model preact_resnet18 --class-weights inverse --seed 1
    run does-iv-s1 75 --model preact_resnet18 --class-weights none --seed 1
    run does-texture-cnn-s1 80 --model texture_cnn --class-weights inverse --seed 1
    run does-i-s2 75 --model preact_resnet18 --class-weights inverse --seed 2
    run does-iv-s2 75 --model preact_resnet18 --class-weights none --seed 2
    run does-texture-cnn-s2 80 --model texture_cnn --class-weights inverse --seed 2
    ;;
  semillas:2)
    run does-convnext-tiny-ft-s2 250 --model convnext_tiny --pretrained --class-weights inverse --frozen-epochs 5 --seed 2
    run does-convnext-tiny-frozen-s1 100 --model convnext_tiny --pretrained --class-weights inverse --frozen-epochs 50 \
      --seed 1
    run does-convnext-tiny-frozen-s2 100 --model convnext_tiny --pretrained --class-weights inverse --frozen-epochs 50 \
      --seed 2
    ;;
  *) echo "Cola desconocida: $queue:$slot" >&2; exit 2 ;;
esac
if ((deferred)); then
  exit 3
fi
