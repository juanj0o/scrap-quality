#!/usr/bin/env bash
set -euo pipefail

data=$1
python=$2
campaign=$3
digest=6dcaf015ec78b47e58d382bbd57a49e6
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$HOME/scratch/work/cache/uv-does"

if [ ! -f "$data" ]; then
  mkdir -p -- "$(dirname "$data")"
  echo "Descargando el ZIP oficial desde Zenodo al scratch del slot."
  curl --fail --silent --show-error --location --retry 2 --connect-timeout 15 --speed-time 60 --speed-limit 65536 \
    --output "$data.zenodo.part" 'https://zenodo.org/records/8219163/files/DOES.zip?download=1'
  test "$(md5sum "$data.zenodo.part" | cut -d ' ' -f 1)" = "$digest"
  mv -n -- "$data.zenodo.part" "$data"
fi
test "$(md5sum "$data" | cut -d ' ' -f 1)" = "$digest"
echo "ZIP de DOES verificado."

probe='import torch, torchvision; assert torch.cuda.is_available()'
if [ -x "$python" ] && "$python" -c "$probe"; then
  printf '%s\n' "$python" > "$campaign/python-path"
else
  echo "Preparando un entorno CUDA en scratch."
  python="$campaign/venv/bin/python"
  uv venv --python 3.12 "$campaign/venv"
  uv pip install --python "$python" --index-url https://download.pytorch.org/whl/cu132 \
    'torch==2.15.0+cu132' 'torchvision==0.29.2+cu132'
  uv pip install --python "$python" numpy pillow matplotlib
  "$python" -c "$probe"
  printf '%s\n' "$python" > "$campaign/python-path"
fi
