#!/usr/bin/env bash
# Build and run MatteForge inside WSL (Linux), for Windows machines where Smart App Control
# blocks self-compiled .exe files.
#
# From Windows:  wsl -d Ubuntu -- bash /mnt/e/PRJ/Rush/matteforge/scripts/wsl.sh <command>
#
#   build      release build of server + CLI
#   test       cargo test for the whole workspace
#   serve      start the web server on 0.0.0.0:8080 (open http://localhost:8080 in Windows)
#   demo [N]   cut out N DIS5K validation images (default 10) and score them vs ground truth
#   info       load the model and print which device (CPU / CUDA) it runs on
#   bench      criterion benchmarks of resize / compose / decontaminate on 16 MP
#   export [S] export BiRefNet_lite from PyTorch to ONNX at S x S (default 1024, needs ~/torch)
#   compare [N] Rust vs original PyTorch masks on N DIS5K images (IoU/MAE), plus both vs ground truth
set -euo pipefail

source "$HOME/.cargo/env"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# keep build output on the Linux file system: building on /mnt/* is several times slower
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/matteforge-target}"
BIN="$CARGO_TARGET_DIR/release"
DATA="${DATA:-$ROOT/../data/DIS5K}"
cd "$ROOT"
WORK="$HOME/matteforge-work"   # not /tmp: it is a tmpfs, wiped whenever WSL shuts down
MODEL="${MODEL:-$ROOT/models/BiRefNet_lite.onnx}"
TORCH_PY="${TORCH_PY:-$HOME/torch/bin/python}"

# copy the first N DIS-VD images and their ground truth masks to $WORK/demo
prepare_demo() {
  rm -rf "$WORK/demo" && mkdir -p "$WORK/demo/im" "$WORK/demo/gt"
  mapfile -t files < <(ls "$DATA/DIS-VD/im")
  for f in "${files[@]:0:$1}"; do
    cp "$DATA/DIS-VD/im/$f" "$WORK/demo/im/"
    cp "$DATA/DIS-VD/gt/${f%.*}.png" "$WORK/demo/gt/"
  done
}

# GPU: if the CUDA 13 + cuDNN 9 libraries are installed in ~/cuda13 (see README), build with
# the CUDA execution provider and ask for the GPU. The engine falls back to the CPU on its own
# when the driver cannot run CUDA 13. Set CPU_ONLY=1 to skip all of this.
FEATURES=()
GPU_ARGS=()
CUDA_VENV="${CUDA_VENV:-$HOME/cuda13}"
if [[ -z "${CPU_ONLY:-}" && -d "$CUDA_VENV" ]]; then
  FEATURES=(--features matteforge-core/cuda)
  GPU_ARGS=(--gpu)
  for d in "$CUDA_VENV"/lib/python3*/site-packages/nvidia/*/lib; do
    LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
  done
  export LD_LIBRARY_PATH
fi

case "${1:-}" in
  build)
    cargo build --release --workspace "${FEATURES[@]}"
    ;;
  test)
    cargo test --workspace
    ;;
  serve)
    cargo build --release -p matteforge-server "${FEATURES[@]}"
    # 0.0.0.0 inside WSL is still only reachable from this PC (WSL forwards localhost)
    exec "$BIN/matteforge-server" --host 0.0.0.0 --model "$MODEL" "${GPU_ARGS[@]}" "${@:2}"
    ;;
  demo)
    cargo build --release -p matteforge-cli "${FEATURES[@]}"
    prepare_demo "${2:-10}"
    rm -rf "$WORK/demo/mask"
    "$BIN/matteforge" run "$WORK/demo/im" "$WORK/demo/mask" --mask --jobs 1 --model "$MODEL" "${GPU_ARGS[@]}"
    "$BIN/matteforge" eval "$WORK/demo/mask" "$WORK/demo/gt"
    ;;
  compare)
    cargo build --release -p matteforge-cli "${FEATURES[@]}"
    prepare_demo "${2:-10}"
    rm -rf "$WORK/demo/mask" "$WORK/demo/torch"
    "$TORCH_PY" tools/birefnet_torch.py reference "$WORK/demo/im" "$WORK/demo/torch"
    "$BIN/matteforge" run "$WORK/demo/im" "$WORK/demo/mask" --mask --jobs 1 --model "$MODEL" "${GPU_ARGS[@]}"
    echo "== Rust vs PyTorch";        "$BIN/matteforge" eval "$WORK/demo/mask" "$WORK/demo/torch"
    echo "== Rust vs ground truth";   "$BIN/matteforge" eval "$WORK/demo/mask" "$WORK/demo/gt"
    echo "== PyTorch vs ground truth"; "$BIN/matteforge" eval "$WORK/demo/torch" "$WORK/demo/gt"
    ;;
  export)
    size="${2:-1024}"
    out="$ROOT/models/BiRefNet_lite.onnx"
    [[ "$size" == 1024 ]] || out="$ROOT/models/BiRefNet_lite-$size.onnx"
    "$TORCH_PY" tools/birefnet_torch.py export --size "$size" "$out"
    ;;
  info)
    cargo build --release -p matteforge-cli "${FEATURES[@]}"
    "$BIN/matteforge" info --model "$MODEL" "${GPU_ARGS[@]}"
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
    ;;
  bench)
    cargo bench -p matteforge-core
    ;;
  *)
    sed -n '2,15p' "$0"
    exit 1
    ;;
esac
