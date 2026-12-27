#!/usr/bin/env bash
# Every measurement in the report, reproducible. Run inside WSL:
#
#   bash scripts/experiments.sh <step>...      (steps below; "all" runs them in order)
#
#   env        machine and library versions               -> docs/results/env.json
#   fidelity   Rust (CPU, GPU), Python, rembg vs PyTorch on 30 DIS-VD images
#   variants   model variants (1024, 512, official, FP16) on 4 x 100 DIS-TE images (GPU)
#   speed      time per image on 20 DIS-VD images: Rust CPU/GPU, Python, rembg
#   micro      16 MP stage timings: criterion (Rust) and the same stages in Python
#   scaling    Rust stages with 1/2/4/8/16 threads; ONNX Runtime intra-op threads
#   rss        RAM over 200 consecutive images (GPU and CPU)
#   fulleval   GPU default model (FP16) on all 2000 DIS-TE images
#   examples   example figures with real photos -> report/figures (not committed)
#   binding    Python binding (crates/py): 16 MP steps (sRGB and linear light, and the KPI
#              step resize + color mapping + compositing), ThreadPoolExecutor scaling on
#              CPython 3.14 (GIL) and 3.15t (free-threaded), whole cut-out per image
#   linear     sRGB vs linear-light preprocessing: masks of all 470 DIS-VD images (GPU, FP16)
#              scored against the ground truth and against each other
#   raw        camera RAW files (../data/raw, from raw.pixls.us, CC0): decoding against rawpy,
#              then the CLI cutting them out
#   profile    samply profile of a Python 3.15t batch job (RAW decode, Engine.remove, 8-thread
#              post-processing), summarized by step and library; needs samply, a symbolized
#              build of the extension and kernel.perf_event_paranoid <= 1
#
# Needs: release builds (scripts/wsl.sh build, with and without CPU_ONLY), ~/torch (PyTorch
# reference), ~/pybench (Pillow, NumPy, onnxruntime, rembg), DIS5K in ../data/DIS5K.
# binding: the extension installed (maturin develop --release) in ~/pybench and ~/py315t.
# raw: rawpy in ~/pybench (only the baseline needs it).
# DIS5K images are never copied into the repository (its licence forbids redistribution);
# only numbers are written to docs/results.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$HOME/.cargo/env"
DATA="${DATA:-$ROOT/../data/DIS5K}"
R="$ROOT/docs/results"
W="$HOME/matteforge-work/exp"
mkdir -p "$R" "$W"
PY="$HOME/pybench/bin/python"
TORCH_PY="$HOME/torch/bin/python"
PYT="$HOME/py315t/bin/python"   # free-threaded CPython 3.15 (uv python install 3.15t)
M1024="$ROOT/models/BiRefNet_lite.onnx"
M512="$ROOT/models/BiRefNet_lite-512.onnx"
MOFF="$ROOT/models/BiRefNet_lite-official.onnx"
MFP16="$ROOT/models/BiRefNet_lite-fp16.onnx"

CPU_BIN="$HOME/matteforge-target/release/matteforge"
GPU_BIN="$HOME/matteforge-target-gpu/release/matteforge"
cpu() { "$CPU_BIN" "$@"; }
gpu() {
  ORT_DYLIB_PATH="$HOME/cuda11/lib/libonnxruntime.so" LD_LIBRARY_PATH="$HOME/cuda11/lib" "$GPU_BIN" "$@"
}
export RUST_LOG=warn

# pick <name> <subset> <count> [offset]: first images of a DIS subset with their ground truth
pick() {
  local name=$1 subset=$2 n=$3 off=${4:-0} d="$W/sets/$1"
  [[ -d "$d/im" && $(ls "$d/im" | wc -l) -eq $n ]] && return 0
  rm -rf "$d" && mkdir -p "$d/im" "$d/gt"
  mapfile -t files < <(ls "$DATA/$subset/im" | sort)
  for f in "${files[@]:$off:$n}"; do
    cp "$DATA/$subset/im/$f" "$d/im/"
    cp "$DATA/$subset/gt/${f%.*}.png" "$d/gt/"
  done
}

ev() { # ev <pred dir> <gt dir> <json out> [csv out]
  local extra=()
  [[ -n "${4:-}" ]] && extra=(--csv "$4")
  cpu eval "$1" "$2" --json "$3" "${extra[@]}" | tail -4
}

step_env() {
  "$PY" - "$R/env.json" <<'EOF'
import json, platform, subprocess, sys
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
    except Exception: return ""
import numpy, PIL, onnxruntime
info = {
  "cpu": sh("lscpu | sed -n 's/^Model name: *//p'"),
  "logical_cpus": int(sh("nproc") or 0),
  "ram_gb_wsl": round(int(sh("grep MemTotal /proc/meminfo | awk '{print $2}'") or 0) / 1048576, 1),
  "gpu": sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
  "os": sh("lsb_release -ds") + " (WSL2), kernel " + platform.release(),
  "rustc": sh("rustc --version"),
  "onnxruntime_rust_cpu": "1.31 (bundled by ort 2.0.0-rc.15)",
  "onnxruntime_rust_gpu": "1.18.1 CUDA 11.8 build, cuDNN 8.9 (ort load-dynamic)",
  "python": sys.version.split()[0], "numpy": numpy.__version__, "pillow": PIL.__version__,
  "onnxruntime_python": onnxruntime.__version__,
  "torch": sh("$HOME/torch/bin/python -c 'import torch;print(torch.__version__)'"),
}
json.dump(info, open(sys.argv[1], "w"), indent=2, ensure_ascii=False)
print(json.dumps(info, indent=2, ensure_ascii=False))
EOF
}

step_fidelity() {
  pick vd30 DIS-VD 30
  local d="$W/sets/vd30" o="$R/fidelity"
  mkdir -p "$o"
  [[ -d "$d/torch" && $(ls "$d/torch" | wc -l) -eq 30 ]] || "$TORCH_PY" tools/birefnet_torch.py reference "$d/im" "$d/torch"
  rm -rf "$d/rust_cpu" "$d/rust_gpu" "$d/python" "$d/rembg"
  cpu run "$d/im" "$d/rust_cpu" --mask --jobs 1 --model "$M1024" >/dev/null
  gpu run "$d/im" "$d/rust_gpu" --mask --jobs 1 --model "$M1024" --gpu >/dev/null
  "$PY" tools/py_pipeline.py run "$d/im" "$d/python" --mask --model "$M1024" >/dev/null
  U2NET_HOME="$W/u2net_self" "$PY" tools/run_rembg.py "$d/im" "$d/rembg" --mask --no-arena >/dev/null
  for v in rust_cpu rust_gpu python rembg; do
    echo "== $v vs PyTorch"; ev "$d/$v" "$d/torch" "$o/${v}_vs_torch.json" "$o/${v}_vs_torch_per_image.csv"
    echo "== $v vs GT";      ev "$d/$v" "$d/gt" "$o/${v}_vs_gt.json"
  done
  echo "== PyTorch vs GT"; ev "$d/torch" "$d/gt" "$o/torch_vs_gt.json"
}

step_variants() {
  [[ -f "$MFP16" ]] || "$PY" tools/convert_fp16.py "$M1024" "$MFP16"
  local o="$R/variants"
  mkdir -p "$o"
  for s in 1 2 3 4; do pick "te$s" "DIS-TE$s" 100; done
  # the official export does not fit a 6 GB GPU (its deform-conv chain allocates ~0.8 GB
  # blocks), so it runs on the CPU, on the first 25 images of each subset (~15 s per image)
  for v in self1024:gpu:$M1024 self512:gpu:$M512 fp16:gpu:$MFP16 official:cpu:$MOFF; do
    IFS=: read -r name dev model <<<"$v"
    for s in 1 2 3 4; do
      local d="$W/sets/te$s" out="$W/variants/$name/te$s" in="$W/sets/te$s/im" runner=(gpu run) extra=(--gpu)
      if [[ $dev == cpu ]]; then
        in="$W/sets/te${s}q/im"; runner=(cpu run); extra=()
        pick "te${s}q" "DIS-TE$s" 25
      fi
      rm -rf "$out"
      if ! "${runner[@]}" "$in" "$out" --mask --jobs 1 --model "$model" "${extra[@]}" --csv "$o/${name}_te${s}_times.csv" >"$o/${name}_te${s}.log" 2>&1; then
        echo "$name te$s: lỗi (xem $o/${name}_te${s}.log)"; continue
      fi
      echo "== $name DIS-TE$s"; ev "$out" "$d/gt" "$o/${name}_te${s}.json" "$o/${name}_te${s}_per_image.csv"
    done
  done
}

step_speed() {
  pick vd20 DIS-VD 20
  local d="$W/sets/vd20" o="$R/speed"
  mkdir -p "$o"
  rm -rf "$W/speed"
  echo "== Rust CPU 1024";  cpu run "$d/im" "$W/speed/rust_cpu" --jobs 1 --model "$M1024" --csv "$o/rust_cpu.csv" | tail -1
  echo "== Rust GPU 1024";  gpu run "$d/im" "$W/speed/rust_gpu" --jobs 1 --model "$M1024" --gpu --csv "$o/rust_gpu.csv" | tail -1
  echo "== Rust CPU 512";   cpu run "$d/im" "$W/speed/rust_cpu512" --jobs 1 --model "$M512" --csv "$o/rust_cpu512.csv" | tail -1
  echo "== Rust GPU 512";   gpu run "$d/im" "$W/speed/rust_gpu512" --jobs 1 --model "$M512" --gpu --csv "$o/rust_gpu512.csv" | tail -1
  echo "== Rust GPU FP16";  gpu run "$d/im" "$W/speed/rust_gpufp16" --jobs 1 --model "$MFP16" --gpu --csv "$o/rust_gpufp16.csv" | tail -1
  echo "== Python CPU";     "$PY" tools/py_pipeline.py run "$d/im" "$W/speed/python" --model "$M1024" --csv "$o/python_cpu.csv" | tail -1
  echo "== rembg CPU (mô hình tự xuất, tắt arena)"
  U2NET_HOME="$W/u2net_self" "$PY" tools/run_rembg.py "$d/im" "$W/speed/rembg" --no-arena --csv "$o/rembg_cpu.csv" | tail -1
}

step_micro() {
  cargo bench -p matteforge-core --bench pipeline 2>&1 | grep -E "^[a-z_]+ |time:" | tee "$R/micro_rust.txt"
  "$PY" tools/py_pipeline.py micro --json "$R/micro_python.json"
}

step_scaling() {
  pick vd20 DIS-VD 20
  cpu scaling "$W/sets/vd20/im" --threads 1,2,4,8,16 --limit 16 --json "$R/scaling_rust.json"
  pick vd5 DIS-VD 5
  for t in 1 2 4 8 16; do
    echo "== ONNX Runtime $t threads"
    cpu run "$W/sets/vd5/im" "$W/ort_threads" --mask --jobs 1 --threads "$t" --model "$M1024" --csv "$R/ort_threads_$t.csv" | tail -1
  done
}

# rss <label> <runner...>: run, sampling the resident memory of the matteforge process (not
# the shell wrapping it) twice a second
rss() {
  local label=$1; shift
  "$@" >"$R/rss_$label.log" 2>&1 &
  local pid=$! t0=$SECONDS
  echo "seconds,rss_mb" >"$R/rss_$label.csv"
  while kill -0 "$pid" 2>/dev/null; do
    local mf kb
    mf=$(pgrep -n -x matteforge || true)
    kb=$([[ -n "$mf" ]] && awk '/VmRSS/{print $2}' "/proc/$mf/status" 2>/dev/null || true)
    [[ -n "$kb" ]] && echo "$((SECONDS - t0)),$((kb / 1024))" >>"$R/rss_$label.csv"
    sleep 0.5
  done
  wait "$pid"
  tail -1 "$R/rss_$label.log"
  sort -t, -k2 -n "$R/rss_$label.csv" | tail -1 | awk -F, '{print "RSS đỉnh: " $2 " MB"}'
}

# 200 images, 2 at a time; GPU with its default (FP16) model, CPU with the 1024 FP32 model
step_rss() {
  for s in 1 2 3 4; do pick "rss$s" "DIS-TE$s" 50 100; done
  rm -rf "$W/rss200" && mkdir -p "$W/rss200"
  for s in 1 2 3 4; do cp "$W/sets/rss$s/im/"* "$W/rss200/"; done
  rm -rf "$W/rss_out"
  rss gpu gpu run "$W/rss200" "$W/rss_out" --jobs 2 --model "$MFP16" --gpu
  rm -rf "$W/rss_out"
  rss cpu cpu run "$W/rss200" "$W/rss_out" --jobs 2 --model "$M1024"
}

step_fulleval() {
  local o="$R/fulleval"
  mkdir -p "$o"
  for s in 1 2 3 4; do
    local out="$W/full/te$s"
    rm -rf "$out"
    gpu run "$DATA/DIS-TE$s/im" "$out" --mask --jobs 2 --model "$MFP16" --gpu --csv "$o/te${s}_times.csv" | tail -1
    echo "== DIS-TE$s"; ev "$out" "$DATA/DIS-TE$s/gt" "$o/te$s.json" "$o/te${s}_per_image.csv"
  done
}

step_examples() {
  local d="$W/sets/ex"
  rm -rf "$d" && mkdir -p "$d/im"
  for pat in "#Insect#*#Dragonfly#" "#Furniture#*#Chair#" "#Accessories#*#Bag#"; do
    f=$(ls "$DATA/DIS-VD/im" | grep -F "$(echo "$pat" | cut -d'*' -f2)" | grep -F "$(echo "$pat" | cut -d'*' -f1)" | head -1)
    cp "$DATA/DIS-VD/im/$f" "$d/im/"
  done
  gpu run "$d/im" "$d/mask" --mask --jobs 1 --model "$M1024" --gpu | tail -1
  gpu run "$d/im" "$d/cut" --jobs 1 --model "$M1024" --gpu | tail -1
  gpu run "$d/im" "$d/raw" --jobs 1 --model "$M1024" --gpu --no-decontaminate | tail -1
  "$PY" tools/make_examples.py "$d" "$ROOT/report/figures"
}

step_binding() {
  local o="$R/binding"
  mkdir -p "$o"
  for v in py314:"$PY" py315t:"$PYT"; do
    local tag=${v%%:*} py=${v#*:}
    echo "== $tag: 16 MP"
    "$py" tools/bench_binding.py micro --json "$o/micro_$tag.json"
    echo "== $tag: ThreadPoolExecutor, 32 ảnh 2048x1536, mỗi lời gọi một lõi"
    "$py" tools/bench_binding.py threads --json "$o/threads_$tag.json"
  done
  pick vd20 DIS-VD 20
  echo "== Engine.remove, CPU, mô hình 1024"
  "$PY" tools/bench_binding.py engine "$W/sets/vd20/im" --model "$M1024" --json "$o/engine_cpu.json"
}

step_linear() {
  local o="$R/linear" d="$DATA/DIS-VD"
  mkdir -p "$o"
  for mode in srgb linear; do
    local flag=()
    [[ $mode == linear ]] && flag=(--linear)
    rm -rf "$W/lin/$mode"
    gpu run "$d/im" "$W/lin/$mode" --mask --jobs 1 --gpu --model "$MFP16" "${flag[@]}" | tail -1
    echo "== $mode vs GT"; ev "$W/lin/$mode" "$d/gt" "$o/${mode}_vs_gt.json"
  done
  echo "== linear vs sRGB"; ev "$W/lin/linear" "$W/lin/srgb" "$o/linear_vs_srgb.json"
}

step_raw() {
  local o="$R/raw" d="${RAW_DIR:-$ROOT/../data/raw}"
  mkdir -p "$o"
  echo "== giải mã RAW: matteforge.decode vs rawpy (LibRaw)"
  "$PY" tools/bench_raw.py "$d" --json "$o/decode.json"
  echo "== CLI: tách nền ảnh RAW trên nền trắng (CPU, mô hình 1024)"
  rm -rf "$W/raw_out"
  cpu run "$d" "$W/raw_out" --jobs 1 --bg white --model "$M1024" --csv "$o/cli_cpu.csv" | tail -1
}

step_profile() {
  local o="$R/profile" p="$W/prof" d="${RAW_DIR:-$ROOT/../data/raw}"
  mkdir -p "$o" "$p"
  (cd crates/py && VIRTUAL_ENV="$HOME/py315t" CARGO_TARGET_DIR="$HOME/matteforge-target-prof" \
    CARGO_PROFILE_RELEASE_STRIP=false CARGO_PROFILE_RELEASE_DEBUG=line-tables-only \
    PATH="$HOME/pybench/bin:$PATH" maturin develop --uv --release | tail -1)
  rm -f "$p"/prof*
  samply record --save-only --unstable-presymbolicate -o "$p/prof.json.gz" -- \
    "$PYT" -X perf tools/profile_job.py "$d" --model "$M1024"
  "$PY" tools/profile_summary.py "$p/prof.json.gz" --json "$o/samply_summary.json" | tee "$o/samply_summary.txt"
}

# rembg reuses $U2NET_HOME/birefnet-general-lite.onnx without a checksum: link our export
# there so rembg runs the same network (its default download is the official export, which
# with rembg's defaults ran out of this machine's 7.6 GB after one image)
mkdir -p "$W/u2net_self"
ln -sfn "$M1024" "$W/u2net_self/birefnet-general-lite.onnx"

steps=("$@")
[[ ${#steps[@]} -eq 0 ]] && { sed -n '2,25p' "$0"; exit 1; }
[[ "${steps[0]}" == all ]] && steps=(env fidelity variants speed micro scaling rss fulleval examples)
for s in "${steps[@]}"; do
  echo "######## $s"
  "step_$s"
done
