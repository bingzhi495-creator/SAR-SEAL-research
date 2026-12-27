#!/usr/bin/env bash
# Run on DGX Spark in this package. Input and output dirs stay local.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -lt 2 ]]; then
  echo "usage: bash spark.sh {smoke|pilot|light} NEW_RESULT_DIR [DATA_DIR]" >&2
  exit 2
fi
image=nvcr.io/nvidia/pytorch:25.11-py3
mode=$1
if [[ -e "$2" ]]; then echo "Pick a new output directory." >&2; exit 2; fi
case "$mode" in
  smoke|pilot) ;;
  light) [[ -f "${3:?Supply the data directory}/splits.csv" ]] || exit 2 ;;
  *) echo "Unknown mode" >&2; exit 2 ;;
esac
mkdir -p "$2"
out=$(realpath "$2")
if [[ "$(uname -m)" != aarch64 ]]; then
  echo "This recipe is for Spark ARM64. Host CPU tests are listed separately." >&2
  exit 1
fi
nvidia-smi > "$out/gpu.txt"
docker image inspect "$image" >/dev/null 2>&1 || docker pull "$image"
docker image inspect --format '{{.Architecture}} {{.Id}} {{.RepoDigests}}' "$image" > "$out/image.txt"
grep -q '^arm64 ' "$out/image.txt"
# Mount only the two source modules read-only and the new result directory.
opts=(--rm --gpus all --shm-size=4g -v "$PWD/light:/src/light:ro" -v "$PWD/pilot/train.py:/src/train.py:ro" -v "$out:/result" -w /result)
if [[ "$mode" == light ]]; then opts+=(-v "$(realpath "$3"):/data:ro"); fi
run_python() { docker run "${opts[@]}" "$image" python -B "$@"; }
run_python -c 'import torch, numpy, PIL, platform
print(platform.machine(), torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print(numpy.__version__, PIL.__version__)
x=torch.randn(128,128,device="cuda",requires_grad=True)
(x @ x.T).square().mean().backward()
assert torch.isfinite(x.grad).all()
torch.cuda.synchronize()
print("CUDA forward/backward OK")' | tee "$out/preflight.txt"
case "$mode" in
  smoke)
    # Synthetic samples are created beside run.py. Use a writable copy of this module.
    cp light/run.py light/infer.py "$out/"
    run_python run.py --smoke --device cuda --out smoke.json --export synthetic | tee "$out/smoke.log"
    ;;
  pilot)
    run_python /src/train.py --device cuda --zip /result/robot.zip --out /result --no-export | tee "$out/train.log"
    ;;
  light)
    for seed in 17 29 43; do
      run_python /src/light/run.py --device cuda --data /data --seed "$seed" --epochs 30 --folds 3 --batch 8 --out "seed$seed.json" --export "model$seed" | tee "$out/seed$seed.log"
    done
    ;;
esac
