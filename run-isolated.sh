#!/usr/bin/env bash
# Run the six measurements in a prepared workspace. No service control.
set -euo pipefail
umask 077
if (( $# < 1 || $# > 2 )) || [[ -n "${2:-}" && "$2" != --check ]]; then
  echo 'Usage: bash run-isolated.sh WORK [--check]' >&2
  exit 2
fi
WORK="$(realpath -e "$1")"
STUDY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DATA="$WORK/data" EXTRA_DIR="$WORK/data/extra"
export THOR_PYTHON="$WORK/env/bin/python"
export THOR_PATH="$WORK/kit:$EXTRA_DIR:$STUDY:$DATA"
export ROWS="$WORK/corpus/artifacts/benchmark-suite/release-v1-rebuilt/selected-rows.jsonl"
export LD_LIBRARY_PATH
LD_LIBRARY_PATH="$(printf '%s:' "$WORK"/env/lib/python3.12/site-packages/nvidia/*/lib)${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export USE_HUB_KERNELS=NO DISABLE_KERNEL_MAPPING=1 KEV_PREFIX_CACHE=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
unset HF_HUB_CACHE
cd "$DATA"
PYTHONPATH="$THOR_PATH" "$THOR_PYTHON" - <<'PY'
import os
from pathlib import Path
from bench import verify_inputs
from clef_evals import pilot
verify_inputs("nemotron")
assert sum(map(len, pilot(Path(os.environ["ROWS"])).values())) == 408
PY
test -x "$WORK/workflows/.venv/bin/python"
PYTHONPATH="$EXTRA_DIR/source/src:$THOR_PATH" HF_HUB_CACHE="$EXTRA_DIR/hub" "$THOR_PYTHON" -P - <<'PY'
import os
from pathlib import Path
from huggingface_hub import try_to_load_from_cache
from jevstral.model import BASE_MODEL, BASE_REVISION

extra = Path(os.environ["EXTRA_DIR"])
for folder, count in [(extra / "nemo", 4), (Path("intern"), 3)]:
    weights = list(folder.glob("model-*.safetensors"))
    if len(weights) != count or not all(p.is_file() for p in weights):
        raise FileNotFoundError(folder)
for i in range(1, 5):
    name = f"model-{i:05d}-of-00004.safetensors"
    path = try_to_load_from_cache(BASE_MODEL, name, revision=BASE_REVISION)
    if not isinstance(path, str) or not Path(path).is_file():
        raise FileNotFoundError(name)
for name in ("head.pt", "adapter/adapter_model.safetensors"):
    if not (extra / "jevs/stage4/final" / name).is_file():
        raise FileNotFoundError(name)
print("JevBench, Decision Index and checkpoint files found")
PY
PYTHONPATH="$WORK/workflows:$STUDY" "$WORK/workflows/.venv/bin/python" - <<'PY'
from core.dataset import load_dataset
from workflow_eval import REVISIONS
for name, revision in REVISIONS.items():
    load_dataset(name, revision)
print("All four workflow datasets loaded offline")
PY
if [[ "${2:-}" == --check ]]; then exit 0; fi
nvpmodel -q | grep -w '120W'
compute_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
if [[ -n "$compute_pids" ]]; then
  echo 'GPU busy. Stop other inference jobs first.' >&2
  exit 1
fi
OUT="$(mktemp -d "$WORK/run.XXXXXXXX")"
mkdir "$OUT/clef-evals"
echo "$OUT"
run_checked() {
  if [[ "${CLEAR_CACHES:-0}" == 1 ]]; then
    sync
    echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
    sleep 3
  fi
  "$THOR_PYTHON" "$STUDY/replay.py" run "$@"
}
for model in nemotron jevstral; do
  run_checked "$OUT/$model.log" env HF_HUB_CACHE="$EXTRA_DIR/hub" \
    PYTHONPATH="$EXTRA_DIR/source/src:$THOR_PATH" \
    "$THOR_PYTHON" -P -m bench "$model" "$OUT"
done
for model in intern nemotron; do
  run_checked "$OUT/clef-evals/$model-index.jsonl" env PYTHONPATH="$THOR_PATH" \
    "$THOR_PYTHON" -m clef_evals "$model" "$ROWS"
done
for model in intern nemotron; do
  run_checked "$OUT/clef-evals/$model-workflows.jsonl" env PYTHONPATH="$WORK/workflows:$STUDY" \
    "$WORK/workflows/.venv/bin/python" -m workflow_eval "$model" "$ROWS" \
    "$OUT/$model-private" --limit 24
done
"$THOR_PYTHON" "$STUDY/replay.py" verify "$OUT"
