# Reproduce the six isolated runs

## Check the published numbers on any CPU

Run in Bash with Git and Python 3.12. The first command assumes a new checkout. If you already have this revision, start in its root and skip the clone.

```bash
git clone https://github.com/1eedaegon/decision-on-thor.git
cd decision-on-thor
python3 replay.py verify results
python3 report.py
```

The first report checks the question order, keys, case fingerprints and timing summaries against the published layout. Expect 213/231 and 176/231 on JevBench, and 138/408 and 382/408 on Decision Index in the printed order. It also prints each workflow. The second report covers the larger three-pass study.

## Prepare a new Thor workspace

Run the next sections in the same Bash shell, starting at the repository root. This recipe uses a Linux aarch64 Thor with CUDA 13 support, Python 3.12, Git, curl, unzip and uv. The controller has its own locked Python 3.13 environment. The working directory is private because workflow logs include source content. Keep the printed path to reuse the downloads.

```bash
set -euo pipefail
umask 077
export STUDY="$PWD"
export WORK="$(mktemp -d "$HOME/thor-replay.XXXXXXXX")"
echo "$WORK"
export DATA="$WORK/data" EXTRA_DIR="$WORK/data/extra"
mkdir -p "$EXTRA_DIR"
uv venv --python 3.12 "$WORK/env"
uv pip install --python "$WORK/env/bin/python" -r "$STUDY/requirements-thor.txt"
curl -fsSL --retry 3 -o "$WORK/nvpl.whl" \
  'https://download-r2.pytorch.org/whl/cu130/torch-2.9.0%2Bcu130-cp312-cp312-manylinux_2_28_aarch64.whl'
printf '%s  %s\n' 3aef05b6247261f4a7c440be9a052c4be36c673c6721920181a4ac9a66d6c2a2 "$WORK/nvpl.whl" | sha256sum --check
unzip -jn "$WORK/nvpl.whl" 'torch/lib/libnvpl_*.so.0' -d "$WORK/env/lib/python3.12/site-packages/torch/lib"
source "$WORK/env/bin/activate"
export LD_LIBRARY_PATH="$(printf '%s:' "$WORK"/env/lib/python3.12/site-packages/nvidia/*/lib)${LD_LIBRARY_PATH:-}"
python - <<'PY'
import torch, torchvision, transformers
print(torch.__version__, torchvision.__version__, torch.version.cuda, transformers.__version__)
assert torch.cuda.is_available() and torch.version.cuda == "13.0"
assert "Thor" in torch.cuda.get_device_name()
PY
```

The Jetson wheel needs four NVPL libraries. The commands extract just those libraries from a verified PyTorch wheel. Their SHA-256 values match the measurement host. One dependency differs from the host. The host exposed cuDSS 1.0.0.35 through a local compatibility link. For a fresh install we tested cuDSS 0.8.0.10, which ships the requested `libcudss.so.0` directly. We checked imports and inputs in this fresh environment. We did not repeat the timed GPU jobs with that dependency.

## Get the three checkpoints and inputs

Only the first setup requires network access. Review the pinned third-party Python sources before importing them. The model snapshots total about 37 GB. We exclude the duplicate consolidated Ministral file.

```bash
cd "$WORK"
git clone https://github.com/AmirBraham/jevstral.git "$EXTRA_DIR/source"
git -C "$EXTRA_DIR/source" checkout --detach 2753171f7c454589019c6be21e67c6359db91e3e
git clone https://github.com/apolinario/decision-index.git kit
git -C kit checkout --detach 25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d
git clone https://github.com/typesafe-ai/WorkflowEvals.git workflows
git -C workflows checkout --detach 0ac3b8ad845429f0d8e064ecfb2430a47c5a25cb
for tier in easy original hard; do
  curl -fLsS --retry 4 -o "$DATA/$tier.jsonl" \
    "https://raw.githubusercontent.com/fstandhartinger/jevbench/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets/public/$tier.jsonl"
done
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
data = Path(os.environ["DATA"])
extra = data / "extra"
snapshot_download("internlm/Intern-Decision-0.8B",
    revision="42457fafd13d10d0b0d9be46cb30a23caa409994", local_dir=data / "intern")
snapshot_download("nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
    revision="cb83b363e8cbef0b2345a5f656eee0c5fc820146", local_dir=extra / "nemo")
snapshot_download("AmirBraham/jevstral-8b", allow_patterns="stage4/final/*",
    revision="2470bfd847cf983b9056a0e73e5f0c5edf5efea9", local_dir=extra / "jevs")
snapshot_download("mistralai/Ministral-3-8B-Base-2512", ignore_patterns="consolidated.safetensors",
    revision="d4883f9b36aa2e5d775730d3fdba3d30de51a8ef", cache_dir=extra / "hub")
PY
```

Build just the six selected tracks. The runner rejects a different ordered pilot fingerprint. The partial corpus has a different digest from the full Decision Index.

```bash
cd "$WORK"
export PYTHONPATH="$WORK/kit:$EXTRA_DIR:$STUDY:$DATA"
python - <<'PY'
from pathlib import Path
from decision_index.suite.build.rebuild import main
from clef_evals import QUOTAS, pilot
result = main(Path("corpus"), only=list(QUOTAS), edition="0.1")
assert sum(map(len, pilot(Path(result["out"]) / "selected-rows.jsonl").values())) == 408
PY
(
  cd "$WORK/workflows"
  export PYTHONPATH="$WORK/workflows:$STUDY"
  uv sync --locked --python 3.13
  .venv/bin/python - <<'PY'
from workflow_eval import REVISIONS
from core.dataset import load_dataset
for name, revision in REVISIONS.items():
    load_dataset(name, revision)
PY
)
```

## Run with already prepared files

Start from the checkout root. Set `WORK` to the directory printed by the setup block if you opened a new shell. The first command checks inputs and local weight files without starting inference. The second runs the six jobs and prints the new results directory. Allow roughly 50 minutes on this Thor.

```bash
cd "$STUDY"
bash run-isolated.sh "$WORK" --check
bash run-isolated.sh "$WORK"
```

The [launcher](run-isolated.sh) contains the individual model commands. It runs offline. It requires 120 W mode and an idle GPU and never stops other services. Check the following before starting a run. The second command should print no PIDs.

```bash
nvpmodel -q
nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits
```

The original measurement cleared system caches before each process on the dedicated host. By default the launcher leaves shared caches alone. To repeat that step, use the command below in place of the normal run. It requires sudo and can slow down unrelated workloads.

```bash
CLEAR_CACHES=1 bash run-isolated.sh "$WORK"
```

The monitor samples GPU compute processes and available system memory before each command and roughly every second during execution. It rejects a second compute process, a foreign process group or less than 8 GiB available. Discard the run if any command fails. Repeating the command creates a new output folder. Do not publish the private workflow directories. The [isolation report](ISOLATION.md) records sampled temperatures and board input from a separate `tegrastats --interval 1000` process. The wrapper here checks for interference and verifies outputs. It does not generate that hardware report.

## Validate the published files and scripts

```bash
cd "$STUDY"
"$WORK/env/bin/python" -m pytest -q test_results.py test_clef_results.py test_replay.py
```

See the [image acquisition commands](VISION.md#download-and-verify) for the three additional datasets and [the main protocol](REPRODUCE.md) for other model families.
