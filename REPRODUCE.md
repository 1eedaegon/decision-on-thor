# Reproduce the decision benchmark

Run `python3 replay.py verify results` from the repository root to check the six published reruns without a GPU. The [step-by-step Thor commands](REPLAY.md) include the environment, downloads, isolation check, inference and verification.

The target is one NVIDIA Jetson AGX Thor in 120 W mode, Python 3.12 and a CUDA 13.0 build of PyTorch. Use [the measured versions](requirements.txt). Start in this checkout. Choose a separate directory for data and checkpoints. Only the offline report requires no third-party dependencies.

## Public data

Use [JevBench at 609a664](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets). Copy the three JSONL files under `datasets/public` to the data directory. Copy `datasets/imagejev-box-v0.1/items.jsonl` as `box.jsonl` and preserve its sibling `images/` directory. The runner checks the SHA-256 of each COCO image. Do not reorder the source files.

| File | SHA-256 |
|---|---|
| easy.jsonl | 231df3c2c8e88a1a8c137ebe85de96ba70fabd330849098ac7b3c52c70b7172b |
| original.jsonl | 5c2414edb3006b8bfcb70fda433f0f9ca015759433849f8d3104328a1f7c4180 |
| hard.jsonl | 89e9e6becb33ed88c1de7d42dcc87531b2fb64cfaef4e1986faf7c37b3f80ebb |
| box.jsonl | be3b782a6fac9d414e64dd50adc1d5a3353d408cfc45bf06f6536c9be181954e |

## Checkpoint layout

Download the following Hugging Face snapshots at the linked revisions. Review the vendor Python files before importing them. Keep the code and weights together.

| Local directory | Snapshot |
|---|---|
| base | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb) |
| novyn | [Novyn Qwen4 decision head](https://huggingface.co/novyn/Qwen4-35B-A3B-Decision-Model/tree/9f47c59895bd247ca46c11e4d66fb43c5a17c075) |
| clef | [Cloudflare Clef-2](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df) including the joint head and processor |
| jez | [Jez-large](https://huggingface.co/pragmaticfrontier/jez-large-1.0.0/tree/c6f511cf031cdcf8119fd67954e2fcbc6d3f2dbf) |
| intern | [Intern-Decision-0.8B](https://huggingface.co/internlm/Intern-Decision-0.8B/tree/42457fafd13d10d0b0d9be46cb30a23caa409994) |
| phi | [Luddite Decisions Phi-4-mini](https://huggingface.co/TechLuddite/Luddite-Decisions-Phi-4-mini/tree/916836425c00fe41c1ea0140de19be6eb8c83920) |
| gpt2 | [Luddite Decisions GPT2-XL](https://huggingface.co/TechLuddite/Luddite-Decisions-GPT2-XL/tree/edf3b4a06dfc543e46811d7c7194458a716e37f2) |

Put the [Jez source](https://github.com/pragmaticfrontier/jez/tree/bf7c158169e5ff1db75a4b3ef3e1161cd5f50e91) in `jezcode` and [Kev source](https://github.com/jaredpalmer/kev/tree/2074cc44256200bb37540103fa4572901faa10f3) in `kevcode`. Use Kev via PYTHONPATH with the listed torch version. Put the [Kev-4B adapter](https://huggingface.co/jaredpalmer/kev-4b/tree/6cfce5c2fa4b4bd64026336ab649c5ca78857d52) and [Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base/tree/1001bb4d826a52d1f399e183466143f4da7b741b) in the standard HF cache under `hub/`. Retain the snapshot directories and offline reference files. The two Luddite checkpoints ship identical model code.

### Additional text checkpoints

Use `$DATA/extra` for the following directories. Keep the two Novyn packages apart because both provide a module named `decision_head`. The supplied commands start fresh Python processes with the intended import order.

| Directory under extra | Pinned release |
|---|---|
| meta | [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) |
| novyn | [Novyn Muse Glimmer decision head](https://huggingface.co/novyn/Muse-Glimmer-1.5-30B-Decision-Model/tree/4b85e1e6dfd03e9bfe0583248759e48256ed5b43) |
| mgraz | [mgraz Glimmer BF16 ranker](https://huggingface.co/mgraz/Muse-Glimmer-1.5-30B-Decisions/tree/713812f39a816b5d8235224beffd7ba510f31df9) |
| nemo | [Nemotron 3.5 Decision 8B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/tree/cb83b363e8cbef0b2345a5f656eee0c5fc820146) |
| source | [Jevstral code](https://github.com/AmirBraham/jevstral/tree/2753171f7c454589019c6be21e67c6359db91e3e) |
| jevs | [Jevstral weights](https://huggingface.co/AmirBraham/jevstral-8b/tree/2470bfd847cf983b9056a0e73e5f0c5edf5efea9) with the stage4/final subtree |
| hub | [Ministral 3 8B Base](https://huggingface.co/mistralai/Ministral-3-8B-Base-2512/tree/d4883f9b36aa2e5d775730d3fdba3d30de51a8ef) in the standard HF cache. Use the four indexed shards. Skip the duplicate consolidated file. |

## Execution

Use one process per command. The Clef-2 command runs its three workloads in sequence. Stop other inference jobs before measuring. Confirm that no other compute processes appear during the run. See the [isolation protocol and results](ISOLATION.md). Allow about 41 GB extra scratch space to concatenate the 128 BF16 PLE pieces in numeric order. A file-backed CPU tensor avoids creating another full copy in unified memory. Prepare a separate cache for each verified Qwen4 snapshot. Keeping both caches requires about 82 GB of scratch space. Check the available disk and unified memory first. The loader rejects an existing cache during preparation. Skip that preparation command when reusing a cache from the same snapshot.

```bash
set -eu
export STUDY="$PWD"
export DATA=/path/to/data
cd "$DATA"
export QWEN_DIR="$DATA" HF_HUB_CACHE="$DATA/hub"
export PYTHONPATH="$STUDY:$DATA/novyn:$DATA/kevcode:$DATA/jezcode:$DATA/phi:$DATA"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 KEV_PREFIX_CACHE=0
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO DISABLE_KERNEL_MAPPING=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -m qwen_loader
mkdir fresh
for model in q4 jez kev phi gpt2 intern photo blind
do
  python -m bench "$model" fresh
done
export CLEF_DIR="$DATA/clef"
export PYTHONPATH="$CLEF_DIR:$PYTHONPATH"
python -m qwen_loader --clef
python -m bench clef_all fresh
export EXTRA_DIR="$DATA/extra"
export PYTHONPATH="$EXTRA_DIR:$EXTRA_DIR/novyn:$EXTRA_DIR/mgraz:$EXTRA_DIR/source/src:$STUDY"
export HF_HUB_CACHE="$EXTRA_DIR/hub"
for model in nemotron jevstral
do
  python -P -m bench "$model" fresh
done
export HF_DEACTIVATE_ASYNC_LOAD=1
for model in muse mgraz
do
  python -P -m bench "$model" fresh
done
python - <<'PYTHON'
from pathlib import Path
from report import CLEF_IMAGE, INTERN_IMAGE, TEXT, compare

folder = Path("fresh")
compare(folder, TEXT, 231)
compare(folder, ("muse", "nemotron"), 231)
compare(folder, TEXT + ("gpt2",), 231, shared=True)
compare(folder, INTERN_IMAGE, 200)
compare(folder, CLEF_IMAGE, 200)
compare(folder, ("clef_photo", "photo"), 200)
PYTHON
```

The Clef-2 process prints eight additional projection checks after timing. Run `python report.py` from the repository to recompute the published metrics from the CSVs. For weight sizes, sum the byte counts per model under `weight_bytes` in [the runtime manifest](results/runtime.json) and divide by 10⁹. Run `python -m pytest -q --cov=glimmer --cov=ministral --cov=local_checkpoint --cov=clef_adapter --cov=adapters --cov=bench --cov=qwen_loader --cov=report --cov-fail-under=80` for fixture tests. Fresh runs reject existing output paths. A partial file indicates an incomplete run.
