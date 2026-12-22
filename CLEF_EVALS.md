# Clef-2 benchmarks on Thor

**2026-12-22 · Isolated rerun.** This compares two open checkpoints on benchmarks used in the [Clef-2 release](https://huggingface.co/Cloudflare/clef-2/blob/0fe0dd34811ce7402715d7f37ea48ae3147394df/README.md#results). The release reports internal tests and does not identify an exact input revision. Clef-2 itself was not rerun here. The [rerun](ISOLATION.md) kept the two original checkpoints and case lists fixed to test the effect of removing the background service. No Clef-2 model-card values enter our measurements. The earlier Clef-2 results on JevBench and photos remain [separate](README.md).

## Decision Index

[Intern observations](results/clef-evals/intern-index.jsonl) · [Nemotron observations](results/clef-evals/nemotron-index.jsonl)

| Task | Metric | Model | Cases | Score | Median ms | p95 ms | All correct by 1 s |
|---|---|---|---:|---:|---:|---:|---:|
| BFCL | All tools correct | Intern | 64 | 70.31% | 184.08 | 411.76 | 45/64 |
| BFCL | All tools correct | Nemotron | 64 | 100.00% | 325.34 | 1008.24 | 58/64 |
| API-Bank | Correct API | Intern | 64 | 21.88% | 1692.11 | 1802.12 | 0/64 |
| API-Bank | Correct API | Nemotron | 64 | 90.62% | 5109.97 | 6128.70 | 0/64 |
| Home appliances | All fields correct | Intern | 88 | 0.00% | 735.22 | 763.16 | 0/88 |
| Home appliances | All fields correct | Nemotron | 88 | 100.00% | 1758.95 | 2096.91 | 0/88 |
| MuSR | Accuracy | Intern | 64 | 53.12% | 175.79 | 223.23 | 34/64 |
| MuSR | Accuracy | Nemotron | 64 | 85.94% | 414.55 | 628.05 | 55/64 |
| VAST | Macro-F1 | Intern | 64 | 21.49% | 58.27 | 70.49 | 20/64 |
| VAST | Macro-F1 | Nemotron | 64 | 87.30% | 111.39 | 265.62 | 56/64 |
| CLadder | Accuracy | Intern | 64 | 39.06% | 56.93 | 71.07 | 25/64 |
| CLadder | Accuracy | Nemotron | 64 | 95.31% | 109.23 | 199.59 | 61/64 |

On the appliance simulator, Intern answered 683 of 1,590 fields correctly (42.96%) and completed zero cases exactly. Nemotron answered all 1,590 fields correctly across 88 distinct inputs. Neither model finished an entire case correctly within a second. These are generated scenarios with a limited set of rules. They do not establish performance on unseen devices.

The [overview](README.md) pools all 408 requests, counting a case only when every field matches. For that user measure a VAST request contributes a single hit or miss. The per-task table uses the official VAST metric instead. Median and nearest-rank p95 include wrong answers.

## WorkflowEvals

**Invoice processing exposed a large gap between choosing the main action and getting every detail right.** Nemotron matched the main action 66 times in 72 policy decisions, but matched the complete action set, including arguments, only 43 times. Its median time was 43.19 seconds per invoice across all three policies. Intern took 7.43 seconds and matched the complete set 14 times. For security incidents Intern matched two more action sets than Nemotron in a small 24-case sample.

Times cover 24 cases per workflow and model, with all policies for one case timed together. A dash marks a metric the workflow does not define.

[Intern observations](results/clef-evals/intern-workflows.jsonl) · [Nemotron observations](results/clef-evals/nemotron-workflows.jsonl)

| Workflow | Model | Exact action set | Primary action | Median ms | p95 ms |
|---|---|---:|---:|---:|---:|
| Invoice processing | Intern | 14/72 (19.44%) | 53/72 (73.61%) | 7426.68 | 16146.04 |
| Invoice processing | Nemotron | 43/72 (59.72%) | 66/72 (91.67%) | 43193.33 | 95376.60 |
| Customer service | Intern | 20/72 (27.78%) | — | 531.17 | 740.07 |
| Customer service | Nemotron | 47/72 (65.28%) | — | 1214.88 | 1856.48 |
| Agent trace | Intern | — | 12/48 (25.00%) | 1143.62 | 1718.61 |
| Agent trace | Nemotron | — | 28/48 (58.33%) | 3848.84 | 6146.27 |
| Security incidents | Intern | 17/24 (70.83%) | — | 405.06 | 762.04 |
| Security incidents | Nemotron | 15/24 (62.50%) | — | 1098.08 | 2495.66 |

## What the pilot covers

* **Decision Index** covers six of the 41 benchmark rows in the model card. We chose three tool or automation tasks, two reasoning tasks and one language task that both checkpoints can answer without removing options. The other 35 are unmeasured. For example, BANKING77 and CLINC150+OOS require more choices than Intern supports. No chance correction, aggregate index or private leaderboard score is inferred.
* **WorkflowEvals** covers all four workflows and the five metrics shown on the card. Each workflow draws 24 inputs without replacement from the pinned dataset. All policies run. A case can yield multiple policy decisions. The score is agreement with the published consensus. These simulations never act on real invoices, accounts, infrastructure or devices.
* **Weights** are 1.71 GB for Intern-Decision-0.8B and 16.98 GB for NVIDIA Nemotron 3.5 Decision 8B, summed in decimal GB. They measure download footprint for the weights, excluding runtime memory and activation costs.

## Selection and scoring

We used the [Decision Index reproduction kit](https://github.com/apolinario/decision-index/tree/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d) and its public 0.3 scoring rules. These six tracks originate in the 0.1 base rows. All six normalized source hashes and selected group lists match the kit's [base manifest](https://github.com/apolinario/decision-index/blob/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d/hub/manifest.json). The partial rebuild cannot match the full suite hash.

The runner checks the published exclusions and applies the edition's subsets. It keeps all 88 eligible appliance cases after dropping 24 duplicates and 48 development overlaps. Four excluded MuSR cases are removed before sampling. For each remaining track it takes 64 complete cases in the kit's SHA-256 priority order, seeded with 20260919. Each selected group contains one request. The combined fingerprint in [clef_evals.py](clef_evals.py) covers order, inputs, metadata and reference labels. Only state and questions reach the model.

The kit's [score function](https://github.com/apolinario/decision-index/blob/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d/decision_index/scoring/report.py) scores 408 requests containing 2,021 decisions. BFCL and Home appliances require every field to match. VAST uses macro-F1 over semantic labels. The remaining three tracks use accuracy. The one-second column always requires every field correct in the same request. Every attempted case counts. Case time includes preprocessing, all model calls, decoding and GPU synchronization, excluding corpus loading, scoring and disk writes.

[WorkflowEvals](https://github.com/typesafe-ai/WorkflowEvals/tree/0ac3b8ad845429f0d8e064ecfb2430a47c5a25cb) runs its own workflow graphs, policy checks and scorer. The local client replaces the network provider. For each workflow, select the 24 smallest SHA-256 values of `20260919:<case_id>`, then execute in case ID order. We publish matched policy counts and cohort hashes. The official scorer excludes missing or unresolved references. Execution errors abort publication. Case latency covers the whole graph, including the local pipe and policy execution. One model call in the runner can contain multiple chunks. Workflow latency and Decision Index request latency have different scopes.

| Workflow | Inputs available | Policies | Frozen dataset |
|---|---:|---:|---|
| Invoice processing | 150 | 3 | [6beeb2d](https://huggingface.co/datasets/typesafe/evalsafe-invoice-processing/tree/6beeb2d2acd65c086c835022f5f4d7434114cafc) |
| Customer service | 204 | 3 | [b1342f5](https://huggingface.co/datasets/typesafe/evalsafe-customer-service/tree/b1342f5a704587dbc465867c38c2694348ff86e4) |
| Agent trace observability | 111 | 2 | [8635540](https://huggingface.co/datasets/typesafe/evalsafe-agent-trace-observability/tree/8635540973910a92465fe2bc53e195375aa6e1a8) |
| Security incidents | 240 | 1 | [fbe1ea5](https://huggingface.co/datasets/typesafe/evalsafe-security-incidents/tree/fbe1ea5c69cf494157fd23f2002a0d9d9a418443) |

## Runtime and limits

Both checkpoints ran serially at batch size one on Jetson AGX Thor in 120 W mode. Python 3.12, PyTorch 2.9.0, CUDA 13.0, Transformers 5.27.1, BF16, SDPA, four CPU threads, seed 42 and three untimed BFCL requests per process. The workflow controller uses its own pinned Python 3.13 environment. Both other GPU inference services were stopped. We checked for external compute processes before each run and sampled during execution. This is a single pass. Treat p95 as descriptive, especially with 24 workflow cases. No simultaneous comparison against the three-pass JevBench numbers is intended.

Both models receive the same state and question order in chunks of at most 16 fields, Intern's request limit. State repeats for each chunk. We recombine all fields before scoring. Intern uses its released DecisionEngine. The longest Decision Index request fit the initial 16,384-token limit. For workflows the runner allows 32,768 tokens and forbids truncation. Nemotron uses the released [throughput layout](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/blob/cb83b363e8cbef0b2345a5f656eee0c5fc820146/README.md#attention-layouts) `state_sees_no_questions` to share a state within each chunk. It validates lengths with the checkpoint's own input limit. This differs from the default independent reads in the original JevBench evaluation and can change predictions. Model templates and token counts differ.

## Reproduce

Run `python3 replay.py verify results` from the repository root to check the six published reruns without a GPU. The [step-by-step Thor commands](REPLAY.md) include the environment, downloads, isolation check, inference and verification.

Use the pinned [local checkpoints and Thor environment](REPRODUCE.md). Start in a fresh workspace with `STUDY` pointing at this repository, `DATA` holding the checkpoints, and the Thor Python environment active. Keep source data and raw workflow files outside the Git checkout. Use the linked upstream terms for each dataset.

```bash
set -eu
export WORK="$PWD"
git clone https://github.com/apolinario/decision-index.git kit
git -C kit checkout --detach 25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d
git clone https://github.com/typesafe-ai/WorkflowEvals.git workflows
git -C workflows checkout --detach 0ac3b8ad845429f0d8e064ecfb2430a47c5a25cb
export EXTRA_DIR="$DATA/extra"
export PYTHONPATH="$WORK/kit:$EXTRA_DIR:$STUDY:$DATA:${PYTHONPATH:-}"
export THOR_PATH="$PYTHONPATH" THOR_PYTHON="$(command -v python)"
python - <<'PY'
from pathlib import Path
from decision_index.suite.build.rebuild import main
from clef_evals import QUOTAS, pilot
result = main(Path("corpus"), only=list(QUOTAS), edition="0.1")
pilot(Path(result["out"]) / "selected-rows.jsonl")
PY
export ROWS="$WORK/corpus/artifacts/benchmark-suite/release-v1-rebuilt/selected-rows.jsonl"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export USE_HUB_KERNELS=NO DISABLE_KERNEL_MAPPING=1
cd "$DATA"
for model in intern nemotron
do
  python -m clef_evals "$model" "$ROWS" > "$WORK/$model-index.jsonl"
done
```

Fetch the four public datasets once and run the controller offline. It starts one Thor worker over local pipes. No provider API key or paid request is involved.

```bash
cd "$WORK/workflows"
export PYTHONPATH="$WORK/workflows:$STUDY"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
uv sync --locked
.venv/bin/python - <<'PY'
from workflow_eval import REVISIONS
from core.dataset import load_dataset
for name, revision in REVISIONS.items():
    load_dataset(name, revision)
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$DATA"
for model in intern nemotron
do
  "$WORK/workflows/.venv/bin/python" -m workflow_eval "$model" "$ROWS" \
    "$WORK/$model-private" > "$WORK/$model-workflows.jsonl"
done
```

Both commands emit one JSON object per benchmark or workflow. Check the expected six and four records and matching sample fingerprints before comparing. The [optional workflow integration tests](test_workflow_offline.py) use synthetic replies on the cached inputs. Run them in the controller environment with pytest. Use the Thor environment with the kit on `PYTHONPATH` for [runner tests](test_clef_evals.py).
