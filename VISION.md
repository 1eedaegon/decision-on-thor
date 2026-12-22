# Image decisions on Jetson AGX Thor

**Clef-2 found 400 of 501 mobile targets.** Intern found 16. On all platforms combined, Clef-2 took 2.24 seconds at the median. For real scenes with a one-second deadline, Intern returned 272 correct letter answers versus 76 for Clef-2. With no deadline Clef-2 answered 66 more correctly.

We measured 3,537 image requests and 1,500 text controls per model. These are local results for the decision formats below. In particular, the menus and coordinate grid change the tasks. Avoid comparing them directly with official leaderboard scores or averaging the rows.

## Accuracy and time to a decision

Intern-Decision-0.8B has 1.71 GB of weights and Cloudflare Clef-2 has 113.87 GB. Reachable counts items where a correct answer or coordinate was available. Every attempt stays in the denominator. The last column is the median input length.

| Task and model | Correct | Median ms | p95 ms | Correct by 1 s | Reachable | Tokens |
|---|---:|---:|---:|---:|---:|---:|
| MMStar · Intern | 710/1500 (47.33%) | 99.64 | 156.92 | 710/1500 (47.33%) | 1500/1500 | 409 |
| MMStar · Clef-2 | 1023/1500 (68.20%) | 595.47 | 972.96 | 982/1500 (65.47%) | 1500/1500 | 386 |
| MMStar without image · Intern | 410/1500 (27.33%) | 51.91 | 60.82 | 410/1500 (27.33%) | 1500/1500 | 220 |
| MMStar without image · Clef-2 | 491/1500 (32.73%) | 364.82 | 430.42 | 491/1500 (32.73%) | 1500/1500 | 201 |
| RealWorldQA letters · Intern | 272/438 (62.10%) | 167.25 | 188.70 | 272/438 (62.10%) | 438/438 | 717 |
| RealWorldQA letters · Clef-2 | 338/438 (77.17%) | 1037.10 | 1151.52 | 76/438 (17.35%) | 438/438 | 685 |
| RealWorldQA adapted menus · Intern | 169/327 (51.68%) | 164.76 | 190.34 | 169/327 (51.68%) | 324/327 | 694 |
| RealWorldQA adapted menus · Clef-2 | 244/327 (74.62%) | 1018.34 | 1309.52 | 61/327 (18.65%) | 324/327 | 655 |
| ScreenSpot-v2 grid · Intern | 23/1272 (1.81%) | 259.42 | 309.04 | 23/1272 (1.81%) | 1243/1272 | 1518 |
| ScreenSpot-v2 grid · Clef-2 | 898/1272 (70.60%) | 2239.69 | 2478.71 | 0/1272 (0.00%) | 1243/1272 | 1968 |

## How often the picture helps

A gain means a wrong answer became correct when the image was present. A loss means the reverse. Each comparison pairs the same 1,500 MMStar questions.

| Model | Gains | Losses | Net change in percentage points |
|---|---:|---:|---:|
| Intern | 428 | 128 | +20.00 |
| Clef-2 | 632 | 100 | +35.47 |

| MMStar domain with image | Intern | Clef-2 | Reachable |
|---|---:|---:|---:|
| coarse perception | 157/250 (62.80%) | 184/250 (73.60%) | 250/250 |
| fine-grained perception | 104/250 (41.60%) | 165/250 (66.00%) | 250/250 |
| instance reasoning | 143/250 (57.20%) | 187/250 (74.80%) | 250/250 |
| logical reasoning | 121/250 (48.40%) | 189/250 (75.60%) | 250/250 |
| math | 101/250 (40.40%) | 160/250 (64.00%) | 250/250 |
| science & technology | 84/250 (33.60%) | 138/250 (55.20%) | 250/250 |

## Where screen targeting fails

| Platform | Intern | Clef-2 | Reachable |
|---|---:|---:|---:|
| desktop | 6/334 (1.80%) | 231/334 (69.16%) | 327/334 |
| mobile | 16/501 (3.19%) | 400/501 (79.84%) | 499/501 |
| web | 1/437 (0.23%) | 267/437 (61.10%) | 417/437 |

| Target type | Intern | Clef-2 | Reachable |
|---|---:|---:|---:|
| icon | 7/554 (1.26%) | 338/554 (61.01%) | 527/554 |
| text | 16/718 (2.23%) | 560/718 (77.99%) | 716/718 |

Intern returned the same bin pair (2, 3) on 656 of 1,272 instructions. Its 23 hits fell below a constant screen-center point (31 hits). Clef-2 missed 374 targets, including 216 icons. Neither model is ready for unattended taps under this protocol.

## What the inputs measure

- [MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar/tree/bc98d668301da7b14f648724866e57302778ab27) covers six domains. We kept the original question, answer order and option letters in both conditions. One row (856 in file order) offers A–C, the rest A–D. Always choosing B, the most common answer, gives 447/1,500 (29.80%). See the [paper](https://arxiv.org/abs/2403.20330) for dataset design.
- [RealWorldQA](https://huggingface.co/datasets/xai-org/RealworldQA/tree/17e7f75e092e47169732462ea3cdfebe911105dd) has 438 prompts requesting a letter. We extracted only their listed labels. For the 327 direct responses we removed the direct-answer suffix and offered menus based on the question, such as 0–20 for counts, a color list or yes/no. Two sign questions used English Tesseract words from the resized picture. Menus use no reference answers. We matched case-insensitively, counted the three missing answers as failures and kept this adaptation separate from the original letter task. Neither subset is a full free-response score.
- [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c) asks where to tap. Both heads picked one of 32 percentage bins from the left and one of 32 from the top in a single forward pass. We supplied no boxes, overlays or candidate regions. The point is `((x + 0.5) × width / 32, (y + 0.5) × height / 32)` in original pixels, using zero-based bins. A hit requires both coordinates inside the visible portion of the reference rectangle, including its boundary. Mobile row 450 extends one pixel beyond the right edge. We included repeated screenshots with different instructions and counted all 29 targets that fall between grid centers as misses. A static screenshot cannot establish app launch, tap execution or task completion.

## Runtime and evidence

We ran a single pass per condition on December 22, 2026 on a Jetson AGX Thor Developer Kit, 120 W mode. Each model ran in its own process, Intern first, with the same Torch 2.9.0, CUDA 13.0, Transformers 5.27.1, BF16, SDPA, four CPU threads and batch size one. Both used the same [projection workaround](adapters.py). We used each checkpoint’s own processor, tokenizer and decision head. Clef-2 kept the packed BF16 embedding on CPU through a file mapping. Intern used its included inference engine. Both used the fallback for linear attention. Weight sizes refer to checkpoint storage.

Before loading each checkpoint we dropped Linux file caches and checked that no GPU compute client was present. We sampled process ownership throughout both jobs. All 5,523 samples had at most one compute PID and none belonged to another process group. Maximum gaps were two seconds for Intern and four for Clef-2, so we cannot rule out shorter activity between samples.

We converted to RGB, preserved aspect ratio and limited the longer edge to 896 pixels without upscaling before encoding PNGs. Native image processors can resize further. Tokens in the table include the schema, text and any visual tokens. We reset the shuffle seed to 42 for each task. The first three requests of each task warmed the model and were then timed again in the complete pass. The image run preceded the text-only control. These are single-pass latencies and do not estimate run-to-run variation.

Timing starts after CUDA synchronization and includes schema construction, decoding the prepared PNG when present, model preprocessing, transfer, forward pass, choice selection and final CUDA synchronization. It excludes downloads, offline resizing, OCR, model load, scoring, network calls and UI actions. The p95 uses the nearest rank. Correct within one second divides timely hits by **all** attempts, including misses.

[Source hashes](results/vision-sources.json) identify the seven files. [Runtime and digests](results/vision/runtime.json) identify checkpoints, runners, prepared manifests, time windows, telemetry and all ten result files. [Intern](results/vision/intern) and [Clef-2](results/vision/clef) records contain one-based source row IDs (per platform for ScreenSpot), groups, input fingerprints, zero-based choices, correctness, coverage, input token counts and elapsed milliseconds. The MMStar pair shares a fingerprint of the underlying item even when the image is withheld. Images, questions and answer keys stay outside the repository.

## Verify the published results

From the checkout root, use Python 3.12 with no GPU or third-party Python packages. The second command also needs jq and sha256sum. The report checks paired cases and recomputes the tables. To independently check the grades, pass the prepared source data as shown [below](#run-both-models-on-thor).

```bash
python3 vision_report.py
(cd results/vision && jq -r '.files | to_entries[] | "\(.value)  \(.key)"' runtime.json | sha256sum --check)
```

## Download and verify

Start at the repository root with curl and jq installed. The commands fetch about 2.05 GB, store each release in a separate directory, and verify all seven files. They do not start any model.

```bash
set -euo pipefail
VISION="$(mktemp -d "$HOME/vision-sources.XXXXXXXX")"
echo "$VISION"
jq -r '.[] | .dataset as $ds | .revision as $rev |
  .files | to_entries[] | [$ds,$rev,.key,.value.sha256] | @tsv' \
  results/vision-sources.json |
while IFS=$'\t' read -r ds rev file sha; do
  dest="$VISION/${ds##*/}/${file##*/}"
  mkdir -p "$(dirname "$dest")"
  curl -fsSL --retry 4 -o "$dest" "https://huggingface.co/datasets/$ds/resolve/$rev/$file"
  printf '%s  %s\n' "$sha" "$dest" | sha256sum --check
done
```

With uv installed, check the question counts, letter-answer subset and screenshot references in the same shell.

```bash
uv run --no-project --python 3.12 --with pyarrow==26.0.0 --with numpy==2.5.4 --with pandas==3.1.0 python -I - "$VISION" <<'PY'
import json, sys, zipfile
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

root = Path(sys.argv[1])
mm = pq.read_table(root / "MMStar", columns=["index", "category", "answer"])
domains = Counter(mm["category"].to_pylist())
assert len(set(mm["index"].to_pylist())) == 1500
assert len(domains) == 6 and set(domains.values()) == {250}
print("MMStar", domains, Counter(mm["answer"].to_pylist()))
real = pq.read_table(root / "RealworldQA", columns=["question", "answer"])
subset = [r for r in real.to_pylist() if "only the letter" in r["question"]]
assert len(real) == 765 and len(subset) == 438
assert all(r["answer"] in {"A", "B", "C", "D"} for r in subset)
print("RealWorldQA", len(subset), len(real) - len(subset))
ui = root / "ScreenSpot-v2"
with zipfile.ZipFile(ui / "screenspotv2_image.zip") as z:
    images = {Path(n).name for n in z.namelist() if not n.endswith("/")}
for platform, count in (("mobile", 501), ("desktop", 334), ("web", 437)):
    rows = json.loads((ui / f"screenspot_{platform}_v2.json").read_text())
    assert len(rows) == count and all(r["img_filename"] in images for r in rows)
    print(platform, len(rows), Counter(r["data_type"] for r in rows))
PY
```

## Run both models on Thor

First run the [new Thor workspace block](REPLAY.md#prepare-a-new-thor-workspace) at the repository root, then the [dataset commands](#download-and-verify) in the same Bash shell. Skip the three text checkpoints and workflow setup. Allow about 170 GiB of free space for the models, environment, downloads and temporary packed embedding. Use an English Tesseract installation for the two sign questions. We used version 5.5.2. The workspace guide describes the cuDSS package difference in the fresh environment.

```bash
set -euo pipefail
tesseract --version
tesseract --list-langs | grep -x eng
cd "$DATA"
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("internlm/Intern-Decision-0.8B",
    revision="42457fafd13d10d0b0d9be46cb30a23caa409994", local_dir="intern")
snapshot_download("Cloudflare/clef-2",
    revision="0fe0dd34811ce7402715d7f37ea48ae3147394df", local_dir="clef")
PY
```

Review the downloaded model code before loading it. The processor uses the custom code in the pinned checkpoint. Prepare images once and verify that the labels and input fingerprints reproduce the published grades. If reusing the same workspace, skip the two preparation commands for outputs that already exist. Packing the BF16 embedding writes a 40,960,917,504-byte file.

```bash
cd "$DATA"
export CLEF_DIR="$DATA/clef" PYTHONPATH="$STUDY:$DATA:$DATA/clef"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export USE_HUB_KERNELS=NO DISABLE_KERNEL_MAPPING=1
python -m vision_data "$VISION" "$WORK/prepared"
python -m vision_report --prepared "$WORK/prepared"
python -m qwen_loader --clef
```

Use a dedicated, idle Thor in 120 W mode. The loop checks for other GPU compute processes. It never stops services. As in the measurement, the privileged command drops system-wide disk caches before loading each checkpoint, which can slow down other users of the machine. Run only on an authorized benchmark host. The replay guard checks GPU ownership about once a second and stops the child process on failure. Inspect the exit status before using any results.

```bash
cd "$DATA"
nvpmodel -q | grep 120W
OUT="$(mktemp -d "$WORK/vision-run.XXXXXXXX")"
echo "$OUT"
for model in intern clef; do
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
  sync
  printf '3\n' | sudo /usr/bin/tee /proc/sys/vm/drop_caches >/dev/null
  sleep 3
  awk '/MemAvailable:/ {exit !($2 > 103809024)}' /proc/meminfo
  python -m replay run "$OUT/$model.log" python -u -m vision_bench \
    "$model" "$WORK/prepared" "$OUT/$model"
  tail -5 "$OUT/$model.log"
done
python -m vision_report "$OUT" --prepared "$WORK/prepared"
```
