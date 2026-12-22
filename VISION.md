# Image benchmarks beyond left and right

The [photo comparison](README.md#what-the-photo-changes) measures one task on 200 COCO examples. We retrieved and checked three additional public releases on December 22, 2026. The counts below describe available questions. Neither Clef-2 nor Intern has a score on these releases in this study.

| Question a user might ask | Pinned release | Verified questions | Proposed measure |
|---|---|---:|---|
| Does seeing the image improve the answer? | [MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar/tree/bc98d668301da7b14f648724866e57302778ab27) | 1,500 | Exact option accuracy, per-domain accuracy and change without the image |
| Can it interpret a real scene? | [RealWorldQA](https://huggingface.co/datasets/xai-org/RealworldQA/tree/17e7f75e092e47169732462ea3cdfebe911105dd) | 765 | Accuracy on the 438 letter-choice questions, with the other 327 reported separately |
| Which part of the screen should I tap? | [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c) | 1,272 | First predicted point inside target, by platform and target type |

## First choice for decision heads

Start with **MMStar**. The [paper](https://arxiv.org/abs/2403.20330) describes the visual selection criteria. The validation set has 250 questions each in coarse perception, fine-grained perception, instance reasoning, logical reasoning, mathematics and science/technology. All 1,500 indices are unique and cover 18 subcategories. The original A–D labels let both decision heads choose from the same set. Always choosing the most frequent letter would get 447/1,500 (29.8%).

Keep the question and option order fixed. Pair each image run with a text-only run on the same items. Report both gains and regressions by item, median and p95 latency including image decoding, and the fraction of all attempts correct within one second. Use the same isolation check as the [Thor reruns](ISOLATION.md). Model-specific visual token counts and resizing should accompany the results.

## Real-world scenes and UI targets

RealWorldQA mixes answer formats. The prompt asks for a letter on 438 items and a direct answer on 327. All 438 letter keys are A through D. Selecting the subset by prompt instructions prevents the answer key from influencing selection. Do not supply a menu derived from the gold direct answers. Scores on the subset cannot stand in for a full test score.

ScreenSpot-v2 contains 501 mobile, 334 desktop and 437 web tasks. Of the mobile tasks, 290 target text and 211 target icons. Count each instruction separately even when screenshots repeat. Use the source pixel coordinates and keep the original annotations intact. Intersect the target rectangle with the visible screen for point scoring. In the mobile file, record 450 (one-based) extends one pixel beyond the right edge when interpreted as x, y, width and height. All 1,272 references resolve to an image.

A decision model that only ranks preselected screen regions also needs a candidate generator. Measure candidate coverage separately and count missing targets as failures in the end-to-end metric. Never construct candidates from the reference boxes. A single screenshot test cannot tell whether a tap actually completed an app task.

## Data checks

We verified the published file digests, inspected the Parquet schemas, checked the images with Pillow, and matched the three UI annotation files to the original ZIP. The [file inventory](results/vision-sources.json) records exact revisions, byte sizes and SHA-256 values. Dataset files and prompts stay outside this repository.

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
