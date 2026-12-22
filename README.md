# Decision models on Jetson AGX Thor

## At a glance

**Nemotron 3.5 Decision 8B** and **Novyn Muse Glimmer 1.5** tied for the highest text accuracy at 92.21%. Nemotron answered 88.46% of requests correctly within one second and Glimmer answered 73.59%. For a smaller footprint, **Intern** used 1.71 GB of weights with a 49 ms median.

### Text decisions · 231 questions

| Model | Weights | Accuracy | Median ms | p95 ms | Correct within 1 s |
|---|---:|---:|---:|---:|---:|
| [Novyn Glimmer 1.5](results/muse.csv) | 59.56 GB | 92.21% | 511.83 | 3628.64 | 73.59% |
| [NVIDIA Nemotron 3.5 Decision 8B](results/nemotron.csv) | 16.98 GB | 92.21% | 107.70 | 1000.40 | 88.46% |
| [Novyn Qwen4-35B-A3B](results/q4.csv) | 113.65 GB | 87.88% | 421.10 | 2614.22 | 72.29% |
| [Cloudflare Clef-2](results/clef.csv) | 113.87 GB | 86.15% | 419.07 | 2758.53 | 72.15% |
| [Jez-large](results/jez.csv) | 14.93 GB | 78.79% | 169.50 | 1913.07 | 70.56% |
| [Jevstral 8B](results/jevstral.csv) | 18.02 GB | 76.19% | 84.90 | 885.06 | 75.76% |
| [Kev-4B](results/kev.csv) | 9.45 GB | 74.46% | 161.93 | 1230.08 | 68.40% |
| [Intern-Decision-0.8B](results/intern.csv) | 1.71 GB | 72.29% | 49.08 | 424.24 | 72.29% |
| [Luddite Phi-4-mini](results/phi.csv) | 7.67 GB | 69.70% | 61.16 | 488.76 | 69.70% |
| [mgraz Glimmer 1.5](results/mgraz.csv) | 56.86 GB | 64.94% | 424.13 | 12804.03 | 47.33% |

### Finding a target in a photo · 200 left/right questions

**Clef-2 got nine more photos right** than Intern. Intern returned a decision in 107 ms at the median and Clef-2 took 649 ms.

| Model | Weights | Accuracy | Median ms | p95 ms | Correct within 1 s |
|---|---:|---:|---:|---:|---:|
| [Cloudflare Clef-2](results/clef_photo.csv) | 113.87 GB | 92.00% | 648.66 | 725.30 | 92.00% |
| [Intern-Decision-0.8B](results/photo.csv) | 1.71 GB | 87.50% | 106.70 | 122.33 | 87.50% |

### Visual reasoning, scenes and screen targets

**Clef-2** found 400 of 501 mobile targets versus 16 for Intern. Across all screens its median response took 2.24 seconds. On real-scene letter questions, **Intern** delivered 272 correct answers within one second versus 76 for Clef-2.

| Task | Intern accuracy · median | Clef-2 accuracy · median |
|---|---:|---:|
| MMStar · 1,500 | 47.33% · 100 ms | 68.20% · 595 ms |
| RealWorldQA letters · 438 | 62.10% · 167 ms | 77.17% · 1,037 ms |
| RealWorldQA adapted menus · 327 | 51.68% · 165 ms | 74.62% · 1,018 ms |
| ScreenSpot-v2 grid · 1,272 | 1.81% · 259 ms | 70.60% · 2,240 ms |

One isolated pass per model. The menu and grid tasks use adapted formats. Screen accuracy measures a point inside the target on a screenshot. [Detailed results, text controls and p95](VISION.md) · [Rerun on Thor](VISION.md#run-both-models-on-thor) · [Per-request records](results/vision)

### Tasks from the Clef-2 evaluation · 408 requests

**Nemotron** finished 230 requests correctly within a second. **Intern** answered faster at the median and used one tenth of the weight storage. Each request counts once and every field must be correct.

| Model | Weights | Fully correct | Median ms | p95 ms | Fully correct by 1 s |
|---|---:|---:|---:|---:|---:|
| [Nemotron 3.5 Decision 8B](results/clef-evals/nemotron-index.jsonl) | 16.98 GB | 382/408 (93.63%) | 448.71 | 5530.50 | 230/408 (56.37%) |
| [Intern-Decision-0.8B](results/clef-evals/intern-index.jsonl) | 1.71 GB | 138/408 (33.82%) | 184.83 | 1722.80 | 124/408 (30.39%) |

On a separate invoice workflow, Nemotron matched the full action set in 43/72 policy decisions at a median of 43.19 seconds per invoice. Intern matched 14/72 at 7.43 seconds.

This single-pass pilot covers six public Decision Index tasks. Clef-2 itself was not rerun on this suite. The percentages describe this sample only. [Task scores, four workflow evaluations and reproduction steps](CLEF_EVALS.md) are separate from the three-pass text and left/right photo results.

### Mistral 5 Preview · 12 short text decisions

**Nano Best** answered eight questions correctly within one second. **Flash** ran from local NVMe on a single Thor with 122 GiB of memory. Neither Flash file met the one-second deadline.

| Model | File GiB | Expert slots | Correct | Median ms | p95 ms | Correct by 1 s |
|---|---:|---:|---:|---:|---:|---:|
| [Nano Best](results/mistral5/nano.json) | 54.49 | resident | 8/12 | 298.77 | 576.55 | 8/12 |
| [Flash Balanced](results/mistral5/balanced4096.json) | 147.41 | 4096 | 7/12 | 9173.39 | 12186.58 | 0/12 |
| [Flash Balanced](results/mistral5/balanced8000.json) | 147.41 | 8000 | 7/12 | 7278.78 | 10210.63 | 0/12 |
| [Flash Smallest](results/mistral5/smallest4096.json) | 133.75 | 4096 | 8/12 | 8835.47 | 13392.24 | 0/12 |
| [Flash Smallest](results/mistral5/smallest8000.json) | 133.75 | 8000 | 8/12 | 7154.07 | 12049.67 | 0/12 |

This [separate deployment test](MISTRAL5.md) ranks answer letters with general-purpose GGUF models in one DwarfStar pass. The models assigned very little probability to the allowed letters, so these scores apply only to forced choices. The main 231-question comparison uses decision models in Transformers.

## Results by deadline

How often does a request finish **both correctly and on time**? Every attempt counts, including mistakes and late answers. The last column divides total processing time by the number of correct answers, so mistakes also cost time.

| Text model | Correct by 250 ms | Correct by 1 s | Total ms per correct answer |
|---|---:|---:|---:|
| [NVIDIA Nemotron 3.5 Decision 8B](results/nemotron.csv) | 69.55% | 88.46% | 321.61 |
| [Jevstral 8B](results/jevstral.csv) | 66.23% | 75.76% | 300.30 |
| [Jez-large](results/jez.csv) | 64.50% | 70.56% | 579.01 |
| [Intern-Decision-0.8B](results/intern.csv) | 63.64% | 72.29% | 172.32 |
| [Luddite Phi-4-mini](results/phi.csv) | 63.49% | 69.70% | 196.93 |
| [Kev-4B](results/kev.csv) | 62.63% | 68.40% | 479.27 |
| [Novyn Glimmer 1.5](results/muse.csv) | 0.00% | 73.59% | 1085.49 |
| [Novyn Qwen4-35B-A3B](results/q4.csv) | 0.00% | 72.29% | 977.72 |
| [Cloudflare Clef-2](results/clef.csv) | 0.00% | 72.15% | 1076.95 |
| [mgraz Glimmer 1.5](results/mgraz.csv) | 0.00% | 47.33% | 3853.40 |

| Photo task | Correct by 250 ms | Correct by 1 s | Total ms per correct answer |
|---|---:|---:|---:|
| [Cloudflare Clef-2 with photo](results/clef_photo.csv) | 0.00% | 92.00% | 704.26 |
| [Cloudflare Clef-2 description only](results/clef_blind.csv) | 0.00% | 54.00% | 609.81 |
| [Intern-Decision-0.8B with photo](results/photo.csv) | 87.50% | 87.50% | 120.38 |
| [Intern-Decision-0.8B description only](results/blind.csv) | 53.00% | 53.00% | 82.69 |

The text rows use 693 attempts each and the photo rows use 600 each. Thresholds apply to local decisions with one request in flight. They exclude queuing and network time. We measured all responses to completion.

## Text accuracy by difficulty

| Model | Easy /48 | Original /72 | Hard /111 | Correct /231 | Accuracy | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Novyn Glimmer 1.5](results/muse.csv) | 48 | 71 | 94 | 213 | 92.21% | 511.83 | 3628.64 |
| [NVIDIA Nemotron 3.5 Decision 8B](results/nemotron.csv) | 48 | 71 | 94 | 213 | 92.21% | 107.70 | 1000.40 |
| [Novyn Qwen4-35B-A3B](results/q4.csv) | 48 | 68 | 87 | 203 | 87.88% | 421.10 | 2614.22 |
| [Cloudflare Clef-2](results/clef.csv) | 48 | 70 | 81 | 199 | 86.15% | 419.07 | 2758.53 |
| [Jez-large](results/jez.csv) | 48 | 70 | 64 | 182 | 78.79% | 169.50 | 1913.07 |
| [Jevstral 8B](results/jevstral.csv) | 48 | 66 | 62 | 176 | 76.19% | 84.90 | 885.06 |
| [Kev-4B](results/kev.csv) | 48 | 67 | 57 | 172 | 74.46% | 161.93 | 1230.08 |
| [Intern-Decision-0.8B](results/intern.csv) | 48 | 58 | 61 | 167 | 72.29% | 49.08 | 424.24 |
| [Luddite Phi-4-mini](results/phi.csv) | 48 | 62 | 51 | 161 | 69.70% | 61.16 | 488.76 |
| [mgraz Glimmer 1.5](results/mgraz.csv) | 41 | 41 | 68 | 150 | 64.94% | 424.13 | 12804.03 |

### Where the models disagree

These counts show how often only one model in each pair got the question right. The difference is Novyn Qwen4’s accuracy minus the other model’s accuracy, in percentage points. The 95% intervals use paired resampling.

| Compared with Novyn Qwen4 | Only Qwen4 correct | Only other correct | Difference | 95% interval |
|---|---:|---:|---:|---:|
| Novyn Glimmer 1.5 | 3 | 13 | -4.33 | -7.79 to -0.87 |
| NVIDIA Nemotron 3.5 Decision 8B | 8 | 18 | -4.33 | -8.66 to +0.00 |
| Cloudflare Clef-2 | 13 | 9 | +1.73 | -2.16 to +5.63 |
| Jez-large | 30 | 9 | +9.09 | +3.90 to +14.29 |
| Jevstral 8B | 34 | 7 | +11.69 | +6.49 to +16.88 |
| Kev-4B | 38 | 7 | +13.42 | +8.23 to +19.05 |
| Intern-Decision-0.8B | 45 | 9 | +15.58 | +9.52 to +21.65 |
| Luddite Phi-4-mini | 50 | 8 | +18.18 | +12.12 to +24.24 |
| mgraz Glimmer 1.5 | 63 | 10 | +22.94 | +16.45 to +29.44 |

### Glimmer 1.5 and Ministral 3

The [Meta base checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is multimodal and Apache-2.0 licensed. Both [Novyn](https://huggingface.co/novyn/Muse-Glimmer-1.5-30B-Decision-Model) and [mgraz](https://huggingface.co/mgraz/Muse-Glimmer-1.5-30B-Decisions) offer text decision interfaces. Novyn scores a numeric code for each option in one pass. The mgraz ranker scores a batch of separate prompts, one per choice. Both times cover the entire question. The ranker processed 449,174 tokens per pass including padding, compared with 192,193 for Novyn. Its p95 reached 12.80 seconds.

[Nemotron 3.5 Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) and [Jevstral](https://huggingface.co/AmirBraham/jevstral-8b) were [remeasured on December 22](ISOLATION.md) with the other inference services stopped. All 693 decisions per model matched the earlier run. The tables use only the new times.

Novyn Glimmer and Nemotron each got 213 of 231 decisions right. Each solved 10 questions the other missed. The paired difference was 0.00 points (95% interval -3.90 to +3.90). Nemotron’s median times by pass were 130.98, 107.28 and 107.47 ms. Glimmer’s were 511.83, 511.49 and 511.69 ms.

## What the photo changes

For each COCO description the model chooses whether the center of the target lies in the left or right half of the image. We also asked each question without the photo. This measures left/right localization only. Always picking left scores 53%, which is what Intern did without photos.

| Input | Weights | Correct /200 | Accuracy | Left /106 | Right /94 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Cloudflare Clef-2 with photo](results/clef_photo.csv) | 113.87 GB | 184 | 92.00% | 99 | 85 | 648.66 | 725.30 |
| [Cloudflare Clef-2 description only](results/clef_blind.csv) | 113.87 GB | 108 | 54.00% | 51 | 57 | 328.65 | 333.83 |
| [Intern-Decision-0.8B with photo](results/photo.csv) | 1.71 GB | 175 | 87.50% | 96 | 79 | 106.70 | 122.33 |
| [Intern-Decision-0.8B description only](results/blind.csv) | 1.71 GB | 106 | 53.00% | 106 | 0 | 43.46 | 43.98 |

| Model | Corrected by photo | Lost with photo | Change, pp | 95% interval, pp |
|---|---:|---:|---:|---:|
| Cloudflare Clef-2 | 85 | 9 | +38.00 | +30.00 to +46.00 |
| Intern-Decision-0.8B | 79 | 10 | +34.50 | +26.50 to +42.50 |

With photos, Clef-2 alone got 16 questions right and Intern alone got 7 right. The difference was +4.50 points for Clef-2 (95% interval +0.00 to +9.50).

## All eleven models on the same 194 questions

The Luddite decision model built on OpenAI GPT-2 XL supports 1,024 positions. Its tokenizer puts 37 hard questions over that limit. This table excludes them from every row and reuses the remaining observations. The shorter set changes both difficulty and latency.

| Model | Weights | Correct /194 | Accuracy | p50 ms | p95 ms | Correct by 250 ms | Correct by 1 s | Total ms per correct answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [NVIDIA Nemotron 3.5 Decision 8B](results/nemotron.csv) | 16.98 GB | 183 | 94.33% | 105.70 | 287.41 | 82.82% | 94.33% | 168.54 |
| [Novyn Glimmer 1.5](results/muse.csv) | 59.56 GB | 181 | 93.30% | 421.64 | 1091.09 | 0.00% | 87.63% | 592.20 |
| [Cloudflare Clef-2](results/clef.csv) | 113.87 GB | 175 | 90.21% | 400.76 | 1109.59 | 0.00% | 85.91% | 574.06 |
| [Novyn Qwen4-35B-A3B](results/q4.csv) | 113.65 GB | 174 | 89.69% | 400.89 | 1040.93 | 0.00% | 86.08% | 576.21 |
| [Jez-large](results/jez.csv) | 14.93 GB | 163 | 84.02% | 157.18 | 475.16 | 76.80% | 84.02% | 217.68 |
| [Jevstral 8B](results/jevstral.csv) | 18.02 GB | 157 | 80.93% | 83.51 | 255.88 | 78.87% | 80.93% | 139.16 |
| [Kev-4B](results/kev.csv) | 9.45 GB | 154 | 79.38% | 154.86 | 462.36 | 74.57% | 79.38% | 244.89 |
| [Intern-Decision-0.8B](results/intern.csv) | 1.71 GB | 147 | 75.77% | 47.77 | 139.70 | 75.77% | 75.77% | 86.63 |
| [Luddite Phi-4-mini](results/phi.csv) | 7.67 GB | 146 | 75.26% | 60.65 | 139.50 | 75.26% | 75.26% | 98.67 |
| [mgraz Glimmer 1.5](results/mgraz.csv) | 56.86 GB | 127 | 65.46% | 356.21 | 3087.20 | 0.00% | 56.36% | 1065.24 |
| [Luddite GPT-2 XL](results/gpt2.csv) | 3.13 GB | 88 | 45.36% | 22.34 | 66.41 | 45.36% | 45.36% | 67.20 |

## Mistral 5 Flash availability

[Mistral 5 Flash](https://docs.mistral.ai/models/mistral-5-flash) is an open-weight multimodal model under the Mistral 5 Ecosystem Open-Weight License. Its [13 published weight files](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29) total **258.27 GB**, beyond this Thor’s 122 GiB of unified memory. Only 24.1B of the 422.1B parameters are active per token. The [streaming test](MISTRAL5.md) keeps the complete quantized file on NVMe and caches a subset of experts in memory. We measured two GGUF conversions with ordinary next-token scores. The original checkpoint remains unmeasured. We found no compatible public decision head for this release as of December 20, 2026. Nemotron and Jevstral use the older Ministral 3 architecture.

Two other Ministral 3B releases use different deployment formats. [Kev-Ministral](https://huggingface.co/ai-ecoverse/kev-ministral) targets browser WebGPU and [ADM-1](https://huggingface.co/Aurley/ADM-1) ships with NF4 weights. We excluded both from the BF16 comparison.

## How to read these results

For the three-pass text and photo comparisons on December 20 and 22, 2026 (KST), one Thor in 120 W mode ran each model locally with PyTorch 2.9.0, CUDA 13.0, Transformers 5.27.1 and BF16 backbones. No paid inference was used. The timings include input preparation, any photo decoding, scoring and answer selection. Each question contributes the median of three timings to p50 and p95. Accuracy uses the first pass. Each model made the same selection on every repeat of a given item and input condition.

The three-pass tables report weights in decimal GB on disk, including any separate head or adapter. Runtime memory and temporary storage are additional. Both Novyn decision interfaces take text. Cloudflare Clef-2 takes text and images. The Novyn Qwen4 and Clef-2 checkpoints differ in 23 of 33 backbone files. Jez uses Google Gemma 4 E4B, Kev uses Qwen3.5, and Luddite adapts Microsoft Phi-4-mini and OpenAI GPT-2 XL. Jez and Luddite are community adaptations.

Public JevBench examples may overlap with training data. The results describe exact choices on these tasks. They give no measure of probability calibration or general chat quality.

### Reproduce the measurements

```bash
python3 replay.py verify results
# After preparing WORK with the linked guide, run on an idle Thor.
bash run-isolated.sh "$WORK" --check
bash run-isolated.sh "$WORK"
```

The first command checks the six published reruns without a GPU. The [step-by-step Thor commands](REPLAY.md) include the environment, downloads, isolation check, inference and verification.

Run `python report.py` on the [item-level results](results). The [protocol](METHOD.md) explains the adapters, denominators and timing. The [reproduction guide](REPRODUCE.md) links the pinned releases and commands. For text generation, see the [separate Qwen4 comparison](https://github.com/1eedaegon/qwen4/blob/7ecd03c9e4764811ed852925270fbfb95891d000/docs/MATCHED.md).

### External results

[Pinkmeme's GPT-OSS-20B decision model](https://huggingface.co/pinkmeme/gpt-oss-20b-decision/blob/36f0cbb309e1327b8472b729e401cff91a280119/reports/phase5b_g1_and_soup_eval.md) reports 89.27% on 1,938 JevBench slots under a different protocol. We did not run that checkpoint on Thor.
