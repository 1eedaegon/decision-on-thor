# Decision models on Jetson AGX Thor

## At a glance

**Novyn got the most text decisions right** (203/231). **Intern was the smallest and fastest** on the full set (1.71 GB, 49 ms median). With a one-second deadline, both answered 72.29% of requests correctly.

### Text decisions · 231 questions

| Model | Weights | Accuracy | Median ms | p95 ms | Correct within 1 s |
|---|---:|---:|---:|---:|---:|
| [Novyn Qwen4-35B-A3B](results/q4.csv) | 113.65 GB | 87.88% | 421.10 | 2614.22 | 72.29% |
| [Cloudflare Clef-2](results/clef.csv) | 113.87 GB | 86.15% | 419.07 | 2758.53 | 72.15% |
| [Jez-large](results/jez.csv) | 14.93 GB | 78.79% | 169.50 | 1913.07 | 70.56% |
| [Kev-4B](results/kev.csv) | 9.45 GB | 74.46% | 161.93 | 1230.08 | 68.40% |
| [Intern-Decision-0.8B](results/intern.csv) | 1.71 GB | 72.29% | 49.08 | 424.24 | 72.29% |
| [Luddite Phi-4-mini](results/phi.csv) | 7.67 GB | 69.70% | 61.16 | 488.76 | 69.70% |

### Finding a target in a photo · 200 left/right questions

**Clef-2 got nine more photos right** than Intern. Intern returned a decision in 107 ms at the median and Clef-2 took 649 ms.

| Model | Weights | Accuracy | Median ms | p95 ms | Correct within 1 s |
|---|---:|---:|---:|---:|---:|
| [Cloudflare Clef-2](results/clef_photo.csv) | 113.87 GB | 92.00% | 648.66 | 725.30 | 92.00% |
| [Intern-Decision-0.8B](results/photo.csv) | 1.71 GB | 87.50% | 106.70 | 122.33 | 87.50% |

## Results by deadline

How often does a request finish **both correctly and on time**? Every attempt counts, including mistakes and late answers. The last column divides total processing time by the number of correct answers, so mistakes also cost time.

| Text model | Correct by 250 ms | Correct by 1 s | Total ms per correct answer |
|---|---:|---:|---:|
| [Jez-large](results/jez.csv) | 64.50% | 70.56% | 579.01 |
| [Intern-Decision-0.8B](results/intern.csv) | 63.64% | 72.29% | 172.32 |
| [Luddite Phi-4-mini](results/phi.csv) | 63.49% | 69.70% | 196.93 |
| [Kev-4B](results/kev.csv) | 62.63% | 68.40% | 479.27 |
| [Novyn Qwen4-35B-A3B](results/q4.csv) | 0.00% | 72.29% | 977.72 |
| [Cloudflare Clef-2](results/clef.csv) | 0.00% | 72.15% | 1076.95 |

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
| [Novyn Qwen4-35B-A3B](results/q4.csv) | 48 | 68 | 87 | 203 | 87.88% | 421.10 | 2614.22 |
| [Cloudflare Clef-2](results/clef.csv) | 48 | 70 | 81 | 199 | 86.15% | 419.07 | 2758.53 |
| [Jez-large](results/jez.csv) | 48 | 70 | 64 | 182 | 78.79% | 169.50 | 1913.07 |
| [Kev-4B](results/kev.csv) | 48 | 67 | 57 | 172 | 74.46% | 161.93 | 1230.08 |
| [Intern-Decision-0.8B](results/intern.csv) | 48 | 58 | 61 | 167 | 72.29% | 49.08 | 424.24 |
| [Luddite Phi-4-mini](results/phi.csv) | 48 | 62 | 51 | 161 | 69.70% | 61.16 | 488.76 |

### Where the models disagree

These counts show how often only one model in each pair got the question right. The difference is Novyn's accuracy minus the other model's accuracy, in percentage points. The 95% intervals use paired resampling.

| Compared with Novyn | Only Novyn correct | Only other correct | Difference | 95% interval |
|---|---:|---:|---:|---:|
| Cloudflare Clef-2 | 13 | 9 | +1.73 | -2.16 to +5.63 |
| Jez-large | 30 | 9 | +9.09 | +3.90 to +14.29 |
| Kev-4B | 38 | 7 | +13.42 | +8.23 to +19.05 |
| Intern-Decision-0.8B | 45 | 9 | +15.58 | +9.52 to +21.65 |
| Luddite Phi-4-mini | 50 | 8 | +18.18 | +12.12 to +24.24 |

Novyn led Clef-2 by four answers overall. Their interval includes zero, so this sample leaves the direction of the difference uncertain.

## What the photo changes

For each COCO description the model chooses whether the center of the target lies in the left or right half of the image. We also asked each question without its photo. This measures left/right localization only. Always picking left scores 53%, which is what Intern did without photos.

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

## All seven models on the same 194 questions

The Luddite decision model built on OpenAI GPT-2 XL supports 1,024 positions. Its tokenizer puts 37 hard questions over that limit. This table excludes them from every row and reuses the remaining observations. The shorter set changes both difficulty and latency.

| Model | Weights | Correct /194 | Accuracy | p50 ms | p95 ms | Correct by 250 ms | Correct by 1 s | Total ms per correct answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Cloudflare Clef-2](results/clef.csv) | 113.87 GB | 175 | 90.21% | 400.76 | 1109.59 | 0.00% | 85.91% | 574.06 |
| [Novyn Qwen4-35B-A3B](results/q4.csv) | 113.65 GB | 174 | 89.69% | 400.89 | 1040.93 | 0.00% | 86.08% | 576.21 |
| [Jez-large](results/jez.csv) | 14.93 GB | 163 | 84.02% | 157.18 | 475.16 | 76.80% | 84.02% | 217.68 |
| [Kev-4B](results/kev.csv) | 9.45 GB | 154 | 79.38% | 154.86 | 462.36 | 74.57% | 79.38% | 244.89 |
| [Intern-Decision-0.8B](results/intern.csv) | 1.71 GB | 147 | 75.77% | 47.77 | 139.70 | 75.77% | 75.77% | 86.63 |
| [Luddite Phi-4-mini](results/phi.csv) | 7.67 GB | 146 | 75.26% | 60.65 | 139.50 | 75.26% | 75.26% | 98.67 |
| [Luddite GPT-2 XL](results/gpt2.csv) | 3.13 GB | 88 | 45.36% | 22.34 | 66.41 | 45.36% | 45.36% | 67.20 |

## How to read these results

On December 20, 2026 (KST), one Thor in 120 W mode ran each model locally with PyTorch 2.9.0, CUDA 13.0, Transformers 5.27.1 and BF16 backbones. No paid inference was used. The timings include input preparation, any photo decoding, scoring and answer selection. Each question contributes the median of three timings to p50 and p95. Accuracy uses the first pass. All 11 conditions produced the same selection for every item across three shuffled passes.

Weights are decimal GB on disk, including any separate head or adapter. Runtime memory and temporary storage are additional. Novyn's released decision interface takes text. Cloudflare Clef-2 takes text and images. Their Qwen4-35B-A3B checkpoints differ in 23 of 33 backbone files. Jez uses Google Gemma 4 E4B, Kev uses Qwen3.5, and Luddite adapts Microsoft Phi-4-mini and OpenAI GPT-2 XL. These are community decision models.

Public JevBench examples may overlap with training data. The results describe exact choices on these tasks. They give no measure of probability calibration or general chat quality.

### Reproduce the measurements

Run `python report.py` on the [item-level results](results). The [protocol](METHOD.md) explains the adapters, denominators and timing. The [reproduction guide](REPRODUCE.md) links the pinned releases and commands. For text generation, see the [separate Qwen4 comparison](https://github.com/1eedaegon/qwen4/blob/7ecd03c9e4764811ed852925270fbfb95891d000/docs/MATCHED.md).

### External results

[Pinkmeme's GPT-OSS-20B decision model](https://huggingface.co/pinkmeme/gpt-oss-20b-decision/blob/36f0cbb309e1327b8472b729e401cff91a280119/reports/phase5b_g1_and_soup_eval.md) reports 89.27% on 1,938 JevBench slots under a different protocol. We did not run that checkpoint on Thor.
