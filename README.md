# Decision models on Jetson AGX Thor

December 20, 2026 (KST) · 120 W mode · one local model at a time · no paid inference

**Qwen4 with Novyn's decision head scored 203/231 (87.88%)** on public JevBench. Intern-Decision-0.8B had the shortest median latency among models that could answer all 231 items, at 49.08 ms. Qwen4's median was 421.10 ms. Every text model picked the same answer on each item across three shuffled passes.

All checkpoints used PyTorch 2.9.0, CUDA 13.0, Transformers 5.27.1 and BF16 backbones in process. The [protocol](METHOD.md) explains the remaining differences in rendering, model heads and scoring passes. [Reproduce the measurements](REPRODUCE.md) or run `python report.py` on the [item-level results](results). For serving throughput see [the separate Qwen4 comparison](https://github.com/1eedaegon/qwen4/blob/7ecd03c9e4764811ed852925270fbfb95891d000/docs/MATCHED.md).

## All 231 text questions

Each question counts once, including exact matches on ordinal ratings. The latency columns summarize each question's median across the three passes. They include formatting, tokenization, scoring and selection with CUDA synchronization at both ends.

| Model and observations | Easy /48 | Original /72 | Hard /111 | Correct /231 | Accuracy | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Novyn Qwen4-35B-A3B](results/q4.csv) | 48 | 68 | 87 | 203 | 87.88% | 421.10 | 2614.22 |
| [Jez-large, Google Gemma 4 E4B](results/jez.csv) | 48 | 70 | 64 | 182 | 78.79% | 169.50 | 1913.07 |
| [Kev-4B, Qwen3.5](results/kev.csv) | 48 | 67 | 57 | 172 | 74.46% | 161.93 | 1230.08 |
| [Intern-Decision-0.8B](results/intern.csv) | 48 | 58 | 61 | 167 | 72.29% | 49.08 | 424.24 |
| [Luddite, Microsoft Phi-4-mini](results/phi.csv) | 48 | 62 | 51 | 161 | 69.70% | 61.16 | 488.76 |

Jez answered two more original items correctly than Qwen4. Qwen4 answered 23 more hard items correctly than Jez. On the easy tier all five tied. These public items may have appeared in training. The scores measure selection accuracy on this corpus and say little about probability calibration.

### Paired differences on the same 231 questions

Each row counts questions answered correctly by only one member of the pair. The last column is a descriptive paired bootstrap interval in percentage points.

| Qwen4 compared with | Only Qwen4 correct | Only other correct | Difference, pp | 95% interval, pp |
|---|---:|---:|---:|---:|
| Jez | 30 | 9 | +9.09 | 3.90 to 14.29 |
| Kev | 38 | 7 | +13.42 | 8.23 to 19.05 |
| Intern | 45 | 9 | +15.58 | 9.52 to 21.65 |
| Phi | 50 | 8 | +18.18 | 12.12 to 24.24 |

## All six models on the same 194 questions

The [Luddite decision checkpoint based on OpenAI's GPT-2 XL](results/gpt2.csv) supports 1,024 positions. We excluded the 37 questions that exceed this limit under its tokenizer from all six rows. All 37 came from the hard tier. The five full-length models reuse the corresponding timed observations from the previous table.

| Model | Correct /194 | Accuracy | p50 ms | p95 ms |
|---|---:|---:|---:|---:|
| Novyn Qwen4 | 174 | 89.69% | 400.89 | 1040.93 |
| Jez-large | 163 | 84.02% | 157.18 | 475.16 |
| Kev-4B | 154 | 79.38% | 154.86 | 462.36 |
| Intern-Decision | 147 | 75.77% | 47.77 | 139.70 |
| Luddite Phi-4-mini | 146 | 75.26% | 60.65 | 139.50 |
| Luddite GPT-2 XL | 88 | 45.36% | 22.34 | 66.41 |

Jez and the Luddite checkpoints are community adaptations of their respective base models. The OpenAI row uses GPT-2 XL. [Pinkmeme's GPT-OSS-20B decision model](https://huggingface.co/pinkmeme/gpt-oss-20b-decision/blob/36f0cbb309e1327b8472b729e401cff91a280119/reports/phase5b_g1_and_soup_eval.md) reports 89.27% on 1,938 JevBench slots under a different protocol. That figure is external and we did not run that checkpoint here.

## What the image changes

We asked Intern-Decision-0.8B which half of each of 200 COCO photos contains the target's center. Adding the photo improved accuracy by **34.50 percentage points**. It corrected 79 answers and lost 10. The paired bootstrap interval was +26.50 to +42.50 points. Without a photo, the model always chose the first option, left.

| Input | Correct /200 | Accuracy | Left /106 | Right /94 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| [Description and photo](results/photo.csv) | 175 | 87.50% | 96 | 79 | 106.70 | 122.33 |
| [Description alone](results/blind.csv) | 106 | 53.00% | 106 | 0 | 43.46 | 43.98 |

This is a left/right adaptation of ImageJev box data. It does not evaluate bounding-box overlap. [Cloudflare Clef-2](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df) is another multimodal decision checkpoint based on Qwen4. The photo experiment here used Intern-Decision only.
