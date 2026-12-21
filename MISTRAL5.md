# Mistral 5 on one Jetson AGX Thor

**Flash runs on one Thor with SSD streaming.** You need local storage for the full quantized file, but only a subset of its experts needs to be in memory at once. Among the Flash configurations we tried, Smallest with 8,000 slots had the lowest median latency (7.15 s) and read 19.36 GiB per decision on average. For a one-second deadline, resident Nano was the only Mistral 5 configuration to finish in time. It got 8 of 12 right.

**What the extra memory buys.** Going from 4,096 to 8,000 expert slots reduced median latency by 20.7% for Balanced and 19.0% for Smallest. Mean reads fell by 40.5% and 40.6%, respectively. All 12 decisions got faster in each pair. The recorded candidate scores and picks were identical within each pair. We tested the smaller cache first each time, so the differences may include run-order effects. The larger cache still read 258.00 GiB for Balanced and 232.27 GiB for Smallest over 12 requests, excluding startup and warm-up.

**Accuracy has a narrow meaning here.** The combined probability of all allowed answer letters was below 0.000001 on every request. These scores describe a choice forced among those tokens. Free generation could start with a different token. The results do not measure instruction following or the accuracy of a trained decision head.

## Forced-choice results

| Model | File GiB | Expert slots | Correct | Median ms | p95 ms | Correct by 1 s | Mean read GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Nano Best](results/mistral5/nano.json) | 54.49 | resident | 8/12 | 298.77 | 576.55 | 8/12 | 0.00 |
| [Flash Balanced](results/mistral5/balanced4096.json) | 147.41 | 4096 | 7/12 | 9173.39 | 12186.58 | 0/12 | 36.14 |
| [Flash Balanced](results/mistral5/balanced8000.json) | 147.41 | 8000 | 7/12 | 7278.78 | 10210.63 | 0/12 | 21.50 |
| [Flash Smallest](results/mistral5/smallest4096.json) | 133.75 | 4096 | 8/12 | 8835.47 | 13392.24 | 0/12 | 32.58 |
| [Flash Smallest](results/mistral5/smallest8000.json) | 133.75 | 8000 | 8/12 | 7154.07 | 12049.67 | 0/12 | 19.36 |

## Existing decision models on the same questions

These counts come from run 1 of the earlier JevBench measurements, filtered to the same 12 item numbers. The tasks, option order and answer keys match. The model interfaces, prompts, runtimes and precision differ. The counts show how this sample compares with the larger study. They cannot establish a speed ranking or estimate full-suite accuracy.

| Decision model | Correct |
|---|---:|
| [Nemotron 3.5 Decision 8B](results/nemotron.csv) | 12/12 |
| [Novyn Glimmer 1.5](results/muse.csv) | 12/12 |
| [Novyn Qwen4](results/q4.csv) | 12/12 |
| [Clef-2](results/clef.csv) | 12/12 |
| [Intern](results/intern.csv) | 11/12 |
| [Jevstral 8B](results/jevstral.csv) | 10/12 |

Always choosing the first option would give 3/12. A uniform random choice would average 3.5/12 given the number of options on each item.

## What the timings cover

These are general-purpose Mistral 5 Preview models. We use the ordinary language-model logits to select a single option. Timing starts before chat templating and tokenization and ends after prefill and candidate scoring. We serialize prompt payloads in advance and exclude checkpoint startup, prompt file I/O, a separate warm-up, conversation history and free-text generation. The test cannot predict the speed or quality of a model that generates a rationale, calls tools, or controls an app.

For each configuration a new process creates the engine, processes a separate warm-up item, then scores the same 12 prompts sequentially. The session is invalidated before each request. No KV prefix or conversation is reused. The expert cache can retain weights across requests in a process. We record one pass and count wrong answers in latency statistics. With 12 items the nearest-rank p95 is the maximum. One answer moves accuracy by 8.33 percentage points.

The driver uses the native Mistral chat format without requesting reasoning. It asks for a letter, verifies each candidate token round-trips, then selects the highest next-token log probability among A through the last permitted letter. A tie goes to the first option. Any probability assigned to non-letter tokens is ignored. The most likely unrestricted token can be different. The published log probabilities are raw values over the full vocabulary. They must not be read as calibrated confidence in the selected option.

We measure process storage reads as the change in Linux `/proc/self/io` `read_bytes` across each decision. Page-cache hits do not count as additional physical reads. This counter covers all storage reads attributed to that process and is not an expert-cache hit rate. Zero reads after warming up does not mean the file was never read. The resident Nano model also has a storage cost at startup.

## Workload and machine

* **Data.** [JevBench files and hashes](REPRODUCE.md#public-data). The [selector](mistral_pilot.py) sorts candidates within each tier and question type by the SHA-256 of `20261221:<item ID>`. It allows up to 10 options and at most 1,600 bytes of serialized cleaned input. The selected set contains four requests per tier, with seven categorical choices, three yes/no decisions and two ratings. The warm-up is the next unused easy categorical item. Scored prompts range from 76 to 330 tokens. Selection does not read answer keys.
* **Runtime.** December 21–22, 2026 (KST). Jetson AGX Thor, 122 GiB unified memory, 120 W mode, local NVMe. One CUDA device, CUDA 13.0, SM 11.0, four host threads, 2,048-token context and prefill limit. [DwarfStar revision dd23541](https://github.com/antirez/ds4/tree/dd23541a2df726dae82fbba1cbb4fb233a6e5f02) is separate from the Transformers runtime in the main tables. The tests use text only. No paid endpoint is involved.
* **Memory.** The active parameter count of an MoE is the work selected per token. Different tokens can route to different experts. [SSD streaming](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/docs/MISTRAL5.md#ssd-streaming-on-nano-and-flash) keeps a bounded set of routed experts in memory and fetches misses from the complete local GGUF. The cache budget counts expert slots. Bytes per slot vary by quantization. Startup and warm-up are reported separately below.
* **Comparability.** Nano and Flash have different architectures and precision. Compare cache sizes within the same Flash file to isolate the effect of cache capacity. Between the two Flash files the expert formats also change. Treat the small sample as a deployment check.

## Startup and memory

| Model | Expert slots | Resident GiB | Expert pool GiB | Total plan GiB | Startup ms | Warm-up ms | Warm-up read GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nano Best | resident | 51.37 | 0.00 | 52.19 | 18723.14 | 553.58 | 0.04 |
| Flash Balanced | 4096 | 16.76 | 27.56 | 45.76 | 6199.15 | 10946.99 | 52.12 |
| Flash Balanced | 8000 | 16.76 | 53.83 | 72.03 | 6760.26 | 10868.79 | 52.12 |
| Flash Smallest | 4096 | 16.76 | 24.61 | 42.81 | 6215.72 | 10120.08 | 47.12 |
| Flash Smallest | 8000 | 16.76 | 48.07 | 66.26 | 6579.72 | 10143.88 | 47.12 |

DwarfStar reports a memory plan for resident text weights, expert cache, KV and buffers. The actual process can use more memory. The plan excludes a separate mapped vision encoder (3.11 GiB Nano, 3.16 GiB Flash) and other system allocations. Startup covers engine opening and session creation. The warm-up processes one additional 130-token prompt. Allow time for both before serving requests.

[Run metadata and checksums](results/mistral5/runs.json) include the launch times in Korea, the GGUF digests and a digest of each result file. In each result row, `sha256` identifies the serialized user payload. `pick` and `gold` are zero-based option indices.

## Files used

These are [Nano GGUF](https://huggingface.co/antirez/mistral-5-nano-gguf/tree/f945e289c70ea361978573377000f3b740b55923) and [Flash GGUF](https://huggingface.co/antirez/mistral-5-flash-gguf/tree/d02b239a38304650b5715ed3ec2246b874b60889) conversions. The files include the image encoder. The [original Flash release](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29) uses a different format. None of the rows measures the original 258.27 GB checkpoint.

| Profile | File | GiB | SHA-256 |
|---|---|---:|---|
| Nano Best | `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf` | 54.49 | `e48b54426894d4eb86e13927a19609d6bfef94aacf197681c86a90a049e66d6b` |
| Flash Balanced | `NemoChonk-Flash-422B-A24B-Preview-Q8_0-Q2_K.gguf` | 147.41 | `83381daff64de58265787abe2f41cb5ce6aac0e5bd5daba342931fcb008ea470` |
| Flash Smallest | `NemoChonk-Flash-422B-A24B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf` | 133.75 | `82751e3a9b1fb5b5f7520e633ebb6ec414adb2e40539d7017aecdfc0e2b7e5f6` |

## Reproduce

Use Python 3.10 or later and a Linux CUDA 13 development shell with a C compiler and Make. Set `DATA` to the directory containing the three JevBench input files and `MODEL` to the absolute path of one verified GGUF. Use each file separately. Run the following from this repository.

```bash
set -eu
export STUDY="$PWD"
git clone https://github.com/antirez/ds4.git "$DATA/ds4"
git -C "$DATA/ds4" checkout --detach dd23541a2df726dae82fbba1cbb4fb233a6e5f02
make -j4 -C "$DATA/ds4" -f Makefile -f "$STUDY/mistral.mk" CUDA_ARCH=sm_110 mistral-score
cd "$DATA"
export PYTHONPATH="$STUDY"
python3 -m mistral_pilot > prompts.tsv
```

Set `PROFILE` to `nano`, `balanced` or `smallest` for the current file. Use an idle device with enough memory. Keep the original files and generated prompts private. The runner receives only candidate counts and prompt content.

```bash
case "$PROFILE" in
  nano) slots=0 ;;
  balanced|smallest) slots="4096 8000" ;;
  *) exit 2 ;;
esac
for n in $slots
do
  ./ds4/mistral-score "$MODEL" "$n" < prompts.tsv > "$PROFILE-$n.raw" 2> "$PROFILE-$n.log"
  python3 -m mistral_pilot --raw "$PROFILE-$n.raw" > "$PROFILE-$n.json"
done
```

Before measuring a new configuration the original run released system caches on the dedicated benchmark host. The commands above do not clear system-wide caches. Filesystem caching, concurrent GPU users, SSD speed and temperature can change observed latency and read volume.
