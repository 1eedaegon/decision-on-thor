# What was timed and scored

## One shared runtime

We used one Jetson AGX Thor in 120 W mode and ran one checkpoint at a time. The December 22, 2026 (KST) [isolated runs](ISOLATION.md) replace the December 20 Nemotron and Jevstral results. The other text and photo rows retain the original December 20 measurements. All measurements used the same runtime with PyTorch 2.9.0, CUDA 13.0, Transformers 5.27.1, BF16 backbones, four CPU threads and batch size one. Model-specific heads retain their released precision. The runner sets seed 42, disables TF32 matmul and cuDNN benchmarking, and runs inside inference mode. No hosted inference, HTTP server, generated answers or speculative decoding enter these measurements.

The unit is one decision, including vendor formatting, tokenization, host/device transfers, inference, probability conversion and selection. The clock starts after a CUDA synchronization and stops after a second synchronization. Image decoding is timed for photo requests. Model loading, file validation, the three warm-up decisions, grading and CSV writes are excluded. Each pass shuffles the corpus with Python's Random using seed 42, 43 or 44. The same item order applies across checkpoints within a pass. Each model stays loaded for its three passes. Clef-2 runs text, photo and description-only workloads in one process with three warm-ups per workload. Intern uses a fresh process for each workload.

The three observations for an item contribute one median time. The summary reports the median and nearest-rank 95th percentile across those item medians. The pass-level times expose variation within one process. They cannot estimate variation across server starts or devices. These are end-to-end adapter latencies. Token counts, operator implementations, number of scoring passes and calibration differ by design.

## Meeting a deadline

For each of the 250 ms and 1 s targets, count exact matches that finish within the limit, including ties at the boundary. Divide by **all** timed attempts across three passes. A wrong answer and a correct answer that arrives late both miss the target. These are illustrative budgets for interactive use. The runner lets every request finish. Network, queuing, cold starts and concurrent users would add time in an application.

The time spent per correct answer divides the total elapsed time for all attempts, including mistakes, by the number of correct responses. It estimates processing time per useful result across this mix of requests. It cannot predict how long a retry will take or whether a retry will fix a mistake.

## Storage

Weight size sums the released safetensors files and any separate trained head (including Jevstral’s head.pt) in decimal GB (10⁹ bytes). The [manifest](results/runtime.json) separates backbone, head and adapter sizes where applicable. Each row includes its entire base, even when storage can be shared. The figures exclude code, tokenizer files, temporary caches and runtime memory. The Qwen4 decision models use BF16 weights. The separate [generation study](https://github.com/1eedaegon/qwen4) uses an NVFP4 checkpoint.

## Text

We use all 48 easy, 72 original and 111 hard [public JevBench items](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets/public). Each item has one question. There are 139 choices, 74 binary decisions and 18 ordinal scores. Only the state, question, labels and identifier are available to the adapters. The target and other metadata are withheld. The input preserves choice criteria in source label order before vendor formatting. False and true map to no and yes, and scores use zero-based level indices. We require a finite distribution over exactly the allowed labels and select the largest probability. A tie goes to the lexicographically first label.

A hit requires an exact match, including the precise ordinal level. Accuracy uses the first pass. Later passes test repeatability. The paired difference uses 10,000 bootstrap samples of item-level hit differences with replacement and seed 42. Reported 95% intervals use the 2.5th and 97.5th percentiles. Items can share templates. The intervals are descriptive and do not account for training overlap, correlated questions or model selection.

### Muse Glimmer 1.5 and Ministral 3

* **Novyn Muse** uses [Meta's Apache-2.0 Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) with Novyn’s decision interface. We loaded the BF16 backbone locally under the common stack. The vendor’s full loader pins a different Transformers commit, so we used its tokenizer, renderer, head validation, forward helper and decoder with a local loader. All 255 FP32 rows must equal the selected native output rows. The template fixes the date to 2026-12-18 and sets low reasoning effort. One forward pass scores numeric option codes without generating reasoning tokens.
* **mgraz Glimmer** uses the released BF16 checkpoint and FP32 scorer. Eleven of twelve weight files match Meta's files byte for byte. A small ranking head replaces the vocabulary output. The model card describes transfer from INT4 training on 200 COPA examples. For each option we supply the vendor’s request and choice template, keeping string states intact and serializing structured states as compact UTF-8 JSON in source order. Binary and ordinal criteria follow the same order as the Luddite adapters. One request batches all choices. Token counts include repeated context and padding. The median time covers the full choice set.
* **NVIDIA Nemotron 3.5 Decision 8B** uses the published BF16 checkpoint, its bidirectional attention, and the default `state_sees_own_question` layout. We call `system_one` once per question. Binary answers expose a probability of yes and we use its complement for no. We use the full distribution for scores and choices.
* **Jevstral 8B** uses the stage 4 decision head and LoRA with Ministral 3 8B Base. The reference predictor merges in FP32 before casting to BF16. We call its encoder and scoring path directly to record token counts without tokenizing twice. Each request gets one calibrated probability vector with prefix reuse disabled.

An initial Glimmer load with automatic GPU preallocation stopped at our memory guard before warm-up. It contributed zero timed requests. For both completed Glimmer runs we disabled asynchronous weight loading, loaded on CPU and transferred the complete model to CUDA before warm-up. There was no CPU offload during inference. The two Ministral 3 models used their normal loading paths.

All four decision interfaces accept text in these tests. Glimmer's base model also accepts images. Both 8B models use the Ministral 3 architecture. Neither provides evidence for Mistral 5 Flash performance.

### Other adapters

* **Novyn Qwen4** uses the full BF16 backbone. The loader checks the released FP32 head against all 255 corresponding native output rows. It uses the release's tokenizer, renderer and decoder. The PLE embedding is on the CPU, backed by a file with each page touched before warm-up. The rest of the model uses CUDA, SDPA and grouped expert matrix multiplication. The optional MTP parameters are excluded. This is a local loader for the Thor environment. It does not reproduce the author's exact software stack.
* **Cloudflare Clef-2** uses the same BF16 loader and CPU placement for its own Qwen4 backbone. Its released processor and schema encoder prepare one question. The encoder sorts choice keys, renders true before false for binary questions and numbers ordinal levels from zero. The BF16 joint head scores the options in a single forward pass. The adapter applies FP32 softmax and maps option IDs back to the source labels. The longest input used 4,032 tokens under a 16,384-token cap. Only the first 10 of the 33 backbone files have matching SHA-256 digests across the Novyn base and Clef-2. The comparison measures two complete systems. It cannot isolate the effect of the decision head.
* **Jez-large** uses Gemma 4 E4B with the PyTorch backend, SDPA, the published calibration and no shared state. Its decider combines original and reversed option orders. Its timing includes both.
* **Kev-4B** uses the Qwen3.5 base and Kev adapter, SDPA and strict admission. Fused layers, prefix reuse and CUDA graphs are off.
* **Intern-Decision** uses its bundled decision engine, SDPA and trained decision marker. Kev and Intern both use the reference PyTorch implementations of causal convolution and gated delta updates where optimized kernels are unavailable.
* **Luddite Phi-4-mini** scores option letters at temperature 1.1. **Luddite GPT-2 XL** uses the released option head at temperature 1.75. Both use the vendor renderer and include a prompt length check. The latter has 1,024 positions. Before any timed request, the runner verifies exactly which items exceed this limit. The short-input comparison excludes these same 37 hard items for every model, leaving 48 easy, 72 original and 74 hard. Never compare the two denominators as if difficulty were unchanged.

## Images

All 200 COCO records in the [ImageJev box snapshot](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets/imagejev-box-v0.1) receive the same question with and without the photo.

> Which half of the photo contains the center of the bounding box for the target?

The state contains only the target description. The options are “Left half” and “Right half” in that order. A target is left if its normalized left and right coordinates sum to less than one. There are 106 left and 94 right targets. This adaptation tests left/right localization. It cannot establish accuracy on full bounding boxes, video or other image tasks.

The vision encoders in Intern and Clef-2 each supply one complete input patch per convolution. The patch kernel and stride match the patch dimensions. Each adapter reuses its model’s weights and bias in a flattened linear projection, with guards on shape, stride, padding, grouping and dilation. This avoids a slow 3D convolution on this build. Floating-point rounding can differ between the two kernels.

## Files

One CSV per checkpoint or image condition records pass number, one-based source item number, tier, kind, zero-based selected and gold option indices, option count, correctness, adapter-reported tokens and elapsed milliseconds. For images, item numbering follows COCO rows after filtering. The GPT-2 file retains original text item numbers. The report checks item order, count, option bounds, hits, timing and metadata agreement across runs. No photos, source prompts, checkpoint files or generated text are redistributed.

After measurement we also compared native Conv3d with the linear projection on COCO source items 1, 2, 3, 4, 50, 100, 150 and 200. For Intern, all eight selected labels agreed. Three left-option probabilities differed, with a maximum absolute difference of 0.01113. For Clef-2, all eight labels also agreed. All eight left-option probabilities differed, by up to 0.09358. These spot checks leave open the possibility of label changes elsewhere in the corpus. See [the observed runtime headers, file digests and projection checks](results/runtime.json).
