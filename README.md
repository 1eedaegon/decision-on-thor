# Decision models on Jetson AGX Thor

This repository measures local fixed-option decisions on a single NVIDIA Jetson AGX Thor. It covers a Qwen4 backbone with Novyn's decision head, Jez, Kev, Intern-Decision and the Luddite checkpoints based on Microsoft's Phi-4-mini and OpenAI's GPT-2 XL. The tests use open checkpoints and require no paid inference service.

Read the [measurement protocol](METHOD.md) and [reproduction guide](REPRODUCE.md). The [Qwen4 generation study](https://github.com/1eedaegon/qwen4/pull/1) measures separate serving workloads.
