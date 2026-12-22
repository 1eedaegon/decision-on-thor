# What changed when the other model services stopped?

On December 22, 2026 (KST) we repeated six runs on the same Jetson AGX Thor with both other GPU inference services stopped. All 1,386 JevBench answers matched the earlier selections. Decision Index and WorkflowEvals also retained their item scores. The [main tables](README.md) use the isolated results. The [earlier files](https://github.com/1eedaegon/decision-on-thor/tree/deade52cb48990b76610d8b46a662ff36d114857/results) remain available for audit.

## User-visible differences

| Model and task | Old median ms | New median ms | Old p95 ms | New p95 ms | Old correct by 1 s | New correct by 1 s |
|---|---:|---:|---:|---:|---:|---:|
| Nemotron · JevBench | 107.54 | 107.70 | 998.46 | 1000.40 | 612/693 | 613/693 |
| Jevstral · JevBench | 83.28 | 84.90 | 872.94 | 885.06 | 525/693 | 525/693 |
| Intern · Decision Index | 191.33 | 184.83 | 1911.43 | 1722.80 | 124/408 | 124/408 |
| Nemotron · Decision Index | 446.19 | 448.71 | 5510.79 | 5530.50 | 231/408 | 230/408 |
| Intern · WorkflowEvals | 738.22 | 738.74 | 11050.34 | 11057.47 | — | — |
| Nemotron · WorkflowEvals | 2098.83 | 2104.03 | 59368.58 | 59443.05 | — | — |

JevBench uses the median of three times per question for latency and all 693 attempts for deadlines. Decision Index requires all fields of a request to match and uses one pass. WorkflowEvals pools the 96 case times per model across four different workflows. The [separate workflow results](CLEF_EVALS.md#workflowevals) retain the individual policy and action metrics. A one-second target for a single decision does not describe these multi-step cases.

The runs occurred on different days. We did not replay the original background traffic. The changes include normal run-to-run variation and cannot isolate the cost of a resident model. For example, Nemotron moved from just below to just above one second at p95, even as one more attempt was correct by the deadline. Those statistics use different denominators.

## Checks during the reruns

| Model and task | GPU checks | Checks with outside compute | Min available GiB | Peak GPU % | Peak GPU °C | Peak input W |
|---|---:|---:|---:|---:|---:|---:|
| Nemotron · JevBench | 209 | 0 | 79.04 | 98 | 70.88 | 147.38 |
| Jevstral · JevBench | 164 | 0 | 79.60 | 98 | 75.47 | 152.24 |
| Intern · Decision Index | 201 | 0 | 102.71 | 98 | 67.31 | 123.22 |
| Nemotron · Decision Index | 547 | 0 | 79.66 | 98 | 81.09 | 170.61 |
| Intern · WorkflowEvals | 260 | 0 | 102.18 | 98 | 73.00 | 129.91 |
| Nemotron · WorkflowEvals | 1309 | 0 | 78.59 | 98 | 80.84 | 176.04 |

The device stayed in 120 W mode. [NVIDIA SMI](https://docs.nvidia.com/deploy/nvidia-smi/index.html) reported no compute processes before each job. A separate monitor sampled process ownership, utilization and system memory roughly once per second. It would stop the run on a foreign compute process, more than one compute PID or less than 8 GiB available. Graphical desktop clients are outside the compute list. A process shorter than the sampling interval could go undetected.

[Tegrastats](https://docs.nvidia.com/jetson/archives/r38.2/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html) provided GPU temperature and the instantaneous board VIN reading. The 120 W setting is a power mode. Peak board input includes other components and can exceed that number. Samples include model loading and warm-up. Minimum available memory covers the whole system. See [timestamps, sample counts and checksums](results/isolation.json).

## Repeating the check

Run `python3 replay.py verify results` from the repository root to check the six published reruns without a GPU. The [step-by-step Thor commands](REPLAY.md) include the environment, downloads, isolation check, inference and verification.

1. Verify the [pinned data and model files](REPRODUCE.md) before stopping other jobs. Keep the same precision, request order, batch size, warm-ups and model-specific preprocessing.
2. Start with no GPU compute clients and check again before each fresh process. We released filesystem caches between jobs on the benchmark host. We kept the model loaded between passes of the same text benchmark.
3. Record compute PIDs and check that each belongs to the benchmark process group. Sample GPU utilization, available memory, temperature and board input until the process exits. Reject a run if another workload appears.
4. Compare item order, keys and outcomes with the earlier records. Recompute times and deadlines from the new observations only. The [pilot runners](CLEF_EVALS.md) use a separate protocol from the three-pass text benchmark.

The December 20 rows for other models keep their original measurements. These process samples apply only to the six rows above.
