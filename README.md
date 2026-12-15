# Inference-Performance-Modeling

[简体中文](README.zh-CN.md) · [Roadmap](ROADMAP.md) · [Measurement notes](docs/methodology.md) · [Design notes in Chinese](docs/design.zh-CN.md)

**How fast could a MoE model decode at this batch size, and which resource limits it?** Compare layouts on the same global workload before spending GPU time. The Python CLI and local dashboard share one analytical engine.

## Run it locally

Python 3.10+ and a modern browser. No packages, GPU, model weights or external services are needed.

```sh
python3 serve.py
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/). Import a compatible Qwen3 MoE config, choose the GPU and topology, then select a table row or a point on the batch curve. Export the run, inputs, candidate layouts and estimates as JSON.

![Local MoE dashboard showing throughput, resource limits and parallel layouts](docs/dashboard.png)

```sh
python3 -m modeling
python3 -m modeling --model configs/qwen3-30b-a3b.json --run configs/decode.json --json
python3 -m unittest discover -s tests -v
```

**Scope** — One BF16 decode token per sequence with a fixed cache length. The [sample model](configs/qwen3-30b-a3b.json) uses the architecture fields from [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json). The parser requires unquantized, untied, fully routed Qwen3 MoE layers with full attention. Available [GPU profiles](configs/hardware.json) use [A100](https://www.nvidia.com/en-us/data-center/a100/), [H100](https://www.nvidia.com/en-us/data-center/h100/) and [H200](https://www.nvidia.com/en-us/data-center/h200/) SXM specifications, with dense BF16 peaks and decimal GB. Interconnect rates in [decode.json](configs/decode.json) are editable assumptions in GB/s.

## Read a result

- For one H100 SXM, batch 32 and 2,048 cached tokens, uniform top-8 routing touches an expected 111.77 of 128 experts per layer. The model reads 47.153 GiB of routed weights, 2.291 GiB of other projection weights and 6 GiB of KV. At peak HBM bandwidth this gives **17.771 ms and about 1,801 output tokens/s**.
- For the eight-GPU default the engine ranks 10 layouts at batch 32. TP4 × EP2 leads this analytical comparison at **13,018 tokens/s**. TP stays inside a node, EP shards experts and splits the attention batch, and DP replicates that group. The total device count is TP × EP × DP. Router, embedding and LM head are replicated. KV heads replicate when TP exceeds the KV head count.
- The time floor is the largest of compute, HBM, local injection and node egress times at mean load. Memory checks include the next KV token and a configurable reserve. No kernel calibration, link startup, imbalance, activation traffic, contention or queueing is included. The results are optimistic scenario estimates. A candidate may still fail to fit or lose on real hardware.

## MoE implementation plan

| Milestone | Progress | Next check |
| --- | --- | --- |
| M0 · Expert layer | Uniform top-k occupancy, FLOPs and weight bytes | Extend to skew and measured routes |
| M1 · Whole model | Qwen3 MoE BF16 decode and memory filter | Match more architectures and runtime allocations |
| M2 · Parallelism | TP, independent DP and attention DP with EP | Compare per-rank traces |
| M3 · Communication | Mixed layouts, ring reductions and dispatch/combine | Measure backend startup and overlap |
| M4 · Hardware | Three GPU profiles and node bandwidth scenarios | Calibrate topology and pipeline stages |
| M5 · Model variants | Planned | MLA, dense prefix layers, shared experts, quantization |
| M6 · Serving | Planned | Prefill, continuous batching, TTFT, TPOT and goodput |
| M7 · Validation | Batch sweep and layout ranking available | Validate shortlist regret and profiler gaps |

[Detailed derivations and checkpoints (中文)](docs/moe-throughput-plan.zh-CN.md) · [Roadmap](ROADMAP.md)

## Earlier reference experiments

The five files below are the original dense teaching example. For the MoE dashboard, edit [configs](configs) and inspect the [modeling package](modeling).

## Separate the inputs before predicting time

| Component | Inputs | Responsibility |
| --- | --- | --- |
| [Model](examples/dense/model.json) | Layers, attention heads, GQA/MLA, dense or routed FFN, top-k, precision | Derive logical tensors, FLOPs and storage |
| [Hardware](examples/dense/hardware.json) | GPU/NPU SKU, compute by dtype, HBM, local and inter-node fabric | Supply capacity limits and physical paths |
| [Parallel plan](examples/dense/parallel.json) | TP, PP, DP, EP, attention DP, rank groups, expert placement | Derive per-rank work and collective requests |
| [Communication](examples/dense/communication.json) | Payloads, algorithms, paths, startup, effective bandwidth and contention | Price each transfer independently of the placement policy |
| [Workload](examples/dense/workload.json) | Prompt and output lengths, active sequences, arrivals, routing traces | Establish shapes for prefill and decode |
| Execution and serving | Kernel backends, dependencies, overlap, continuous batching, prefill/decode pools | Compute a critical path, queues, TTFT, TPOT and goodput |

## Experiment 1 · Eight GPUs, two layouts

Run the [dense example](examples/dense/compare.py) from the repository root. It models one decode step for 64 sequences with 4,096 cached tokens each, 32 GQA/SwiGLU blocks and eight H100 SXM GPUs on one hypothetical host.

```sh
python3 examples/dense/compare.py
```

| Per rank | TP8 × DP1 | TP4 × DP2 |
| --- | ---: | ---: |
| Block projection weights | 1.625 GiB | 3.250 GiB |
| Existing KV cache | 4 GiB | 4 GiB |
| One weight read at peak HBM bandwidth | 0.521 ms | 1.042 ms |
| Bytes sent in 64 ring all-reduces | 56 MiB | 24 MiB |
| Illustrative serial collective time | 1.190 ms | 0.510 ms |

Halving TP doubles local weight storage. Doubling DP halves the local batch, offsetting the extra KV heads per rank. Both the reduction group and its payload shrink. The [NVIDIA H100 specification](https://www.nvidia.com/en-us/data-center/h100/) supplies peak HBM bandwidth. Ring parameters are hypothetical. Neither estimate establishes end-to-end latency.

## Experiment 2 · Fixed expert load, different routes

Consider a top-2 mixture-of-experts layer with four experts and two ranks on separate nodes. Each rank starts with two tokens. Both ranks see the same two routing choices within a trace.

| Routing choices on each rank | Rank 0 owns A, B • Rank 1 owns C, D | Rank 0 owns A, C • Rank 1 owns B, D |
| --- | ---: | ---: |
| Paired — {A, B} then {C, D} | **2** remote copies | 4 remote copies |
| Split — {A, C} then {B, D} | 4 remote copies | **2** remote copies |

Every expert receives two tokens. Every rank processes four expert assignments. **The better placement flips** because different experts are selected together. An expert histogram loses that information.

For the top-left cell, rank 0 processes its first token locally and sends its second token once to rank 1, where both C and D can use it. Rank 1 does the reverse. That gives two remote activation copies across the entire step.

### Reproduce the table

From the repository root, run:

```sh
python3 examples/check_example.py
```

```text
paired  AB_CD  2 remote copies  [[0, 1], [1, 0]]
paired  AC_BD  4 remote copies  [[0, 2], [2, 0]]
split   AB_CD  4 remote copies  [[0, 2], [2, 0]]
split   AC_BD  2 remote copies  [[0, 1], [1, 0]]
```

The [fixture](examples/two-ranks.json) counts one activation per token per distinct remote rank during dispatch. Rows are senders and columns are receivers. This is a logical traffic model. Actual wire bytes and latency depend on the backend, message sizes and overlap. See [what changes under other dispatch rules](docs/methodology.md).

## From estimates to deployment decisions

1. **Static analysis and prediction.** Derive per-rank weights, KV, workspace and roofline bounds. Calibrate GEMM, attention and collective times against microbenchmarks.
2. **Execution and serving.** Account for overlap, pipeline bubbles and queues. Compare colocated and disaggregated prefill/decode using tail latency and SLO-qualified goodput.
3. **Validation and optimization.** Align predicted events with Torch Profiler, explain exposed waits and test counterfactual changes to bandwidth, EP and batching. Measure how close the best shortlisted plan comes to the exhaustive winner.

[Release criteria](ROADMAP.md) · [MoE measurement contract](docs/methodology.md)

## Related projects

- [Agent-Inference-Scheduling](https://github.com/wojiaosun/Agent-Inference-Scheduling) — schedule multi-turn agent inference
- [Model-System-CoDesign](https://github.com/wojiaosun/Model-System-CoDesign) — explore model architecture and deployment trade-offs

Each project has its own release cycle. This example runs independently of the other repositories.
