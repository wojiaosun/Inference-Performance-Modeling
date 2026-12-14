# Roadmap · 开发路线图

[English overview](README.md) · [中文介绍](README.zh-CN.md) · [Measurement notes](docs/methodology.md)

**First user** — An inference engineer with a token-to-expert trace who needs to decide which placements to run on a cluster. The first release should work on a laptop.

**首版目标**　输入一次真实或合成的路由记录，对比不同专家放置下的跨节点流量及负载。无需多卡集群即可复现结果。

## v0.1 · Trace to traffic / 从路由到通信矩阵

- [x] Publish a two-rank counterexample with four independently checkable matrices.
- [ ] Define a versioned input format for steps, layers, source ranks, expert IDs, placements and node mappings.
- [ ] Validate IDs, top-k and ownership. Test empty ranks, local-only traffic, shared destinations and asymmetric traffic.
- [ ] Build a CPU reference implementation. Export expert counts, sender × receiver matrices, inter-node copies and busiest ranks as JSON.
- [ ] Provide a single comparison command and an example report for two placements.

**Release gate / 验收** — Both example rankings must match the fixture. Sum of sends must equal sum of receives. A second fixture with multiple ranks per node must distinguish same-node traffic from cross-node traffic. Malformed data should point to the failing step and layer.

## v0.2 · Placement under changing traffic / 放置策略与负载变化

- [ ] Add contiguous and seeded random baselines, then a placement heuristic using expert co-activation.
- [ ] Keep expert capacity per rank fixed. Report load imbalance and busiest links alongside total copies.
- [ ] Tune on early windows and test on later ones. Include a workload shift that reverses the best placement.

**Release gate / 验收** — Publish a reproducible comparison with seeds, constraints, window boundaries and at least one case where the heuristic loses. Report both traffic and compute imbalance.

## v0.3 · Predict and validate latency / 延迟建模与实测校准

- [ ] Measure grouped GEMM, dispatch and combine separately on one documented platform.
- [ ] Capture per-rank timing, message sizes, backend version, precision and overlap assumptions.
- [ ] Fit on a subset of configurations. Compare predictions with held-out runs and a simple bandwidth baseline.
- [ ] Evaluate a top-3 shortlist against exhaustive measurement on a small grid.

**Release gate / 验收** — Publish reproducible measurements, median and P95 absolute percentage error, ranking correlation and shortlist regret. Explain the largest misses. Keep unsupported hardware explicitly uncalibrated.

## v0.4 · Dense baseline and cost interface / Dense 基线与成本接口

- [ ] Extend the grouped GEMM model with a dense FFN reference. Report FLOPs, minimum weight traffic, arithmetic intensity and roofline bounds separately from fitted latency.
- [ ] Define a versioned file format for shape, parallel layout, precision, topology and routing assumptions. Return units, component costs and calibration provenance.
- [ ] Add a minimal offline consumer and compatibility tests for unsupported schema versions.

**Release gate / 验收** — Match a hand-calculated dense layer and a routed layer. Preserve the distinction between analytical bounds and measured time. Allow other projects to consume a frozen result without importing this repository.

## v0.5 · Explain prediction errors / 预测误差归因

- [ ] Align a predicted execution graph with a sanitized profiler trace using layer, step and rank identifiers.
- [ ] Separate waiting on dependencies, exposed communication and overlapping kernels. Record unmatched events and the unexplained residual.
- [ ] Test one proposed optimization against a controlled run on the same workload.

**Release gate / 验收** — Publish a trace comparison with observed and predicted step time, a critical path and an independently measured intervention. Avoid adding overlapping kernel durations or claiming causal effects without a control.

## First contribution / 首个开发任务

Add a four-rank fixture with ranks 0 and 1 on one node and ranks 2 and 3 on another. Route one token from rank 0 to experts on ranks 1 and 2. Expect two remote-rank copies, exactly one cross-node copy and zero sends from the other three ranks. This catches implementations that treat all remote traffic as inter-node traffic.
