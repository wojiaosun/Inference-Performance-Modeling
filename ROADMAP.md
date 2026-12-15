# Inference performance modeling · 开发路线图

[Overview](README.md) · [中文设计与公式](docs/design.zh-CN.md) · [MoE measurement contract](docs/methodology.md)

## MoE track · 当前交付与下一步

[完整推导与验收数据](docs/moe-throughput-plan.zh-CN.md) · [Local dashboard](README.md) · [Tests](tests/test_modeling.py)

| Stage | Delivered | Remaining validation |
| --- | --- | --- |
| M0–M1 | Uniform top-k, Qwen3 MoE projection, KV, FFN and LM head costs | Trace-driven active sets and runtime memory |
| M2–M3 | TP/EP/DP layouts, KV replication, per-lane dispatch and combine, ring bytes | Rank skew, collectives and overlap on hardware |
| M4 | Three SXM profiles, per-node egress and per-device local traffic | Physical fabric, NIC contention and pipeline schedules |
| M5–M6 | Planned | Shared experts, MLA, quantization, prefill and online serving |
| M7 | CLI and web batch sweep, layout ranking and JSON export | Measured validation, Pareto search and shortlist regret |

**Next experiment** — Feed the two-rank fixture into the general cost engine. Preserve source rank, activation co-occurrence and per-rank compute. Compare the slowest-rank projection with the current uniform mean for a fixed layout.

## Wider engineering roadmap

The milestones follow the prediction chain. Each stage exports intermediate results so errors can be isolated before they reach a serving recommendation. Checkmarks denote runnable examples or implemented subsets.

## v0.1 · Independent inputs and static accounting / 独立配置与静态分析

- [x] Add a BF16 Qwen3 MoE cost engine with CLI, browser dashboard and exportable layout comparisons.

- [x] Separate model, hardware, workload, parallel plan and communication parameters in the [dense example](examples/dense).
- [x] Check four hand-computable [MoE routing matrices](examples/two-ranks.json).
- [ ] Normalize dense and MoE model configs. Define units and validation errors. Export per-layer FLOPs, weights, activations, KV and workspace.
- [ ] Add four ranks on two nodes to distinguish remote-rank traffic from cross-node traffic.

**验收**　复现八卡示例和路由矩阵，检查收发守恒。只改通信带宽时权重和 KV 结果必须不变。给出不支持的分片与容量不足的具体原因。

## v0.2 · Parallel planner and fabric / 并行映射与通信模型

- [x] Estimate regular TP/EP/DP groups and same-node vs cross-node traffic.
- [ ] Materialize TP, PP, DP, attention DP and EP groups, pipeline stages, expert ownership and optional replication.
- [ ] Emit AllReduce, AllGather, ReduceScatter, All-to-All and P2P requests. Map them to a topology and compare ring and hierarchical plans.
- [ ] Compare contiguous, random and co-activation-aware placement on held-out routing windows.

**验收**　同一逻辑通信图更换链路时，消息语义不变。核对每个 Rank 的分片、发送矩阵、跨节点流量和最忙链路，展示一个放置策略失效的窗口。

## v0.3 · Calibrated costs / 单算子及通信校准

- [ ] Separate roofline bounds from measured curves for GEMM, grouped GEMM, GQA, MLA, dispatch and combine.
- [ ] Index results by device, topology, kernel, backend version, dtype and shape. Add a second hardware profile with explicit calibration coverage.

**验收**　在留出形状上与带宽基线比较，发布中位数和 P95 误差、测量方差及外推标记。无实测数据的平台保留理论估计标签。

## v0.4 · Execution graph and trace alignment / 执行图与误差定位

- [ ] Schedule stream dependencies, CPU launch gaps, pipeline bubbles and concurrent SM, HBM and fabric demand.
- [ ] Align simulated events and Torch Profiler by step, layer and rank. Export predicted and observed critical paths.

**验收**　核对串行与理想重叠参照，保留未匹配事件和误差残差。用一次受控干预验证端到端收益。

## v0.5 · Serving simulation / 服务仿真

- [ ] Replay arrivals, continuous batches, chunked prefill, cache pressure, preemption and disaggregated KV transfers.
- [ ] Compare colocated and disaggregated pools under matched hardware and workload budgets.

**验收**　对照真实服务报告 TTFT、TPOT 分布、吞吐、SLO Goodput、拒绝率和单位成本，分别核验排队与执行时间。

## v1.0 · Configuration search / 自动优化与对外接口

- [ ] Search layouts, precision, microbatches, placement and pool ratios. Export feasibility reasons and Pareto points.
- [ ] Provide versioned cost files, a Python API, CLI and reports for topology, critical path and prediction errors.

**验收**　对小规模穷举网格公布预测排序、前三候选损失和搜索耗时。让协同设计工具可以离线读取成本文件，让调度实验可以替换服务时间模型。

**[Regression test / 回归测试](examples/dense/test_compare.py)**　保持八卡配置不变，将有效带宽从 200 改为 100 GB/s。仅带宽项应翻倍，启动项、通信量、权重和 KV 均不变。
