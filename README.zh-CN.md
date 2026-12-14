# Inference-Performance-Modeling

[English](README.md) · [开发路线图](ROADMAP.md) · [测量方法](docs/methodology.md) · [技术设计与实验](docs/design.zh-CN.md)

**给定模型、硬件和请求负载，哪些并行与部署方案值得上机？实测偏离预测时，差距来自哪里？**

项目目标是建立可解释的 Dense 与 MoE 推理性能模型。从一次 Prefill 或 Decode 的算子开销出发，逐步预测多卡执行时间、在线服务延迟和单位成本，最后用实测检验优化建议。

**目前可跑**　两个纯 Python 示例分别检查 Dense 分片开销与 MoE 路由。下表是目标设计。通用配置导入、执行仿真、Profiler 对齐和自动搜索见[开发路线](ROADMAP.md)。

## 哪些因素可以独立替换？

| 模块 | 独立描述的内容 | 回答的问题 |
| --- | --- | --- |
| [模型配置](examples/dense/model.json) | 层数、头数、GQA/MLA、Dense FFN、专家数、Top-K、权重和 KV 精度 | 完整模型产生哪些张量、计算和存储需求？ |
| [硬件与拓扑](examples/dense/hardware.json) | 具体 GPU/NPU 型号、精度对应算力、HBM、卡间互联和跨节点链路 | 放得下吗？哪些资源限制速度？ |
| [并行策略](examples/dense/parallel.json) | TP、PP、DP、EP、Attention DP、专家放置与 Rank 分组 | 每张卡持有哪些权重、处理哪些 token、发出哪些通信？ |
| [通信开销](examples/dense/communication.json) | 消息量、集合通信算法、路径、启动延迟、有效带宽和竞争 | 相同通信需求换后端或换拓扑会耗时多久？ |
| [负载](examples/dense/workload.json) | 输入输出长度、活跃序列、上下文分布、到达过程、路由 Trace | 从短请求换成长上下文，瓶颈如何变化？ |
| 执行与服务 | 算子实现、依赖图、计算通信重叠、连续批处理、PD 分离 | 哪些开销进入关键路径，如何影响 TTFT、TPOT 和 Goodput？ |

**数据流**　模型生成逻辑计算图 → 并行策略生成各 Rank 的张量与通信需求 → 硬件和通信模型分别估时 → 执行图求关键路径 → 服务仿真与配置搜索 → 实测校准。详见[公式、接口与验证计划](docs/design.zh-CN.md)。

## 实验一 · 固定八张卡，换并行策略

同一台假设的八卡 H100 SXM 服务器，32 层 GQA + SwiGLU，64 条序列各缓存 4096 个 token，每条再解码一个 token。在仓库根目录运行 [Dense 示例](examples/dense/compare.py)。

```sh
python3 examples/dense/compare.py
```

| 每个 Rank 的估算值 | TP8 × DP1 | TP4 × DP2 |
| --- | ---: | ---: |
| 层内投影权重 | 1.625 GiB | 3.250 GiB |
| 已有 KV Cache | 4 GiB | 4 GiB |
| 按峰值带宽读一遍权重 | 0.521 ms | 1.042 ms |
| 64 次 Ring AllReduce 发出的数据 | 56 MiB | 24 MiB |
| 假设各次通信串行时的累计通信时间 | 1.190 ms | 0.510 ms |

TP 减半，每卡权重翻倍。DP 翻倍使每个副本的序列数减半，抵消了每卡 KV 头数翻倍的影响。通信组变小，单次归约的张量也更小。**仅凭这两项耗时还无法判断哪个方案端到端更快。** HBM 峰值取自 [NVIDIA H100 规格](https://www.nvidia.com/en-us/data-center/h100/)，通信参数为演示假设，未进行真机压测。

## 实验二 · 固定专家负载，换路由与放置

假设一个 Top-2 MoE 层有四个专家，两个 Rank 分属两个节点。每个 Rank 各有两个 token。在同一组实验里，两个 Rank 的路由选择相同。

| 每个 Rank 上两个 token 依次选中的专家 | Rank 0 放 A、B，Rank 1 放 C、D | Rank 0 放 A、C，Rank 1 放 B、D |
| --- | ---: | ---: |
| paired　{A, B}、{C, D} | **2** 份跨卡激活 | 4 份跨卡激活 |
| split　{A, C}、{B, D} | 4 份跨卡激活 | **2** 份跨卡激活 |

在四种组合中，每个专家都处理两个 token，每个 Rank 都执行四次专家计算。**哪些专家被同一个 token 同时选中，改变了最省流量的放置方案。** 单看专家负载直方图，无法区分这两组路由。

以左上角为例，Rank 0 的第一个 token 完全在本地处理，第二个 token 只需发一份激活给 Rank 1，供 C 和 D 共同使用。Rank 1 同理，合计两份。

### 复现实验

在仓库根目录执行以下命令，脚本会逐项核对专家负载、跨卡副本数和通信矩阵。

```sh
python3 examples/check_example.py
```

```text
paired  AB_CD  2 remote copies  [[0, 1], [1, 0]]
paired  AC_BD  4 remote copies  [[0, 2], [2, 0]]
split   AB_CD  4 remote copies  [[0, 2], [2, 0]]
split   AC_BD  2 remote copies  [[0, 1], [1, 0]]
```

[合成样例](examples/two-ranks.json)只统计 Dispatch。每个 token 对同一个远端 Rank 只发送一份激活。矩阵行代表发送方，列代表接收方。实际网络字节数和延迟还受通信后端、消息大小和计算重叠影响。不同去重规则下的结果见[测量方法](docs/methodology.md)。

## 从估算到部署决策

1. **静态分析与性能预测**　分别输出 FLOPs、权重、KV、激活、通信字节和 Roofline 下界，再以算子微基准拟合耗时。
2. **执行与服务仿真**　建模流水线气泡、通信竞争、队列和 KV 容量，比较混部和 PD 分离，报告延迟分位数与满足 SLO 的有效吞吐。
3. **误差归因与自动优化**　对齐 Torch Profiler 与预测 Trace，定位未隐藏的通信和调度空隙，比较升级带宽、调整 EP、改变批大小的收益。用留出负载验证推荐配置与实测最优值的差距。

[分阶段验收条件](ROADMAP.md) · [MoE 通信统计口径](docs/methodology.md)

## 相关项目

- [Agent-Inference-Scheduling](https://github.com/wojiaosun/Agent-Inference-Scheduling) — 多轮 Agent 推理调度
- [Model-System-CoDesign](https://github.com/wojiaosun/Model-System-CoDesign) — 模型架构与部署策略联合探索

三个仓库独立发版。当前示例可单独运行，无需安装其他仓库。
