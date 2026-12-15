# Inference-Performance-Modeling

[English](README.md) · [开发路线图](ROADMAP.md) · [测量方法](docs/methodology.md) · [技术设计与实验](docs/design.zh-CN.md)

**输入模型配置、推理负载、GPU 型号和卡数，估算 MoE 模型的 Decode 吞吐上限，找出限制速度的资源，并比较不同并行方案。**

## 快速开始

在仓库根目录用 Python 3.10+ 启动，无需第三方依赖、GPU 或模型权重。

```sh
python3 serve.py
```

访问 [本地前端](http://127.0.0.1:8765/)。导入兼容的 Qwen3 MoE 配置，选择 GPU、卡数和每节点卡数。点击曲线切换 Batch，点击表格切换并行方案。展开带宽设置可模拟跨机环境，右上角可以导出 JSON。后端默认只监听本机。

![MoE 吞吐分析、瓶颈与并行方案对比](docs/dashboard.png)

前端与命令行共用同一套 [Python 建模核心](modeling)。

```sh
python3 -m modeling
python3 -m modeling --model configs/qwen3-30b-a3b.json --run configs/decode.json --json
python3 -m unittest discover -s tests -v
```

| 输入 | 从哪里改 | 目前支持 |
| --- | --- | --- |
| 模型结构 | [模型 JSON](configs/qwen3-30b-a3b.json) | 取自 [Qwen3-30B-A3B 官方配置](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) 的结构字段。支持全层 MoE、无共享专家、非滑窗、未量化、输入输出权重不绑定的 qwen3_moe |
| 推理负载 | [运行配置](configs/decode.json) | BF16，每个序列每步输出一个 token，固定全局批量和已有上下文长度 |
| 设备与节点 | [硬件规格表](configs/hardware.json) | [A100](https://www.nvidia.com/en-us/data-center/a100/)、[H100](https://www.nvidia.com/en-us/data-center/h100/)、[H200](https://www.nvidia.com/en-us/data-center/h200/) SXM，1–64 卡，卡数为 2 的幂，每节点至多 8 卡 |
| 并行与通信 | [布局枚举](modeling/parallel.py) · [通信估算](modeling/communication.py) | 节点内 TP、独立 DP、Attention 分流配合 EP、混合分组；节点内每卡与跨节点每节点的单向带宽分别设置 |

## 如何解读默认实验

固定全局 B=32、已有上下文 2048。一个副本每层处理 B/DP 个不同 token。若每个 token 从 E 个专家中独立均匀选择 K 个不同专家，期望触达数为 **E × [1 − (1 − K/E)^(B/DP)]**。常驻权重按全部专家算，计算量按路由次数算，访存量按去重后的专家权重算。

- **单卡 H100 SXM**　每层预计触达 111.77 个专家。全模型每步读取约 47.153 GiB 专家权重、2.291 GiB 其他投影权重和 6 GiB 已有 KV。HBM 下界约 17.771 ms，对应约 **1,801 token/s**。
- **八卡 H100 SXM**　默认扫描 10 种布局。TP4 × EP2 在这一组假设下排名第一，约 **13,018 token/s**。TP 切分 Attention 和专家，EP 分片专家并分流 Attention，DP 复制整组。此处总卡数为 TP × EP × DP。
- **瓶颈**　对平均 Rank 负载求计算、HBM、节点内发送和跨节点出口四项时间，取最大值。容量检查包含下一 token 的 KV 和配置的预留。通信带宽是可调假设。当前忽略启动延迟、算子效率、激活流量、路由长尾和排队，尚未真机校准。

## MoE 实施计划

| 阶段 | 当前进度 | 接下来验证 |
| --- | --- | --- |
| M0 单层专家 | 均匀路由、参数量、FLOPs 和权重读取 | 热点分布、真实路由和逐 Rank 负载 |
| M1 单卡整模 | Qwen3 MoE Decode 与显存筛选 | 运行时峰值、更多模型结构 |
| M2 多卡并行 | TP、DP、EP 和 KV 头复制 | 实测分片和慢 Rank |
| M3 混合并行与通信 | Ring AllReduce、Dispatch、Combine | 启动成本、后端差异和通信重叠 |
| M4 多机与硬件 | 三种设备和跨节点带宽情景 | 网卡亲和、拓扑与 PP 流水线 |
| M5 复杂架构 | 待实现 | MLA、共享专家、Dense 前置层、量化 |
| M6 服务仿真 | 待实现 | Prefill、连续批处理、TTFT、TPOT 和 Goodput |
| M7 校准与优化 | 已有批量扫描和布局排序 | 真机对照、前三候选损失与 Trace 归因 |

[分步推导、双卡对照和验收数据](docs/moe-throughput-plan.zh-CN.md) · [工程路线图](ROADMAP.md)

## 早期参考实验

下面的五份配置来自最初的 Dense 教学示例。MoE 前端实际使用上方的 [configs](configs) 和 [modeling](modeling)。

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
