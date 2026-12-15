# 推理性能建模的模块边界与验证方案

[中文首页](../README.zh-CN.md) · [版本计划](../ROADMAP.md) · [路由统计约定](methodology.md)

目标是让工程师能独立回答三类问题。换硬件会快多少？相同硬件应该怎样切分模型？实测偏慢时，哪项优化最值得先做？当前已有[可运行的 MoE Decode 基线](moe-throughput-plan.zh-CN.md)与两个手算示例。下文描述完整目标架构，具体支持范围以实施计划为准。

## 1. 先定义实验，再组合配置

一份实验清单引用独立输入，记录版本、来源和随机种子。便于只改一个变量并重跑。同一模型不应为每种 GPU 保存一份副本，同一并行方案也不应绑定某个通信后端。

| 输入 | 计划支持的字段 | 变更后重新计算什么 |
| --- | --- | --- |
| 模型 | 从 Hugging Face config 归一化层类型、hidden、Q/KV heads、head dim、RoPE、MLA latent、FFN 宽度、共享与路由专家、Top-K、量化分组 | 算子图、参数量、KV 布局与有效计算量 |
| 硬件 | 设备型号与形态、HBM 容量和带宽、按精度区分的稠密算力、节点数、卡槽与交换域、NVLink/NVSwitch、PCIe、RDMA 路径和网卡亲和性 | 容量检查、Roofline、链路映射与适用的校准表 |
| 并行 | Attention 与 FFN 各自的进程组、TP/PP/DP/EP、专家内部 TP、微批、层切分、冗余专家和放置 | 每 Rank 张量形状、权重副本、token 所属、通信事件 |
| 负载 | Prefill 块长、Decode 活跃序列及各自上下文长度、输入输出联合分布、到达间隔、跨轮前缀、逐层逐步路由 | 真实矩阵形状、KV 增长、队列压力和负载偏斜 |
| 算子与通信实现 | 框架及版本、量化内核、算子融合、通信库、算法、分块、链路有效带宽与启动延迟曲线 | 单算子时间、通信时长、资源占用与重叠 |
| 服务策略 | 最大并发、chunked prefill、每步 token 预算、KV 分页、路由策略、PD 实例配比、SLO 和卡时价格 | 排队、抢占、缓存复用、跨池传输、有效吞吐和费用 |

数据流中每个阶段保留中间结果，便于单独核对。

```text
ModelSpec + Workload → LogicalOp(shape, dtype, phase, layer)
LogicalOp + ParallelPlan → RankOp(rank, shard, reads, writes)
                         + Collective(kind, group, payload, dependency)
RankOp + Hardware + KernelProfile → compute / HBM demand
Collective + Topology + CommProfile → route / link demand
Event DAG + resource limits → critical path and step time
Arrival trace + serving policy + step model → latency distributions and cost
```

切分器只决定“谁与谁交换什么”，通信模型决定“如何交换、需要多久”。执行图再判定等待是否落在关键路径上。这样才可以在同一计划下替换 NCCL、DeepEP 等不同类型的实现，并按操作语义选择适配器。

## 2. 一次 Decode 的手算基线

[示例目录](../examples/dense)中五份 JSON 可以分别修改。模型为合成结构，2 字节权重、激活与 KV。记层数 L，隐藏维 H，Q 与 KV 头数 Q、K，头维 D，SwiGLU 中间维 I，全局批量 B，已有上下文 S。示例要求 Q、K、I 可被 TP 整除，且全局批量可被 DP 整除。

```text
投影权重元素 = L × [2H(Q + K)D + 3HI]
每卡权重字节 = 投影权重元素 × weight_bytes / TP
每卡已有 KV 字节 = 2L × (B / DP) × S × (K / TP) × D × kv_bytes
每次归约的输入字节 M = (B / DP) × H × activation_bytes
每卡每次环形归约发送量 = 2 × (TP - 1) × M / TP
每次通信秒数 ≈ 2 × (TP - 1) × α + 发送量 / 有效单向带宽
```

每层 Attention 输出和 FFN 下投影各一次 AllReduce，共 64 次。配置取每轮启动 1 微秒、有效单向带宽 200 GB/s，仅用来展示敏感性。GB/s 为十进制，GiB 为二进制。硬件的 H100 SXM 80 GB、3.35 TB/s 来自 [NVIDIA 产品规格](https://www.nvidia.com/en-us/data-center/h100/)。卡数、互联组织和通信系数是实验假设。换成其他 GPU 或 NPU 时要重选对应的后端和实测数据。

本例只计算层内线性投影、已有 KV 和指定归约。遗漏项包括词表、归一化、临时缓冲、分页碎片、KV 读写时间、非线性操作、CPU 发射和通信重叠。不能据此宣称模型一定放得下或推导真实 TPOT。完整容量检查要逐 Rank 计算权重、缓存、激活峰值、通信缓冲、运行时保留量和碎片。共享存储按生存期计数。

## 3. 从单算子到多卡执行

**计算与访存。** 分 Prefill、Decode 和混合批，GEMM 记录 M/N/K 和 dtype，按一次乘加两个 FLOPs 统计。Attention 分开统计 QK、归一化、AV 和 KV 访问，不同序列按实际长度求和。GQA 遇到 KV 头数少于 TP 时显式指定复制或其他切分，MLA 按实际缓存与吸收矩阵路径计量。FP8、INT4 等需要附加 scale、对齐与反量化成本。

对指定的数据移动假设，Roofline 下界为 `max(FLOPs / 峰值算力, HBM 字节 / 峰值带宽)`。记录硬件理论值、微基准插值与实测值的来源和适用范围。超出形状范围需标记外推，不能静默套用其他设备数据。

**并行与通信。**

| 变换 | 需要生成的事件 | 必须检查的边界 |
| --- | --- | --- |
| TP | 行并行输出 AllReduce，或 ReduceScatter 与后继 AllGather | 归约前后分片状态、融合、头数及维度整除 |
| PP | Stage 之间的激活 P2P 和微批依赖 | 不均匀层切分、首尾气泡、慢 Stage |
| DP / Attention DP | 请求分发、必要时与专家组重分布 | 独立推理副本没有训练梯度同步，长短上下文偏斜会造成尾部等待 |
| EP | Router、打包、Dispatch、Grouped GEMM、Combine 与解包 | 每步每层专家共激活、去重规则、共享专家、跨节点扇出和最慢 Rank |
| PD 分离 | KV 传输、布局变换、Decode 端准入 | 两池并行度是否兼容、传输队列与接收端空间 |

Attention 并行组与专家组可以复用同一批物理 Rank。逐层检查组成员和覆盖关系，不能将 TP、DP、PP、EP 一律相乘。对跨节点操作，分开统计逻辑载荷、每卡注入量、最忙链路字节与实际传输时间。重放路由时改变 EP 需要重新定义 token 来源，不能沿用失效的源 Rank。

**仿真。** 为每个事件记录前置依赖、Stream、SM、HBM、链路与 CPU 需求。先给出串行和理想重叠两个参照，再用并发微基准估算竞争。利用 Torch Profiler 的 step、layer、rank 和时间戳对齐关键路径，保留无法匹配的事件、时钟误差与未解释残差。两个重叠 Kernel 的耗时不能直接相加当作可节省时间。

## 4. 服务与搜索

连续批处理模拟器处理入队、分块 Prefill、逐步 Decode、KV 分配与回收、抢占以及完成事件。混部和 PD 分离共用请求序列，单列 KV 搬运。TTFT 从请求到达到首 token，TPOT 为首末 token 时间差除以后续 token 数，单 token 响应单列。Goodput 以单位墙钟时间内同时满足定义的 TTFT、TPOT 门槛的成功请求计，报告 P50/P95/P99、超时和拒绝率。费用按各池占用卡时乘单价，明确分母是成功请求还是输出 token。

搜索先过滤显存、整除、后端和拓扑约束，再比较并行组、微批、量化方式、PD 比例和批处理预算。对同一负载输出可行集合、淘汰原因、延迟与成本 Pareto 前沿及前三个实测候选。拟提供 Python 接口、CLI 和通信矩阵、关键路径、Pareto 图等可视化。

## 5. 哪些实验可以推翻预测？

| 问题 | 固定与改变 | 证据 |
| --- | --- | --- |
| TP8 一定快于 TP4×DP2 吗？ | 固定总卡数、全局请求和精度，切换分组，扫描上下文和并发 | 每 Rank 实测时间、显存峰值、TTFT/TPOT 与有效吞吐出现交叉的区间 |
| 专家放置能减少尾部等待吗？ | 固定路由与每卡容量，按前一时间窗拟合，在下一窗口比较连续、随机、共激活放置 | 分别报告最慢 Rank、跨节点流量、最忙链路和端到端变化，保留失败案例 |
| RDMA 带宽翻倍能快多少？ | 只改变带宽，保留启动延迟和其他资源，使用可控实验复核 | 关键路径上暴露的通信缩短多少，是否转为计算或 HBM 受限 |
| 预测误差来自哪里？ | 对齐实测和预测，逐项替换算子、通信、CPU 间隙，交换替换顺序 | 报告交互项、未解释差值与实测干预结果，避免重复归因 |

留出未参与校准的形状、路由时间窗和完整配置。报告正延迟样本的绝对百分比误差中位数和 P95、排序相关性、仿真速度与候选损失。最小化延迟时，候选损失为“前三个推荐中实测最快耗时 / 全部可行方案实测最快耗时 − 1”。跨硬件验证需要独立标识平台和软件版本。
