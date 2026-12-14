# Inference-Performance-Modeling

[English](README.md) · [开发路线图](ROADMAP.md) · [测量方法](docs/methodology.md)

项目计划对 Dense 和 MoE 推理中的计算、访存与通信开销建模。第一个实验展示只看平均负载时容易漏掉的通信差异。

**把专家换一张卡放，能少传多少数据？** Inference-Performance-Modeling 计划用逐 token 的路由记录和集群拓扑，帮推理工程师筛出值得上机测试的专家放置方案。

**当前进度**　项目处于设计阶段。下面的双卡示例已可用 Python 3 直接运行，无需 GPU 或第三方依赖。通用 Trace 导入、放置搜索和延迟预测尚待开发。

## 专家负载完全一样，为什么放置方案要反过来？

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

## 接下来要回答的问题

| 问题 | 计划用什么验证 |
| --- | --- |
| 流量集中在哪张卡、哪个节点？ | 逐层通信矩阵和节点间流量统计 |
| 换一批请求后，新的放置方案还能省流量吗？ | 固定每卡容量，用后续时间窗口评估 |
| 哪几种方案最值得上机压测？ | 将推荐候选的实测延迟与小规模穷举实测对比 |
| Dense 层在什么情况下受带宽限制？ | 比较算术强度、实测吞吐和校准后的 Roofline |

[路线图](ROADMAP.md)列出了各阶段的验收条件。先在固定路由下比较专家放置，再加入 Dense 算子基线，通过版本化接口向其他工具提供成本估算。

欢迎提供最小反例。请写明拓扑、路由选择、放置方式、通信规则和预期结果。优先使用合成数据或明确允许分享的样例，避免上传原始生产日志。

## 版本计划

| 阶段 | 验收条件 |
| --- | --- |
| v0.1 通信矩阵 | 复现双卡样例，用四卡双节点样例区分跨卡与跨节点流量，检查收发守恒。 |
| v0.2 放置策略 | 对比连续、随机和共激活放置，在后续流量窗口中报告负载、流量和失效案例。 |
| v0.3 延迟校准 | 在一个明确的平台上实测计算和通信，公布留出集误差、排序相关性和前三候选相对最优方案的损失。 |
| v0.4 成本接口 | 引入 Dense FFN 基线，用带版本的结果文件区分理论下界、预测值和实测耗时。 |
| v0.5 误差归因 | 对齐预测执行图与实测 Trace，找出关键路径和未解释误差，用对照实验验证一项优化。 |

**第一个开发任务**　构造一个四卡双节点样例。Rank 0 向同节点的 Rank 1 和另一节点的 Rank 2 各发一份激活，预期跨卡两份、跨节点一份。

## 相关项目

- [Agent-Inference-Scheduling](https://github.com/wojiaosun/Agent-Inference-Scheduling) — 多轮 Agent 推理调度
- [Model-System-CoDesign](https://github.com/wojiaosun/Model-System-CoDesign) — 模型架构与部署策略联合探索

三个仓库独立发版。当前示例可单独运行，无需安装其他仓库。
