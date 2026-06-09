# 带 LMCache KV 卸载的 vLLM Production Stack

> vLLM 的 production-stack 是参考 Kubernetes 部署 — 路由器、引擎和可观测性连接在一起。LMCache 是 KV 卸载层，将 KV 缓存从 GPU 内存中提取出来，并在查询和引擎之间重用它（CPU DRAM，然后磁盘/Ceph）。vLLM 0.11.0 KV 卸载连接器（2026 年 1 月）通过连接器 API（v0.9.0+）使其异步和可插拔。卸载延迟不是用户面向的。LMCache 即使没有共享前缀也有价值 — 当 GPU 耗尽 KV 槽时，被抢占的请求可以从 CPU 恢复而非重新计算预填充。16x H100（80GB HBM）跨 4 个 a3-highgpu-4g 的发布基准：当 KV 缓存超过 HBM 时，原生 CPU 卸载和 LMCache 都显著提高吞吐量；低 KV 占用时，所有配置匹配基线带小开销。

**类型：** 学习
**语言：** Python（stdlib，玩具 KV 溢出模拟器）
**前置课程：** 阶段 17 · 04（vLLM 服务内部），阶段 17 · 06（SGLang/RadixAttention）
**时间：** 约 60 分钟

## 学习目标

- 绘制 vLLM production-stack 层图：路由器、引擎、KV 卸载、可观测性。
- 解释 KV 卸载连接器 API（v0.9.0+）以及 0.11.0 异步路径如何隐藏卸载延迟。
- 量化 LMCache CPU-DRAM 何时有帮助（KV > HBM）vs 增加开销（KV 小到足以适合 HBM）。
- 在原生 vLLM CPU 卸载和 LMCache 连接器之间选择，给定部署约束。

## 问题

你的 vLLM 服务显示 GPU 100% HBM，当并发上升时有抢占事件。请求被驱逐、重排队，你在一分钟内重新预填充相同 2K token 提示四次。GPU 计算花在冗余预填充上；goodput 远低于原始吞吐量。

添加更多 GPU 线性成本。添加更多 HBM 不可能。但 CPU DRAM 便宜 — 一个插槽有 512 GB+ 带比 HBM 差几个数量级的延迟但对"临时温暖"KV 缓存足够好。

LMCache 将 KV 缓存提取到 CPU DRAM，使被抢占的请求快速恢复，跨引擎的重复前缀共享缓存而每个引擎无需重新预填充。

## 概念

### vLLM production-stack

`github.com/vllm-project/production-stack` 是参考 Kubernetes 部署：

- **路由器** — 缓存感知（阶段 17 · 11）。消费 KV 事件。
- **引擎** — vLLM 工作者。每个 GPU 或每个 TP/PP 组一个。
- **KV 缓存卸载** — LMCache 部署或原生连接器。
- **可观测性** — Prometheus 抓取、Grafana 仪表板、OTel 追踪。
- **控制平面** — 服务发现、配置、滚动更新。

作为 Helm chart + operator 发布。

### KV 卸载连接器 API（v0.9.0+）

vLLM 0.9.0 引入用于可插拔 KV 缓存后端的连接器 API。你的引擎将块卸载到连接器；连接器存储它们（RAM、磁盘、对象存储、LMCache）。请求需要块，连接器将其加载回来。

vLLM 0.11.0（2026 年 1 月）添加异步卸载路径 — 卸载可以在后台发生，所以引擎在常见情况下不阻塞。端到端延迟和吞吐量仍取决于工作负载形状、KV 缓存命中率和系统压力；vLLM 自己的说明指出自定义内核卸载在低命中率时可能降低吞吐量，且异步调度与推测解码有已知交互问题。

### 原生 CPU 卸载 vs LMCache

**原生 vLLM CPU 卸载**：引擎本地。在主机 RAM 中存储 KV 块。实现快速，零网络跳。不跨引擎。

**LMCache 连接器**：集群级。在共享 LMCache 服务器（CPU DRAM + Ceph/S3 层）中存储块。块可被任何引擎访问。16x H100 基准已发布。

当单个引擎有 HBM 压力时选择原生。当多个引擎共享前缀（RAG 带共享系统提示，多租户带共享模板）时选择 LMCache。

### 基准行为

16x H100（80 GB HBM）分布在 4 个 a3-highgpu-4g 测试：

- 低 KV 占用（短提示，低并发）：所有配置匹配基线，LMCache 增加约 3-5% 开销。
- 中等占用：LMCache 开始在跨引擎前缀重用上有帮助。
- KV 超过 HBM：原生 CPU 卸载和 LMCache 都显著提高吞吐量；LMCache 更大增益因为跨引擎共享。

### LMCache 何时决定性

- 多租户服务其中系统提示跨租户共享。
- RAG 其中文档块跨查询重复。
- 相同基础上的微调变体（LoRA），基础模型 KV 重用减少冗余工作。
- 抢占密集工作负载：从 CPU 恢复比重新预填充便宜。

### 何时不启用

- 低 HBM 压力 — 你支付开销而无收益。
- 短上下文（<1K token） — 传输时间 > 重新预填充。
- 单租户单提示工作负载 — 无重用可捕获。

### 与分离服务的集成

阶段 17 · 17 分离服务 + LMCache 复合：KV 从预填充池传输到解码池落在 LMCache 中如果不使用；后续查询从 LMCache 拉取。阶段 17 · 11 缓存感知路由器可以路由到本地或 LMCache 共享缓存匹配的引擎。

### 你应该记住的数字

- vLLM 0.9.0：连接器 API 发布。
- vLLM 0.11.0（2026 年 1 月）：异步卸载路径；端到端延迟影响取决于工作负载、KV 命中率和系统压力（非绝对保证）。
- 16x H100 基准：当 KV 占用超过 HBM 时 LMCache 有帮助。
- 低 HBM 压力：3-5% 开销无收益。

## 实践

`code/main.py` 模拟有和没有 LMCache 的抢占密集工作负载。报告避免的重新预填充、吞吐量增益和盈亏平衡 HBM 利用率。

## 交付

本课程产出 `outputs/skill-vllm-stack-decider.md`。给定工作负载形状和 vLLM 部署，决定原生 vs LMCache vs 两者都不。

## 练习

1. 运行 `code/main.py`。在什么 HBM 利用率下 LMCache 开始回报？
2. 一个租户每小时 200 个查询共享 6K token 系统提示。计算每租户预期 LMCache 节省。
3. LMCache 服务器是单点故障。设计 HA 策略（副本，回退到原生）。
4. LMCache 存储到旋转磁盘上的 Ceph。对于 70B FP8 上 4K token KV（500 MB），读取时间 vs 重新预填充是多少？
5. 论证 vLLM 0.11.0 异步路径是否"免费" — 开销藏在哪里？

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| Production-stack | "参考部署" | vLLM 的 Kubernetes Helm chart + operator |
| 连接器 API | "KV 后端接口" | vLLM 0.9.0+ 可插拔 KV 存储接口 |
| 原生 CPU 卸载 | "引擎本地溢出" | 在同一引擎的主机 RAM 中存储 KV |
| LMCache | "集群 KV 缓存" | CPU DRAM + 磁盘上的跨引擎 KV 缓存服务器 |
| 0.11.0 异步 | "非阻塞卸载" | 卸载隐藏在引擎流后面 |
| 抢占 | "驱逐腾出空间" | HBM 满时的 KV 缓存混洗 |
| 前缀重用 | "相同系统提示" | 多个查询共享开头；缓存命中 |
| Ceph 层 | "磁盘层" | 缓存层次结构中 DRAM 下方的持久存储 |

## 延伸阅读

- [vLLM 博客 — KV 卸载连接器（2026 年 1 月）](https://blog.vllm.ai/2026/01/08/kv-offloading-connector.html)
- [vLLM Production Stack GitHub](https://github.com/vllm-project/production-stack) — Helm chart + operator。
- [LMCache 用于企业级 LLM 推理（arXiv:2510.09665）](https://arxiv.org/html/2510.09665v2)
- [LMCache GitHub](https://github.com/LMCache/LMCache) — 连接器实现。
- [vLLM 0.11.0 发行说明](https://github.com/vllm-project/vllm/releases) — 异步路径详情。
