# Kubernetes 上的 GPU 自动扩缩 — Karpenter、KAI Scheduler、Gang Scheduling

> 三层，而非一层。Karpenter 动态配置节点（不到一分钟，比 Cluster Autoscaler 快 40%）。KAI Scheduler 处理 gang 调度、拓扑感知和分层队列 — 它防止了 8 个中 7 个部分分配的陷阱，即 7 个节点等待并因一个缺失的 GPU 而烧钱。应用级自动扩缩器（NVIDIA Dynamo Planner、llm-d Workload Variant Autoscaler）基于推理特定信号扩缩 — 队列深度、KV 缓存利用率 — 而非 CPU/DCGM 占空比。经典的 HPA 陷阱是 `DCGM_FI_DEV_GPU_UTIL` 是占空比测量：100% 可能是 10 个请求或 100 个。vLLM 预分配 KV 缓存内存，所以内存永远不会触发缩减。本课程教你如何组合三层并避免默认的 Karpenter `WhenEmptyOrUnderutilized` 策略，该策略会在推理中途终止运行中的 GPU 作业。

**类型：** 学习
**语言：** Python（stdlib，玩具队列深度自动扩缩模拟器）
**前置课程：** 阶段 17 · 02（推理平台经济学），阶段 17 · 04（vLLM 服务内部）
**时间：** 约 75 分钟

## 学习目标

- 绘制三层自动扩缩架构图（节点配置、gang 调度、应用级），并说出每层使用的工具。
- 解释为什么 `DCGM_FI_DEV_GPU_UTIL` 是 vLLM 的错误 HPA 信号，并说出两个替代品（队列深度、KV 缓存利用率）。
- 描述 gang 调度和 KAI Scheduler 防止的部分分配失败模式（8 个 GPU 中 7 个空闲）。
- 说出 Karpenter 整合策略（`WhenEmptyOrUnderutilized`）会终止运行中的 GPU 作业，并说明 2026 年的安全替代方案。

## 问题

你的团队在 Kubernetes 上部署了 LLM 服务。你设置了 HPA，使用 `DCGM_FI_DEV_GPU_UTIL` 作为信号。服务在工作时间固定在 100% 利用率。HPA 从不扩缩 — 它已经认为你满了。你手动添加一个副本；TTFT 下降。HPA 仍然不扩缩。信号在对你撒谎。

另外，你使用 Cluster Autoscaler 管理节点。凌晨 2 点到达一个 1M token 的提示；集群花 3 分钟配置节点，请求超时。

再另外，你部署了一个需要跨 2 个节点使用 8 个 GPU 的 70B 模型。集群有 7 个空闲 GPU，1 个分布在 3 个节点上。Cluster Autoscaler 为缺失的 1 个 GPU 配置节点。7 个节点等待 4 分钟烧钱，而 Kubernetes 获取最后一个 GPU。

三层，三种不同的失败模式。2026 年的 GPU 感知自动扩缩不是"打开 HPA"。而是组合节点配置、gang 调度和应用信号自动扩缩。

## 概念

### 第 1 层 — 节点配置（Karpenter）

Karpenter 监控待处理 Pod 并在约 45-60 秒内配置节点（Cluster Autoscaler 通常需要 90-120 秒用于 GPU 节点）。它根据 `NodePool` 约束动态选择实例类型 — 如果你的 Pod 需要 8 个 H100 而集群没有匹配节点，Karpenter 直接配置一个而非扩展现有组。

**整合陷阱**：Karpenter 的默认 `consolidationPolicy: WhenEmptyOrUnderutilized` 对 GPU 池很危险。它会终止运行中的 GPU 节点以将 Pod 迁移到更便宜的合适实例。对于推理工作负载，这意味着驱逐运行中的请求并在新节点上重新加载 70B 模型。损失是几分钟的容量加请求失败。

GPU 池的安全设置：

```yaml
disruption:
  consolidationPolicy: WhenEmpty
  consolidateAfter: 1h
```

让 Karpenter 在一小时后整合真正空闲的节点，但永远不会驱逐运行中的作业。

### 第 2 层 — gang 调度（KAI Scheduler）

KAI Scheduler（项目 "Karp" 后改名）处理默认 kube-scheduler 不处理的：

**Gang 调度** — 全有或全无调度。一个需要 8 个 GPU 的分布式推理 Pod 要么全部 8 个一起启动，要么都不启动。没有这个，你会得到部分分配陷阱：8 个 Pod 中的 7 个启动，无限期等待，烧钱。

**拓扑感知** — 知道哪些 GPU 共享 NVLink，哪些在同一机架上，哪些之间有 InfiniBand。相应放置 Pod。DeepSeek-V3 67B 张量并行工作负载必须留在一个 NVLink 域内；KAI Scheduler 遵守这一点。

**分层队列** — 多个团队竞争同一个 GPU 池，带优先级和配额。团队 A 的生产紧急情况只有在优先级规则允许时才会被团队 B 的训练作业抢占。

KAI 作为二级调度器与 kube-scheduler 一起部署；你注解工作负载以使用它。Ray 和 vLLM production-stack 都已集成。

### 第 3 层 — 应用级信号

**HPA 陷阱**：`DCGM_FI_DEV_GPU_UTIL` 是占空比指标 — 它测量 GPU 在每个采样间隔是否在工作。100% 利用率可能意味着 10 个并发请求或 100 个；GPU 无论如何都忙。基于占空比扩缩是盲目扩缩。

更糟的是，vLLM 和类似引擎预分配 KV 缓存内存（最多 `--gpu-memory-utilization`）。即使只有一个请求，内存使用率也保持在 90% 附近。基于内存的 HPA 永远不会缩减。

**2026 年替代信号**：

- 队列深度（等待预填充的请求数量）。
- KV 缓存利用率（分配给活动序列的块比例）。
- 每副本 P99 TTFT（你的 SLA 信号）。
- Goodput（每秒满足所有 SLO 的请求数）。

NVIDIA Dynamo Planner 和 llm-d Workload Variant Autoscaler 消费这些信号并扩缩副本。它们完全替代 LLM 服务的 HPA。

### 何时使用什么

| 扩缩决策 | 工具 |
|----------|------|
| 添加/移除节点 | Karpenter |
| 调度多 GPU 作业 | KAI Scheduler |
| 添加/移除副本 | Dynamo Planner / llm-d WVA（或基于队列深度的自定义 HPA） |
| 选择 GPU 类型 | Karpenter NodePool |
| 抢占低优先级 | KAI Scheduler 队列 |

### 分离预填充/解码使一切复杂化

如果你运行分离预填充/解码（阶段 17 · 17），你有两个 Pod 类，具有不同的扩缩触发器：预填充 Pod 基于队列深度扩缩，解码 Pod 基于 KV 缓存压力扩缩。llm-d 将这些作为具有每角色 HPA 的独立 `Services` 暴露。不要试图在两者前面放一个 HPA。

### 冷启动在这里也很重要

冷启动缓解（阶段 17 · 10）是节点配置时间变得用户可见的地方。Karpenter 的 45-60 秒预热加 20GB 模型加载加引擎初始化意味着从零请求需要 2-5 分钟。为 SLO 关键路径保留热池（`min_workers=1`），或在应用层使用 Modal 风格的检查点。

### 你应该记住的数字

- Karpenter 节点配置：约 45-60 秒 vs Cluster Autoscaler 约 90-120 秒（GPU 节点）。
- KAI Scheduler 防止部分分配浪费 — 8 中 7 陷阱。
- `DCGM_FI_DEV_GPU_UTIL` 作为 HPA 信号：有问题；使用队列深度或 KV 利用率。
- Karpenter `WhenEmptyOrUnderutilized`：终止运行中的 GPU 作业。对推理使用 `WhenEmpty + consolidateAfter: 1h`。

## 实践

`code/main.py` 在突发 GPU 工作负载上模拟三层自动扩缩器。比较朴素 HPA（占空比）、队列深度 HPA 和 KAI-gang 调度扩缩。报告未满足请求、空闲 GPU 分钟和综合分数。

## 交付

本课程产出 `outputs/skill-gpu-autoscaler-plan.md`。给定集群拓扑、工作负载形状和 SLO，设计三层自动扩缩计划。

## 练习

1. 运行 `code/main.py`。在突发工作负载下，朴素占空比 HPA 丢失了多少队列深度 HPA 捕获的请求？差异来自哪里？
2. 为在 H100 SXM5 上服务 Llama 3.3 70B FP8 的集群设计 Karpenter NodePool。指定 `capacity-type`、`disruption.consolidationPolicy`、`consolidateAfter` 和防止非 GPU 工作负载占用这些节点的污点。
3. 你的团队报告部署因"GPU 可用但 Pod 无法调度"而卡在 Pending。诊断 — 是 Karpenter、kube-scheduler 还是 KAI Scheduler？哪些指标确认？
4. 选择一个信号来自动扩缩分离预填充 Pod，选择另一个信号用于解码 Pod。证明两者。
5. 计算 `WhenEmptyOrUnderutilized` 整合陷阱在每天平均 60 次请求丢弃事件且 P99 TTFT > 10 秒的 24x7 生产服务上的成本。

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| Karpenter | "节点配置器" | Kubernetes 节点自动扩缩器；亚分钟配置 |
| Cluster Autoscaler | "旧扩缩器" | Kubernetes 节点自动扩缩器前身；较慢，基于组 |
| KAI Scheduler | "GPU 调度器" | 用于 gang + 拓扑 + 队列的二级调度器 |
| Gang 调度 | "全有或全无" | 原子调度 N 个 Pod 或推迟全部 |
| 拓扑感知 | "机架感知" | 基于 NVLink/IB/机架放置放置 Pod |
| `DCGM_FI_DEV_GPU_UTIL` | "GPU 利用率" | 占空比指标；不是 LLM 的扩缩信号 |
| 队列深度 | "等待请求" | 预填充受限扩缩的正确 HPA 信号 |
| KV 缓存利用率 | "内存压力" | 解码受限扩缩的正确 HPA 信号 |
| 整合 | "Karpenter 整合" | 终止节点到更便宜的实例类型 |
| `WhenEmpty + 1h` | "安全整合" | 不驱逐运行中 GPU 作业的策略 |

## 延伸阅读

- [KAI Scheduler GitHub](https://github.com/kai-scheduler/KAI-Scheduler) — 设计文档和配置示例。
- [Karpenter 干预控制](https://karpenter.sh/docs/concepts/disruption/) — 整合策略语义和 GPU 安全默认值。
- [NVIDIA — Kubernetes 上的分离 LLM 推理](https://developer.nvidia.com/blog/deploying-disaggregated-llm-inference-workloads-on-kubernetes/) — Dynamo Planner 扩缩信号。
- [Ray 文档 — RayClusters 的 KAI Scheduler](https://docs.ray.io/en/latest/cluster/kubernetes/k8s-ecosystem/kai-scheduler.html) — Ray 集成模式。
- [AWS EKS 计算和自动扩缩最佳实践](https://docs.aws.amazon.com/eks/latest/best-practices/aiml-compute.html) — 托管 Kubernetes 特定指导。
- [llm-d GitHub](https://github.com/llm-d/llm-d) — Workload Variant Autoscaler 设计。
