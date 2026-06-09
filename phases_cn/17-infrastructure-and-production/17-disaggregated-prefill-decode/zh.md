# 分离预填充/解码 — NVIDIA Dynamo 和 llm-d

> 预填充是计算受限的；解码是内存受限的。在同一 GPU 上运行两者浪费一种资源。分离将它们拆分到单独池上，并通过 NIXL（RDMA/InfiniBand 或 TCP 回退）在它们之间传输 KV 缓存。NVIDIA Dynamo（GTC 2025 公告，1.0 GA）位于 vLLM/SGLang/TRT-LLM 之上 — 其 Planner Profiler + SLA Planner 自动速率匹配预填充:解码比以满足 SLO。NVIDIA 发布此范围内的吞吐量增益 — developer.nvidia.com（2025-06）显示 DeepSeek-R1 MoE 在 GB200 NVL72 + Dynamo 中等延迟区域约 6 倍改进，Dynamo 产品页（developer.nvidia.com，未注明日期）宣传 GB300 NVL72 + Dynamo vs Hopper 高达 50 倍 MoE 吞吐量。"30 倍"数字是完整栈 Blackwell + Dynamo + DeepSeek-R1 报告的社区聚合；我们没有找到单一主要来源明确说 30 倍，所以将其视为方向性声明。llm-d（Red Hat + AWS）是 Kubernetes 原生的：预填充/解码/路由器作为独立服务，带每角色 HPA。llm-d 0.5 添加分层 KV 卸载、缓存感知 LoRA 路由、UCCL 网络、缩放到零。经济学：多个客户披露的内部汇总表明从共置服务切换到 Dynamo 分离在恒定 SLA 下 200 万级推理支出节省 30-40%（即 60-80 万美元/年）；特定 200 万→60-80 万数字是内部复合，非单一发布案例研究 — 将其用作数量级锚点，而非参考引文。短提示（<512 token，短输出）不值得传输成本。

**类型：** 学习
**语言：** Python（stdlib，玩具分离 vs 共置模拟器）
**前置课程：** 阶段 17 · 04（vLLM 服务内部），阶段 17 · 08（推理指标）
**时间：** 约 75 分钟

## 学习目标

- 解释为什么预填充和解码有不同的最优 GPU 分配，并量化共置下的浪费。
- 绘制分离架构图：预填充池、解码池、通过 NIXL 的 KV 传输、路由器。
- 说出分离不值得的条件（短提示、短输出）。
- 区分 NVIDIA Dynamo（栈上方）和 llm-d（Kubernetes 原生），并将每个匹配到操作上下文。

## 问题

你在 8 个 H100 上运行 Llama 3.3 70B。在混合工作负载下（长提示 + 短输出），GPU 在解码期间空闲因为大部分计算花在预填充上。在不同工作负载下（短提示 + 长输出），发生相反情况。共置预填充 + 解码意味着你过度配置两者。

预算影响：20-40% GPU 时间浪费在错误资源上。你购买 H100 计算来运行内存受限解码，或购买 H100 HBM 带宽来运行计算受限预填充。两者都是昂贵的浪费。

分离将预填充和解码拆分到为每个瓶颈配置的单独池上。KV 缓存通过高带宽互连从预填充池传输到解码池。

## 概念

### 为什么瓶颈不同

**预填充** — 在一次前向中运行 transformer 跨完整输入提示。矩阵乘法主导；计算受限。H100 FP8 提供约 2000 TFLOPS 有用吞吐量。批次效率好 — 一次前向处理许多 token。

**解码** — 一次生成一个 token，每次迭代读取完整权重。内存带宽受限。HBM3 提供约 3 TB/s。批次效率仅在高并发时好 — 读取权重分摊跨批次。

共置它们：你购买对两者都优化的 GPU。H100 对两者都好但成本相同。在规模上，你想要预填充池在 H100/计算密集上；解码池在 H200/内存密集上，或带激进量化。

### 架构

```
            ┌──────────────┐
  Request → │    Router    │ ───────────────────────┐
            └──────┬───────┘                        │
                   │                                │
                   ▼ (仅提示)                       │
            ┌──────────────┐    KV 缓存    ┌───────▼──────┐
            │ Prefill pool │ ─── NIXL ────► │ Decode pool  │
            │  (计算)      │                │  (内存)      │
            └──────────────┘                └──────┬───────┘
                                                   │ token
                                                   ▼
                                                 Client
```

NIXL 是 NVIDIA 的节点间传输。使用 RDMA/InfiniBand 当可用，否则 TCP 回退。传输延迟是真实的 — 通常 4K 提示在 70B FP8 上的 KV 缓存 20-80 毫秒。这就是为什么短提示不值得分离：传输税超过节省。

### Dynamo vs llm-d

**NVIDIA Dynamo**（GTC 2025 公告，1.0 GA）：
- 位于 vLLM、SGLang、TRT-LLM 之上作为编排器。
- Planner Profiler 测量工作负载，SLA Planner 自动配置预填充:解码比。
- Rust 核心，Python 可扩展性。
- 吞吐量增益：NVIDIA 报告 DeepSeek-R1 MoE 在 GB200 NVL72 + Dynamo 中等延迟区域 6 倍（developer.nvidia.com，2025-06）；社区"高达 30 倍"报告在完整 Blackwell + Dynamo + DeepSeek-R1 栈上缺乏单一主要来源，应视为方向性。
- GB300 NVL72 + Dynamo：Dynamo 产品页（developer.nvidia.com，未注明日期）宣传 MoE 吞吐量 vs Hopper 高达 50 倍。

**llm-d**（Red Hat + AWS，Kubernetes 原生）：
- 预填充/解码/路由器作为独立 Kubernetes 服务。
- 每角色 HPA 带队列深度（预填充）/ KV 利用率（解码）信号。
- `topologyConstraint packDomain: rack` 将预填充+解码团打包在同一机架上用于高带宽 KV 传输。
- llm-d 0.5（2026）：分层 KV 卸载、缓存感知 LoRA 路由、UCCL 网络、缩放到零。

如果你想用托管栈上方编排器，使用 Dynamo。如果你想 Kubernetes 原生原语并致力于 CNCF 生态系统，使用 llm-d。

### 经济学

内部复合（非单一发布案例研究 — 数量级锚点）：

- 200 万美元/年共置服务推理支出。
- 切换到带 Dynamo 的分离。
- 相同请求量，相同 P99 延迟 SLA。
- 报告节省：60-80 万美元/年（30-40% 降低）。
- 无新硬件。

我们从多个客户披露综合此数字而非单一可引用案例研究；最接近的发布数据点是 Baseten 的 Dynamo KV 路由 2 倍更快 TTFT / 61% 更高吞吐量（baseten.co，2025-10），VAST + CoreWeave 的预测在 40-60% KV 命中率下 60-130% 更多 token/$（vastdata.com，2025-12）。节省来自正确配置每个池；预填充密集工作负载（RAG 带 8K+ 前缀）比平衡的受益更多。

### 何时不分离

- 提示 < 512 token 且输出 < 200 token：传输税主导收益。
- 小集群（< 4 GPU）：池多样性不足。
- 团队不能操作两个带每角色扩缩的 GPU 池：Dynamo 有帮助但不简单。
- 无 RDMA 结构：TCP 传输税更重。

### 路由器与阶段 17 · 11 集成

分离路由器是 KV 缓存感知的（阶段 17 · 11）。请求落在持有其前缀的解码池上 — 如果无匹配，它流过预填充 → 解码。命中率和分离复合 — 缓存感知路由器决定是否甚至需要新预填充。

### Blackwell 上的 MoE 是真实数字所在

GB300 NVL72 + Dynamo 显示 MoE 吞吐量比 Hopper 基线高 50 倍。MoE 专家路由在预填充上计算密集但在解码上内存密集（专家缓存），所以分离是双重胜利。2026 年前沿模型服务是 MoE 主导的（DeepSeek-V3，未来 GPT-5 变体）。

### 你应该记住的数字

基准数字漂移 — NVIDIA 和推理栈每季度发布更新结果。引用前重新检查。

- GB200 NVL72 + Dynamo 上的 DeepSeek-R1：中等延迟区域 vs 基线约 6 倍吞吐量（developer.nvidia.com，2025-06）；社区"高达 30 倍"声明在完整 Blackwell + Dynamo 栈上是方向性聚合，无单一主要来源。
- GB300 NVL72 + Dynamo：MoE 吞吐量 vs Hopper 高达 50 倍（developer.nvidia.com，未注明日期）。
- 节省锚点（内部复合，非单一案例研究）：200 万美元年度支出在恒定 SLA 下 60-80 万美元/年。
- 分离阈值：提示 >512 token + 输出 >200 token。
- 通过 NIXL 的 KV 传输：70B FP8 上 4K 提示 KV 20-80 毫秒。

## 实践

`code/main.py` 模拟共置 vs 分离服务。报告吞吐量、每请求成本和提示长度交叉点。

## 交付

本课程产出 `outputs/skill-disaggregation-decider.md`。给定工作负载和集群，决定是否分离。

## 练习

1. 运行 `code/main.py`。在什么提示长度下分离击败共置？
2. 为 P99 前缀长度 8K、输出 300 的 RAG 服务设计预填充池和解码池。
3. Dynamo vs llm-d：为纯 Kubernetes 商店且无 Python 运行时偏好的选择一个。
4. 计算 KV 传输成本：70B FP8 上 4K 预填充 = 约 500 MB KV。RDMA 100 GB/s 下，传输 = 5 毫秒。TCP 10 GB/s = 50 毫秒。哪个对你的 SLA 重要？
5. MoE 专家路由改变 KV 访问模式。分离在 MoE 中如何表现，其中每个 token 激活不同专家？

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| 分离服务 | "拆分预填充/解码" | 每个阶段的单独 GPU 池 |
| NIXL | "NVIDIA 传输" | Dynamo 的节点间 KV 传输（RDMA/TCP） |
| NVIDIA Dynamo | "编排器" | vLLM/SGLang/TRT-LLM 的栈上方协调器 |
| llm-d | "Kubernetes 原生" | Red Hat + AWS K8s 分离栈 |
| Planner Profiler | "Dynamo 自动配置" | 测量工作负载，配置池比 |
| SLA Planner | "Dynamo 策略" | 自动速率匹配预填充:解码以满足 SLO |
| `packDomain: rack` | "llm-d 拓扑" | 将预填充+解码打包在同一机架上用于快速 KV |
| UCCL | "统一集合" | llm-d 0.5 网络层用于缩放到零 |
| MoE 专家路由 | "每 token 专家" | DeepSeek-V3 模式；分离有帮助 |

## 延伸阅读

- [NVIDIA — 介绍 Dynamo](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/)
- [NVIDIA — Kubernetes 上的分离 LLM 推理](https://developer.nvidia.com/blog/deploying-disaggregated-llm-inference-workloads-on-kubernetes/)
- [TensorRT-LLM 分离服务博客](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog5_Disaggregated_Serving_in_TensorRT-LLM.html)
- [llm-d GitHub](https://github.com/llm-d/llm-d)
- [llm-d 0.5 发行说明](https://github.com/llm-d/llm-d/releases)
