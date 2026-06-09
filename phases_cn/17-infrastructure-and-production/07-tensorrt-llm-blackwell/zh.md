# Blackwell 上的 TensorRT-LLM 带 FP8 和 NVFP4

> TensorRT-LLM 是 NVIDIA 专用的但它在 Blackwell 上获胜。在 GB200 NVL72 上使用 Dynamo 编排，SemiAnalysis InferenceX 在 2026 年 Q1-Q2 测量 120B 模型每百万 token 0.012 美元，对比 H100 + vLLM 上的 0.09 美元/百万 — 7 倍的经济差距。该栈是三个浮点制式复合的：FP8 对 KV 缓存和注意力内核仍然关键，因为它有它们需要的动态范围；NVFP4（4 位微缩放）处理权重和激活；多 token 预测（MTP）和分离预填充/解码在此基础上再加 2-3 倍。第 0 天模型支持直接加载 FP4 权重，无需后训练转换。2026 年工程团队的陷阱：TRT-LLM 是封闭的 NVIDIA 栈，所以采用它用吞吐量换取可移植性。在提交前运行你的模型和硬件混合的数学。

**类型：** 学习
**语言：** Python（stdlib，玩具 FP8/NVFP4 内存和成本计算器）
**前置课程：** 阶段 17 · 04（vLLM 服务内部），阶段 10 · 13（量化）
**时间：** 约 75 分钟

## 学习目标

- 解释为什么 FP8 对 KV 缓存和注意力即使权重在 NVFP4 中仍然关键。
- 计算前沿模型在 BF16、FP8 和 NVFP4 下的 HBM 占用，并推理节省来自哪里。
- 说出 TRT-LLM 利用的 Blackwell 特定功能（第 0 天 FP4、MTP、分离服务、all-to-all 原语）。
- 决定何时 TRT-LLM 的 NVIDIA 锁定值得 7 倍成本差距 vs Hopper 上的 vLLM。

## 问题

2026 年推理经济学的前沿是"每美元多少 token"。答案取决于四个堆叠选择：硬件代（Hopper H100/H200 vs Blackwell B200/GB200）、精度（BF16 → FP8 → NVFP4）、服务引擎（vLLM vs SGLang vs TRT-LLM）和编排（普通 vs 分离 vs Dynamo）。

在 Hopper 上使用 vLLM，120B MoE 运行约 0.09 美元/百万 token。在 Blackwell 上使用 TRT-LLM + Dynamo，相同模型运行约 0.012 美元 — 便宜 7 倍。部分差距是硬件（Blackwell 每 GPU LLM 吞吐量比 Hopper 高 11-15 倍）。部分是栈：FP4 权重、MTP 草稿、分离预填充/解码和 NVLink 5 all-to-all 用于 MoE 专家通信。

你无法在 NVIDIA 的栈之外复制这一点。这就是权衡 — 可移植性换经济性。理解哪些栈选择给出差距的哪部分是本课程的重点。

## 概念

### 为什么 FP8 仍然是 KV 缓存的底线

2026 年的常见错误：假设 NVFP4 适用于所有地方。它不是。KV 缓存需要 FP8（8 位浮点），因为它存储跨越宽动态范围的注意力键和值。将 KV 量化到 FP4 会导致灾难性的精度损失 — 分布尾部掉落，注意力分数崩溃。FP8 的指数位给 KV 缓存它需要的范围。

NVFP4（2025-2026）适用于权重和激活。微缩放：每个权重块有自己的缩放因子，所以小块可以跨越不同动态范围而无按张量缩放损失。对于激活，FP4 成立，因为激活在层内是小范围的。

典型 Blackwell 配置：

- 权重：NVFP4（4 位微缩放）。
- 激活：NVFP4。
- KV 缓存：FP8。
- 注意力累加器：FP32（softmax 稳定性）。

### TRT-LLM 使用的 Blackwell 特定原语

- **第 0 天 FP4 权重**：模型提供商直接发布 FP4 权重；TRT-LLM 加载无需后训练转换。FP4 无 AWQ / GPTQ 步骤。
- **多 token 预测（MTP）**：与 EAGLE（阶段 17 · 05）相同想法但集成到 TRT-LLM 构建中。
- **分离服务**：预填充和解码在单独的 GPU 池上，KV 缓存通过 NVLink 或 InfiniBand 传输。与 Dynamo（阶段 17 · 20）相同想法。
- **all-to-all 通信原语**：NVLink 5 将 MoE 专家通信延迟比 Hopper 降低 3 倍。TRT-LLM 的 MoE 内核针对此进行了调整。
- **NVFP4 + MXFP8 微缩放**：Blackwell Tensor Cores 上的硬件加速缩放因子处理。

### 你应该记住的数字

- HGX B200 在 GPT-OSS-120B 上通过 TRT-LLM 为 0.02 美元/百万 token。
- GB200 NVL72 通过 Dynamo（编排 TRT-LLM）为 0.012 美元/百万 token。
- H100 + vLLM 在可比工作负载上约 0.09 美元/百万 token。
- TRT-LLM 更新三个月内的 2.8 倍吞吐量增益（2026）。
- 11-15 倍每 GPU LLM 吞吐量，Blackwell vs Hopper。
- MLPerf Inference v6.0（2026 年 4 月）：Blackwell 在每个提交任务上占主导。

### FP4 实际的质量成本

NVFP4 是激进的。在推理密集工作负载（链式思考、数学、带长上下文的代码生成）上，FP4 权重可感知地退化。每块校准缓解但不消除。发布推理模型的团队通常使用 FP8 权重 + FP4 激活作为折衷，或坚持使用 H200 全程 FP8。

规则：在提交 NVFP4 权重之前，始终在你的评估集上验证任务质量。

### 为什么这是 NVIDIA 锁定决策

TRT-LLM 是 C++ + CUDA + 封闭源代码内核。模型需要为特定 GPU SKU 编译。没有 AMD，没有 Intel，没有 ARM。如果你的基础设施策略是多供应商，TRT-LLM 对于 TRT-LLM 服务层来说是不行的 — 你仍然可以在混合硬件上使用 vLLM 服务。如果你只用 NVIDIA，7 倍差距为锁定付费是值得的。

### 2026 年实用配方

对于 1 亿美元以上年度推理账单，运行在 Hopper + vLLM 上留下 7-10 倍。将成本主导的工作负载迁移到 Blackwell + TRT-LLM + Dynamo。保持实验层在 H100 + vLLM 上用于模型迭代速度。在生产前验证每个 NVFP4 转换模型的质量。

### 分离红利

TRT-LLM 的分离服务（单独的预填充和解码池）在阶段 17 · 20 中深入介绍。在 Blackwell 上，乘数堆叠：FP4 权重 × MTP 加速 × 分离放置 × 缓存感知路由。7 倍数字假设这个完整栈。

## 实践

`code/main.py` 计算 HBM 占用、解码吞吐量（内存受限区域）和 $/百万 token 跨三个栈的模型：H100 + BF16 + vLLM、H100 + FP8 + vLLM、B200 + NVFP4/FP8 + TRT-LLM。运行它以查看复合效应和每个变化贡献的差距份额。

## 交付

本课程产出 `outputs/skill-trtllm-blackwell-advisor.md`。给定工作负载、模型大小和年度 token 量，它决定 Blackwell + TRT-LLM 栈是否值得 NVIDIA 锁定。

## 练习

1. 运行 `code/main.py`。在具有 30% 活跃参数的 120B MoE 上，计算 H100 BF16、H100 FP8 和 B200 NVFP4/FP8 上的内存带宽限制解码吞吐量。最大跳跃来自哪里？
2. 一个客户每年在 H100 + vLLM 上花费 200 万美元。给定 7 倍经济差距，他们需要购买多少 Blackwell GPU 才能在 12 个月内收回迁移到 TRT-LLM 的成本？
3. 你在 NVFP4 权重转换后看到 MATH 精度下降 3 个点。说出两个恢复路径：一个质量优先（保持 FP8 权重），一个成本优先（用领域内数据校准）。
4. 阅读 MLPerf v6.0 推理结果。哪个任务的 Blackwell 超过 Hopper 差距最小，为什么？
5. 计算 405B 模型在 NVFP4 权重 + FP8 KV 缓存下 128k 上下文所需的 HBM。它是否适合单个 GB200 NVL72 节点？

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| FP8 | "8 位浮点" | 8 位浮点；用于 KV 缓存和注意力因动态范围 |
| NVFP4 | "4 位微" | NVIDIA 的 4 位微缩放 FP 格式；Blackwell 上的权重和激活 |
| MXFP8 | "MX 八" | 微缩放 FP8 变体；Blackwell Tensor Cores 上硬件加速 |
| 第 0 天 FP4 | "发布 FP4 权重" | 模型提供商发布已经是 FP4 的权重；无后训练转换步骤 |
| MTP | "多 token 预测" | TRT-LLM 集成的推测解码草稿（阶段 17 · 05） |
| 分离服务 | "拆分预填充/解码" | 预填充和解码在单独的 GPU 池上；KV 通过 NVLink/IB 传输 |
| all-to-all | "MoE 专家通信" | 将 token 路由到专家 GPU 的通信模式；NVLink 5 降低 3 倍 |
| InferenceX | "SemiAnalysis 推理基准" | 2026 年行业接受的每 token 成本基准 |

## 延伸阅读

- [NVIDIA — Blackwell Ultra MLPerf Inference v6.0](https://developer.nvidia.com/blog/nvidia-blackwell-ultra-sets-new-inference-records-in-mlperf-debut/) — 2026 年 4 月 MLPerf 结果。
- [NVIDIA — Blackwell 上的 MoE 推理](https://developer.nvidia.com/blog/delivering-massive-performance-leaps-for-mixture-of-experts-inference-on-nvidia-blackwell/) — NVLink 5 all-to-all 和 MoE 内核。
- [TensorRT-LLM 概述](https://nvidia.github.io/TensorRT-LLM/overview.html) — 官方引擎文档。
- [NVIDIA — 介绍 Dynamo](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/) — TRT-LLM 上的分离编排。
- [MLPerf Inference](https://mlcommons.org/benchmarks/inference-datacenter/) — 发布 Blackwell 数字的基准套件。
