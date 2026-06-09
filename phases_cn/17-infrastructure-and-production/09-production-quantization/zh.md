# 生产量化 — AWQ、GPTQ、GGUF K-quants、FP8、MXFP4/NVFP4

> 量化格式不是通用选择 — 它是硬件、服务引擎和工作负载的函数。GGUF Q4_K_M 或 Q5_K_M 主导 CPU 和边缘，通过 llama.cpp 和 Ollama 交付。GPTQ 在 vLLM 中获胜当需要同一基础上的多 LoRA。AWQ 带 Marlin-AWQ 内核在 INT4 下 7B 级模型上交付约 741 tok/s，具有最佳 Pass@1 — 2026 年数据中心生产默认值。FP8 在 Hopper、Ada 和 Blackwell 上保持中间地带 — 近无损且广泛支持。NVFP4 和 MXFP4（Blackwell 微缩放）是激进的，需要每块验证。两个陷阱咬团队：校准数据集必须匹配部署领域，以及 KV 缓存与权重量化是分开的 — AWQ 课程"我的模型现在 4 GB"忘记了生产批次大小下 10-30 GB 的 KV 缓存。

**类型：** 学习
**语言：** Python（stdlib，玩具跨格式内存和吞吐量比较器）
**前置课程：** 阶段 10 · 13（量化基础），阶段 17 · 04（vLLM 服务内部）
**时间：** 约 75 分钟

## 学习目标

- 说出六种生产量化格式及其在 2026 年的甜蜜点。
- 给定硬件（CPU vs GPU，Hopper vs Blackwell）、引擎（vLLM、TRT-LLM、llama.cpp）和工作负载（日常聊天、推理、多 LoRA）选择格式。
- 计算所选格式节省的权重内存和未触及的 KV 缓存。
- 说出校准数据集陷阱，它在领域流量上降低量化模型质量。

## 问题

量化减少内存和 HBM 带宽，这正是解码所需的。FP16 70B 模型是 140 GB 权重。将权重量化到 INT4（AWQ 或 GPTQ），模型是 35 GB — 适合一个 H100 带 KV 缓存空间，这很重要因为在 128 个并发序列和 2k 上下文下，仅 KV 缓存就是 20-30 GB。

但量化不是免费的。激进量化降低质量，特别是在推理密集任务上。不同格式与不同引擎配合。不同硬件原生支持不同精度。2026 年的格式动物园是真实的，你不能复制别人的选择 — 你必须基于你的栈选择。

## 概念

### 六种格式

| 格式 | 位数 | 甜蜜点 | 引擎 |
|------|------|--------|------|
| GGUF Q4_K_M / Q5_K_M | 4-5 | CPU、边缘、笔记本 | llama.cpp、Ollama |
| GPTQ | 4-8 | vLLM 上多 LoRA | vLLM、TGI |
| AWQ | 4 | 数据中心 GPU 生产 | vLLM（Marlin-AWQ）、TGI |
| FP8 | 8 | Hopper/Ada/Blackwell 数据中心 | vLLM、TRT-LLM、SGLang |
| MXFP4 | 4 | Blackwell 多用户 | TRT-LLM |
| NVFP4 | 4 | Blackwell 多用户 | TRT-LLM |

### GGUF — CPU/边缘默认值

GGUF 是文件格式，本身不是量化方案 — 它在一个容器中捆绑 K-quant 变体（Q2_K、Q3_K_M、Q4_K_M、Q5_K_M、Q6_K、Q8_0）。Q4_K_M 和 Q5_K_M 是生产默认值 — 4-5 位下近 BF16 质量。CPU 或边缘服务的最佳选择，因为 llama.cpp 迄今为止是最快的 CPU 推理引擎。

vLLM 中的吞吐量惩罚：7B 上约 93 tok/s — 该格式未针对 GPU 内核优化。当部署目标是 CPU/边缘时使用 GGUF。否则不用。

### GPTQ — vLLM 中多 LoRA

GPTQ 是带校准通道的后训练量化算法。Marlin 内核使其在 GPU 上快速（比非 Marlin GPTQ 快 2.6 倍）。7B 上约 712 tok/s。

独特优势：GPTQ-Int4 在 vLLM 中支持 LoRA 适配器。如果你在服务一个基础模型加 10-50 个微调变体（每个作为 LoRA），GPTQ 是你的路径。截至 2026 年初，NVFP4 不支持 LoRA。

### AWQ — 数据中心 GPU 默认值

激活感知权重量化。在量化期间保护约 1% 最显著权重。Marlin-AWQ 内核：比朴素快 10.9 倍。7B 上约 741 tok/s，INT4 格式中最佳 Pass@1。

为新 GPU 服务选择 AWQ，除非你需要多 LoRA（GPTQ）或激进 Blackwell FP4（NVFP4）。

### FP8 — 可靠的中间地带

8 位浮点。近无损。广泛支持。Hopper Tensor Cores 原生加速 FP8。Blackwell 继承。FP8 是 2026 年安全默认值当质量不可协商时（推理、医疗、代码生成）。内存节省是 INT4 的一半但质量风险低得多。

### MXFP4 / NVFP4 — Blackwell 激进

微缩放 FP4。每个权重块有自己的缩放因子。激进但在 Blackwell Tensor Cores 上硬件加速。每 token 字节数比 FP8 减半 — 阶段 17 · 07 中的经济优势。

注意事项：
- 尚无 LoRA 支持（2026 年初）。
- 推理密集工作负载上质量下降可见。
- 在你的评估集上按模型验证。

### 校准陷阱

AWQ 和 GPTQ 需要校准数据集 — 通常是 C4 或 WikiText。对于领域模型（代码、医疗、法律），用通用网络文本校准让算法对保护哪些权重做出错误决策。HumanEval 上的 Pass@1 可能下降几个点。

修复：用领域内数据校准。数百个领域样本通常足够。在发布前在评估集上测试。

### KV 缓存陷阱

AWQ 将权重缩小到 4 位。KV 缓存是分开的，保持在 FP16/FP8。对于带 AWQ 的 70B 模型：

- 权重：约 35 GB（INT4 从 140 GB）。
- KV 缓存在 128 并发 × 2k 上下文：约 20 GB。
- 激活：约 5 GB。
- 总计：约 60 GB — 适合 H100 80GB。

天真地"我将模型量化到 4 GB"忘记了其他 30-50 GB。整体预算 HBM。

另外，KV 缓存量化（FP8 KV 或 INT8 KV）是不同的选择，有自己的权衡 — 它直接影响注意力精度，不是免费胜利。

### AWQ INT4 对推理有风险

链式思考、数学、代码生成带长上下文 — 这些从激进量化中可感知地受损。AWQ INT4 在 MATH 上丢失约 3-5 个点。对于推理密集工作负载，发布 FP8 或 BF16；接受内存成本。

### 2026 年选择指南

- CPU/边缘服务：GGUF Q4_K_M。完成。
- GPU 服务，日常聊天，无 LoRA：AWQ。
- GPU 服务，多 LoRA：带 Marlin 的 GPTQ。
- 推理工作负载：FP8。
- Blackwell 数据中心，验证质量：NVFP4 + FP8 KV。
- 模糊：在每个候选格式上运行 1,000 样本评估。

## 实践

`code/main.py` 计算内存占用（权重 + KV + 激活）和跨六种格式的相对吞吐量，针对一系列模型大小。显示 KV 缓存主导的地方、权重压缩支付的地方以及 FP8 是安全选择的地方。

## 交付

本课程产出 `outputs/skill-quantization-picker.md`。给定硬件、模型大小、工作负载类型和质量容差，选择格式并产生校准/验证计划。

## 练习

1. 运行 `code/main.py`。对于 70B 模型在 128 并发和 2k 上下文下，计算每种格式的总 HBM。哪种格式让你适合一个 H100 80GB？
2. 你有一个 7B 代码模型。选择一个格式并证明。如果你对质量容差判断错误，恢复路径是什么？
3. 计算为医疗领域模型校准 AWQ 所需的校准数据集大小。为什么更多数据不总是更好？
4. 阅读 Marlin-AWQ 内核论文或发行说明。用三句话解释为什么 AWQ 在 7B 上达到 741 tok/s 而原始 GPTQ 达到约 712。
5. 何时将 AWQ 权重与 FP8 KV 缓存组合有意义 vs 保持 KV 在 BF16？

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| GGUF | "llama.cpp 格式" | 捆绑 K-quant 变体的文件格式；CPU/边缘默认值 |
| Q4_K_M | "Q4 K M" | 4 位 K-quant 中等；生产 GGUF 默认值 |
| GPTQ | "gee pee tee q" | 带校准的后训练 INT4；在 vLLM 中支持 LoRA |
| AWQ | "a w q" | 激活感知 INT4；Marlin 内核；INT4 最佳 Pass@1 |
| Marlin 内核 | "快速 INT4 内核" | 用于 Hopper 上 INT4 的自定义 CUDA 内核；10 倍加速 |
| FP8 | "8 位浮点" | Hopper/Ada/Blackwell 上的安全精度默认值 |
| MXFP4 / NVFP4 | "微缩放四" | Blackwell 4 位 FP 带每块缩放因子 |
| 校准数据集 | "校准数据" | 用于选择量化参数的输入文本；必须匹配领域 |
| KV 缓存量化 | "KV INT8" | 与权重分开的选择；影响注意力精度 |

## 延伸阅读

- [VRLA Tech — LLM 量化 2026](https://vrlatech.com/llm-quantization-explained-int4-int8-fp8-awq-and-gptq-in-2026/) — 比较基准。
- [Jarvis Labs — vLLM 量化完整指南](https://jarvislabs.ai/blog/vllm-quantization-complete-guide-benchmarks) — 按格式的吞吐量数字。
- [PremAI — GGUF vs AWQ vs GPTQ vs bitsandbytes 2026](https://blog.premai.io/llm-quantization-guide-gguf-vs-awq-vs-gptq-vs-bitsandbytes-compared-2026/) — 逐格式选择。
- [vLLM 文档 — 量化](https://docs.vllm.ai/en/latest/features/quantization/index.html) — 支持的格式和标志。
- [AWQ 论文（arXiv:2306.00978）](https://arxiv.org/abs/2306.00978) — 原始 AWQ 公式。
- [GPTQ 论文（arXiv:2210.17323）](https://arxiv.org/abs/2210.17323) — 原始 GPTQ 公式。
