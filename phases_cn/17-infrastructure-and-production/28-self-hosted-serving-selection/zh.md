# 自托管服务选择 — llama.cpp、Ollama、TGI、vLLM、SGLang

> 四个引擎主导 2026 年自托管推理。基于硬件、规模和生态系统选择。**llama.cpp** 在 CPU 上最快 — 最广模型支持，完全控制量化和线程。**Ollama** 是开发笔记本一键安装，比 llama.cpp 慢约 15-30%（Go + CGo + HTTP 序列化），生产类似负载下 3 倍吞吐量差距。**TGI 于 2025 年 12 月 11 日进入维护模式** — 仅错误修复，原始吞吐量比 vLLM 慢约 10% 但历史上顶级可观测性和 HF 生态系统集成。该维护状态使其成为高风险长期押注 — SGLang 或 vLLM 是新项目的更安全默认。**vLLM** 是通用生产默认 — v0.15.1（2026 年 2 月）添加 PyTorch 2.10、RTX Blackwell SM120、H200 优化。**SGLang** 是 agent 多轮/前缀密集专家 — 40 万以上 GPU 在生产中（xAI、LinkedIn、Cursor、Oracle、GCP、Azure、AWS）。硬件约束：仅 CPU → 仅 llama.cpp。AMD / 非 NVIDIA → 仅 vLLM（TRT-LLM 是 NVIDIA 锁定的）。2026 年管道模式：开发 = Ollama，暂存 = llama.cpp，生产 = vLLM 或 SGLang。全程相同 GGUF/HF 权重。

**类型：** 学习
**语言：** Python（stdlib，引擎决策树遍历器）
**前置课程：** 覆盖引擎的所有阶段 17 课程（04、06、07、09、18）
**时间：** 约 45 分钟

## 学习目标

- 给定硬件（CPU / AMD / NVIDIA Hopper / Blackwell）、规模（1 用户 / 100 / 10,000）和工作负载（一般聊天 / agent / 长上下文）选择引擎。
- 说出 2026 年 TGI 维护模式状态（2025 年 12 月 11 日）以及为什么它偏向新项目选择 vLLM 或 SGLang。
- 描述全程使用相同 GGUF 或 HF 权重的开发/暂存/生产管道。
- 解释为什么"仅 CPU"强制 llama.cpp 以及"AMD"排除 TRT-LLM。

## 问题

你的团队开始新的自托管 LLM 项目。一个工程师说 Ollama，另一个说 vLLM，第三个说"TGI 不是开箱即用吗？"三者在不同上下文中都对。没有一个对所有都对。

2026 年选择树重要：硬件第一，规模第二，工作负载第三。一个特定 2025 事件 — TGI 于 12 月 11 日进入维护模式 — 改变新项目的默认。

## 概念

### 五个引擎

| 引擎 | 最佳用途 | 注意事项 |
|------|----------|----------|
| **llama.cpp** | CPU / 边缘 / 最少依赖 / 最广模型支持 | CPU 上最快，完全控制 |
| **Ollama** | 开发笔记本，单用户，一键安装 | 比 llama.cpp 慢 15-30%；生产吞吐量 3 倍差距 |
| **TGI** | HF 生态系统，受监管行业 | **2025 年 12 月 11 日维护模式** |
| **vLLM** | 通用生产，100+ 用户 | 广泛生产默认；2026 年 2 月 v0.15.1 |
| **SGLang** | Agent 多轮，前缀密集工作负载 | 40 万以上 GPU 在生产中 |

### 硬件第一决策

**仅 CPU** → llama.cpp。Ollama 也可行但较慢。没有其他引擎在 CPU 上有竞争力。

**AMD GPU** → vLLM（AMD ROCm 支持）。SGLang 也可行。TRT-LLM 是 NVIDIA 锁定的，所以排除。

**NVIDIA Hopper（H100 / H200）** → vLLM 或 SGLang 或 TRT-LLM。三者都顶级。

**NVIDIA Blackwell（B200 / GB200）** → TRT-LLM 是吞吐量领导者（阶段 17 · 07）。vLLM 和 SGLang 紧随其后。

**Apple Silicon（M 系列）** → llama.cpp（Metal）。Ollama 包装这个。

### 规模第二决策

**1 用户 / 本地开发** → Ollama。一个命令，首 token 几秒内。

**10-100 用户 / 小团队** → vLLM 单 GPU。

**100-10k 用户 / 生产** → vLLM production-stack（阶段 17 · 18）或 SGLang。

**10k+ 用户 / 企业** → vLLM production-stack + 分离（阶段 17 · 17）+ LMCache（阶段 17 · 18）。

### 工作负载第三决策

**一般聊天 / 问答** → vLLM 在广泛默认上获胜。

**Agent 多轮（工具、规划、记忆）** → SGLang 的 RadixAttention（阶段 17 · 06）占主导。

**带重前缀重用的 RAG** → SGLang。

**代码生成** → vLLM 好；SGLang 在缓存上稍好。

**长上下文（128K+）** → vLLM + 分块预填充；SGLang + 分层 KV。

### TGI 维护陷阱

Hugging Face TGI 于 2025 年 12 月 11 日进入维护模式 — 仅错误修复。历史上：顶级可观测性，同类最佳 HF 生态系统集成（模型卡、安全工具），在原始吞吐量上稍落后于 vLLM。

对于 2026 年新项目：默认远离 TGI。现有 TGI 部署可以继续但最终应迁移。SGLang 和 vLLM 是更安全默认。

### 管道模式

开发（Ollama）→ 暂存（llama.cpp）→ 生产（vLLM）。全程相同 GGUF 或 HF 权重。工程师在笔记本上快速迭代；暂存镜像生产量化；生产是服务目标。

### Ollama 注意事项

Ollama 对开发很棒。它对共享生产不棒：Go HTTP 序列化增加开销，并发管理比 vLLM 简单，OpenTelemetry 支持落后。在它擅长的地方使用 Ollama — 单用户，一个命令 — 切换到 vLLM 用于共享。

### 自托管 vs 托管是单独决策

阶段 17 · 01（托管超大规模）、· 02（推理平台）涵盖托管。本课程假设你已决定自托管。自托管原因：数据驻留、自定义微调、规模上的总成本拥有、托管上不可用的领域模型。

### 你应该记住的数字

- TGI 维护模式：2025 年 12 月 11 日。
- vLLM v0.15.1：2026 年 2 月；PyTorch 2.10；Blackwell SM120 支持。
- SGLang 生产足迹：40 万以上 GPU。
- Ollama 吞吐量差距 vs llama.cpp：慢 15-30%；生产负载下 3 倍。

## 实践

`code/main.py` 是决策树遍历器：给定硬件 + 规模 + 工作负载，选择引擎并解释原因。

## 交付

本课程产出 `outputs/skill-engine-picker.md`。给定约束，选择引擎并编写迁移计划。

## 练习

1. 用你的硬件/规模/工作负载运行 `code/main.py`。输出是否匹配你的直觉？
2. 你的基础设施是 12 个 H100 和 8 个 MI300X AMD。什么引擎？为什么 TRT-LLM 不在考虑范围内？
3. 一个团队想在 2026 年使用 TGI 因为"它是我们知道的"。论证迁移案例。
4. Ollama 开发到 vLLM 生产：量化、配置和可观测性什么改变？
5. RAG 产品带 P99 前缀长度 8K 和跨租户高重用。选择引擎并与阶段 17 · 11 + 18 堆叠。

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| llama.cpp | "CPU 那个" | 最广模型支持，CPU 上最快 |
| Ollama | "笔记本那个" | 一键安装，开发级吞吐量 |
| TGI | "HF 的服务" | 自 2025 年 12 月维护模式 |
| vLLM | "默认" | 2026 年广泛生产基线 |
| SGLang | "agent 那个" | 前缀密集，RadixAttention |
| TRT-LLM | "NVIDIA 锁定" | Blackwell 吞吐量领导者，仅 NVIDIA |
| GGUF | "llama.cpp 格式" | 捆绑 K-quant 变体 |
| Production-stack | "vLLM K8s" | 阶段 17 · 18 参考部署 |
| 管道模式 | "开发→暂存→生产" | 相同权重上 Ollama → llama.cpp → vLLM |

## 延伸阅读

- [AI Made Tools — vLLM vs Ollama vs llama.cpp vs TGI 2026](https://www.aimadetools.com/blog/vllm-vs-ollama-vs-llamacpp-vs-tgi/)
- [Morph — llama.cpp vs Ollama 2026](https://www.morphllm.com/comparisons/llama-cpp-vs-ollama)
- [n1n.ai — 综合 LLM 推理引擎比较](https://explore.n1n.ai/blog/llm-inference-engine-comparison-vllm-tgi-tensorrt-sglang-2026-03-13)
- [PremAI — 2026 年 10 大 vLLM 替代方案](https://blog.premai.io/10-best-vllm-alternatives-for-llm-inference-in-production-2026/)
- [TGI 维护公告](https://github.com/huggingface/text-generation-inference) — 发行说明。
- [vLLM v0.15.1 发行说明](https://github.com/vllm-project/vllm/releases)
