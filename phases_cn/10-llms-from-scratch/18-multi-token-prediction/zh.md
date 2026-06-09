# Multi-Token Prediction (MTP)

> 从 GPT-2 到 Llama 3 的每个自回归 LLM 都在每个位置训练一个损失：预测下一个 token。DeepSeek-V3 在每个位置添加了第二个损失：预测之后的那个 token。额外的 14B 参数（在 671B 模型上）通过梯度流被蒸馏回主模型，训练好的 MTP 头在推理时被重新用作 80%+ 接受率的推测解码草稿。1.8× 的生成吞吐量免费获得。本课构建来自 DeepSeek 技术报告的顺序 MTP 模块，计算损失和共享头参数布局，并解释为什么 MTP 保留了因果链而 Gloeckle et al. 的原始并行 MTP 打破了它。

**类型:** Build
**语言:** Python（stdlib）
**前置条件:** Phase 10 · 04（预训练 mini GPT）、Phase 10 · 15（推测解码）
**时间:** ~60 分钟

## 学习目标

- 陈述 MTP 训练目标并推导跨预测深度的联合损失。
- 解释 Gloeckle et al. 的并行 MTP 头（2024）与 DeepSeek-V3 的顺序 MTP 模块之间的区别，以及为什么顺序设计保留因果链。
- 计算向预训练运行添加 MTP 模块的参数和内存开销。
- 从头实现一个 MTP 模块：共享嵌入、每深度 transformer 块、投影和共享输出头。

## 问题

Next-token 预测是标准的 LLM 训练目标。每个隐藏状态都被监督来精确预测一件事：紧随其后的 token。这是一个出奇弱的信号。序列中的大部分信息超越一个 token——结构、连贯性、事实性、算术流。模型必须通过在数万亿 token 上积累许多单 token 信号来学习这些。

MTP 问：如果每个隐藏状态都被监督来一次预测多个未来 token 呢？Gloeckle et al.（Meta, 2024）表明这有帮助。他们的实现在主干之上放了几个独立的输出头，每个预测不同的偏移。并行的，简单的，但头看到相同的隐藏状态而没有任何层次细化——预测没有因果链式连接，所以不能用于推测解码。

DeepSeek-V3（2024年12月）重新设计 MTP 为顺序模块，在每个预测深度保持因果链。模型从 `h_i^(0)` 预测 `t+1`，然后从组合了 `h_i^(0)` 和 `E(t+1)` 嵌入的新隐藏状态 `h_i^(1)` 预测 `t+2`，依此类推。每个深度是自己的小型 transformer 块。共享嵌入和共享输出头保持参数开销适度。在 DeepSeek-V3 的规模下，671B 主模型权重之上 MTP 模块中 14B 的额外参数。2% 的开销换来了更密集的训练信号和推理时现成的推测解码草稿。

本课从头构建单个 MTP 模块和 D 深度损失。数学简洁。实现 150 行。

## 概念

### 顺序 MTP 配方

DeepSeek-V3 在主模型之上添加 `D` 个 MTP 模块。每个模块 `k`（对于 `k = 1..D`）预测深度 `k` 的 token——即给定到位置 `i` 的前缀时的 `t_{i+k}`。

模块 `k` 由以下组成：

- 一个具有自己的注意力和 MLP 的 transformer 块 `T_k`。
- 一个投影矩阵 `M_k`，组合前一深度的隐藏状态与下一深度 ground-truth token 的嵌入。
- 共享嵌入 `E`（与主模型相同）。
- 共享输出头 `Out`（与主模型相同）。

训练时，对于到位置 `i` 的前缀，每深度隐藏状态为：

```
h_i^(0) = 位置 i 的主模型主干
h_i^(k) = T_k( M_k * concat(RMSNorm(h_i^(k-1)), RMSNorm(E(t_{i+k}))) )   for k >= 1
```

每深度预测为：

```
logits_{i+k} = Out(h_i^(k-1))   for k = 1..D
```

每深度损失为针对 ground-truth `t_{i+k}` 的交叉熵：

```
L_k = CE(logits_{i+k}, t_{i+k})
```

跨深度的联合损失：

```
L_MTP = (lambda / D) * sum_{k=1..D} L_k
```

`lambda` 是一个小的权重因子——DeepSeek-V3 在训练前 10% 使用 0.3，之后使用 0.1。总训练损失为 `L_main + L_MTP`。

### 为什么是顺序而不是并行

Gloeckle 的原始并行 MTP 有 D 个输出头，每个直接应用于 `h_i^(0)`。每个头从相同的主干隐藏状态预测 `t_{i+k}`。训练没问题，但预测不是相互条件化的。你不能用 `head_1` 的输出来帮助 `head_2`——头是并行触发的。

DeepSeek-V3 的顺序设计从 `h_i^(k-1)` 加上实际的 next-token 嵌入 `E(t_{i+k})` 构建 `h_i^(k)`。这保留了因果链：要预测 `t_{i+k+1}`，深度 `k+1` 的模块看到 `t_{i+k}` 处的内容。这在结构上与自回归解码器消费自身输出的方式相同——使 MTP 模块可直接用作推测解码草稿。

推理时：将 `h_i^(k-1)` 和草稿的 `t_{i+k}` 输入模块 `k+1`，获得 `t_{i+k+1}` 的预测。重复。这正是 EAGLE 风格的草稿，使用训练好的 MTP 模块作为草稿网络。DeepSeek-V3 报告第一个 MTP 模块 80%+ 接受率和约 1.8× 加速。

### 参数核算

对于隐藏 `h` 和词表 `V` 的模型：

- 主模型：数十亿参数，加上大小为 `V * h` 的一个输出头。
- 共享输出头：复用主模型的头。无额外参数。
- 共享嵌入：复用主模型的嵌入。无额外参数。
- 每 MTP 模块：
  - 投影 `M_k`：`(2h) * h = 2h^2`。
  - Transformer 块 `T_k`：注意力（MHA 为 `4h^2`）加 MLP（通常比例 8/3 的 SwiGLU 为 `8h^2`）。每块约 `12h^2`。

每模块总额外：`~14h^2`。对于 DeepSeek-V3 的 `h = 7168`，D = 1 模块：纸上约 `~14 * 7168^2 = ~720M` 参数。DeepSeek-V3 报告 14B——差异主要因为 MTP 模块中的专家层也是 MoE。

### 推测解码的回报

预训练期间，MTP 模块使训练减慢约 10%（更多前向计算，额外损失）。回报是双重的：

1. 更密集的训练信号。每个隐藏状态看到 D+1 个监督目标。在 MMLU、GSM8K、MATH、HumanEval 上的效果：DeepSeek-V3 消融中一致的几个百分点改进。

2. 推理时免费的推测解码草稿。MTP 模块已经被训练来预测接下来的几个 token。重新用作草稿网络，它提供 80%+ 的接受率。在这个水平下，N=3 或 N=5 的推测解码给出 1.8× 吞吐量。10% 的训练时间成本在你第一次运行推理时就回本了。

### 与 EAGLE 的关系

EAGLE 在预训练后单独训练一个小的草稿模型。MTP 将草稿烘焙到预训练中。两种方法通过不同的管道收敛到相似的接受率：

| 维度 | EAGLE-3 | MTP (DeepSeek-V3) |
|------|---------|------------------|
| 何时训练 | 预训练后 | 预训练期间 |
| 向后兼容现有权重 | 是 | 否（需要重新训练） |
| 草稿参数 | 1-2 个 transformer 层 | 1 个 transformer 块 + 投影 |
| 接受率 | 0.88-0.92 | 深度 1 时 0.80+ |
| 加速之外的收益 | 仅推测解码 | 更密集的训练信号 + 加速 |

## 构建

`code/main.py` 从头到尾构建单个 MTP 模块：共享嵌入、投影、transformer 块、共享输出头。然后在短合成序列上计算每深度交叉熵损失并按组件打印参数计数。32 个 token 的玩具词表使数字可读。

### 步骤 1：共享嵌入表

单个 `vocab_size x hidden` 表被主模型和每个深度的每个 MTP 模块使用。不是第二个副本——字面上是同一个张量。

### 步骤 2：每深度组合

```python
def combine(prev_hidden, next_token_embed, M_k):
    # 沿特征维度拼接，然后投影回隐藏维度
    concat = rms_norm(prev_hidden) + rms_norm(next_token_embed)  # 向量加法替代
    projected = matvec(M_k, concat)
    return projected
```

真实的 DeepSeek-V3 将两个 RMSNorm 向量拼接到 `[2h]` 并用 `h x 2h` 矩阵投影。玩具为了 stdlib 简洁使用向量加法。

### 步骤 3：深度 k 的 transformer 块

自注意力加 MLP。在玩具中，一层线性注意力块和 SwiGLU MLP 保持结构可见，无需 numpy。

### 步骤 4：共享输出头

复用主模型的输出投影。词表上的 logits。

### 步骤 5：每深度损失

softmax(logits) 针对偏移 `k` 处的 ground-truth token 的交叉熵。使用 `lambda / D` 缩放因子跨深度聚合。

### 步骤 6：参数核算

打印总参数计数、共享（嵌入、头）计数和每模块额外计数。展示 MTP 额外与主模型大小的比率。

## 使用

MTP 已集成到 DeepSeek-V3（2024年12月）和 DeepSeek-R1 系列中。推理时：

- DeepSeek 自己的服务栈开箱即用地将 MTP 模块用作推测解码器。
- 截至 2026 年 4 月，vLLM 和 SGLang 有 DeepSeek-V3 MTP 的集成路径。
- AMD 的 ROCm SGLang 教程展示了在 V3 检查点上测量 1.8× 加速的特定 MTP 推测解码配置。

何时在新的预训练运行中使用 MTP：

- 你控制完整的预训练管道并想存储更密集的训练信号。
- 你知道将大规模服务模型并想免费获得推测解码。
- 你的隐藏大小至少 4096。在 1B 规模下开销大于收益。

何时不用：

- 微调现有的预训练密集模型。MTP 模块未被训练。
- 需要干净基线进行比较的研究模型。MTP 改变了架构。

## 发布

本课生成 `outputs/skill-mtp-planner.md`。给定预训练运行规范（模型大小、数据、计算），它返回集成 MTP 的计划：深度数 D、`lambda` 调度、内存开销和推理时推测解码的接线。

## 练习

1. 运行 `code/main.py`。展示随着合成信号增强，每深度损失单调下降。修改合成为固定模式并验证深度 1 和深度 2 损失都收敛。

2. 计算密集 70B 模型（隐藏 8192，80 层）带 D=1 MTP 模块的参数开销。与 DeepSeek-V3 报告的 14B 开销比较。解释为什么 DeepSeek 的数字更高：MTP transformer 块继承了相同的 MoE 结构，膨胀了每模块参数计数。

3. 在玩具中实现 D=2：添加第二个 MTP 模块，接受 h^(1) 并预测 `t_{i+2}`。验证联合损失和参数核算匹配 DeepSeek 论文的方程 19-21。

4. 将玩具切换为并行 MTP（Gloeckle 风格）：在主隐藏状态之上添加 D 个输出头，每个预测不同的偏移。测量每深度损失与顺序版本在相同合成信号上的比较。顺序版本应产生更低的深度 k 损失（k > 1），因为它以中间预测为条件。

5. 将训练好的 MTP 模块用作 EAGLE 风格草稿：在推理时调用模块 k 提议 `t_{i+k}`。在保留序列上测量这些草稿 token 与主模型预测的接受率。如果你在玩具上达到 50%+，你就复现了经验性的 MTP 作为草稿的属性。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------|----------|
| MTP module | "额外损失块" | 一个小型 transformer 块加投影，预测主模型之前 `k` 个位置的 token |
| Prediction depth | "哪个偏移" | 整数 `k`，模块 `k` 从到位置 `i` 的前缀预测 `t_{i+k}` |
| Parallel MTP | "Gloeckle 风格" | 相同主干隐藏状态上的 D 个独立头，无条件链 |
| Sequential MTP | "DeepSeek-V3 风格" | 每个模块以前一深度的隐藏状态加下一个 token 的嵌入为条件；保留因果链 |
| Shared output head | "复用主头" | MTP 模块调用主模型的 LM 头，不是单独的输出投影 |
| Shared embedding | "复用主表" | 相同的词表嵌入表在所有地方使用；无重复参数 |
| Projection matrix M_k | "组合隐藏 + 下一个 token" | `h x 2h` 线性层，将前一隐藏状态和目标 token 嵌入折叠到下一深度的输入 |
| Joint loss L_MTP | "平均额外损失" | 每深度交叉熵损失的算术平均，由 `lambda` 缩放 |
| Acceptance rate at depth 1 | "MTP 草稿正确的频率" | D=1 MTP 模块的 top-1 预测等于主模型 top-1 预测的比率；DeepSeek-V3 上 80%+ |
| Lambda weighting | "额外损失重要性" | 每深度缩放因子；训练开始时 DeepSeek-V3 上 0.3，之后 0.1 |

## 延伸阅读

- [DeepSeek-AI — DeepSeek-V3 Technical Report (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437) — 完整的顺序 MTP 描述（第 2.2 节），包括联合损失方程和推理时 1.8× 加速
- [Gloeckle et al. — Better & Faster Large Language Models via Multi-token Prediction (arXiv:2404.19737)](https://arxiv.org/abs/2404.19737) — DeepSeek 设计改进的并行 MTP 基线
- [DeepSeek-V3 model card on Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V3) — 总计 685B（671B 主模型 + 14B MTP），部署说明
- [Leviathan et al. — Fast Inference from Transformers via Speculative Decoding (arXiv:2211.17192)](https://arxiv.org/abs/2211.17192) — MTP 适用的推测解码框架
- [Li et al. — EAGLE-3 (arXiv:2503.01840)](https://arxiv.org/abs/2503.01840) — EAGLE 2025 草稿架构，MTP 的竞争对象
