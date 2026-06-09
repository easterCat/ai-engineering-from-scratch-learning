# 开放模型：架构详解

> 你在第 04 课从头构建了 GPT-2 Small。2026 年的前沿开放模型是同一家族加上五六个具体的改变。RMSNorm 取代 LayerNorm。SwiGLU 取代 GELU。RoPE 取代学习位置。GQA 或 MLA 取代全 MHA。规模化时的混合专家。你已经知道的数学覆盖了 95% 的它们。本课并排阅读 Llama 3、DeepSeek-V3、Mixtral、Qwen 和 Gemma，并命名每个架构偏离的确切行。

**类型:** Learn
**语言:** Python（stdlib）
**前置条件:** Phase 10, Lessons 04, 05, 12（预训练、规模化、推理）
**时间:** ~45 分钟

## 学习目标

- 阅读 Llama 3、Mistral、Mixtral、Gemma 2、Qwen 2.5 和 DeepSeek-V3 的 config.json 并解释每个字段
- 命名每个模型相对于 GPT-2 Small 的具体架构改变，并从第一原理证明它
- 仅从其配置计算任何开放模型的参数计数、KV 缓存大小和激活内存
- 给定延迟、内存和能力约束，为部署目标选择正确的开放模型

## 问题

在第 04 课你写了 350 行 numpy 得到了一个 GPT-2 形状的模型。Llama 3 405B 有 200 页的技术报告。你的直觉是这些是不同的东西。它们不是。200 页描述的是同一对象加上五个或六个有充分动机的修改，加上一千个关于规模化的实现细节。骨架——嵌入、transformer 块、注意力、MLP、归一化、头——没有改变。

本课是一个差异对比。对于每个主要开放模型家族，我们精确列出从 GPT-2 改变了什么、为什么以及代价是什么。完成后你可以阅读新的模型卡并心理翻译回 GPT-2 基线。

实际回报是当 Meta 发布 Llama 5 或 DeepSeek 发布 V4 时，你不需要新的心智模型。你会看配置，看到哪些知名旋钮移动了，知道下游影响是什么。2026 年的架构是有限的工具箱。每个新模型选择不同的子集。

## 概念

### 不变的核心

所有自回归开放模型共享：

- Token 嵌入矩阵（vocab_size x hidden_dim）。
- N 个解码器块的堆叠：归一化、自注意力、残差、归一化、MLP、残差。
- 最终归一化和线性头投影到 vocab_size（通常与嵌入权重绑定）。
- 因果掩码、next-token 交叉熵损失。

这就是形状。其余是旋钮。

### 实际移动的六个旋钮

在每个 2024-2026 前沿开放模型中，同样的六个设计选择被反复选择：

1. **归一化。** LayerNorm -> RMSNorm。
2. **位置编码。** 学习绝对位置 -> RoPE（加变体：YaRN、NTK）。
3. **激活。** GELU -> SwiGLU（或 GeGLU）。
4. **注意力头共享。** MHA -> GQA -> MQA -> MLA。
5. **密集 vs 稀疏 MLP。** 密集 -> 混合专家。
6. **Pre-norm 放置。** Pre-norm 保留。Post-norm 消失。

其他所有（学习率调度、数据混合、批量大小、上下文长度）在训练配置中，不在架构中。六个旋钮。

### 旋钮 1：RMSNorm

LayerNorm 减均值、除以标准差、缩放和偏移。RMSNorm 只保留缩放：

```
RMSNorm(x) = x / sqrt(mean(x^2) + eps) * gamma
```

无均值减法。无偏移。每 token 少一次 matmul。Zhang 和 Sennrich（2019）认为它在机器翻译上匹配 LayerNorm 同时快 10%。每个现代开放模型运行它。

代价：无。收益：小幅吞吐量赢，更简单代码。

### 旋钮 2：RoPE

学习位置嵌入在 GPT-2 中是 1024 槽的查找表。上下文 1025 超出表尾。模型不能外推超过训练长度。

旋转位置嵌入（RoPE, Su et al. 2021）在注意力点积之前通过旋转每对 Q 和 K 向量注入位置。旋转角度是位置的确定函数，所以没有需要学习的，没有会用完的。通过缩放技巧（NTK 感知插值、YaRN），在 8k 上下文上训练的模型可以在推理时拉伸到 128k，精度损失适度。

```
q_rotated = rotate(q, angle(pos))
k_rotated = rotate(k, angle(pos))
score = q_rotated . k_rotated
```

每个 Llama、Mistral、Qwen、DeepSeek 和 Gemma 使用 RoPE。Gemma 2 使用混合（大多数层 RoPE，其他层局部滑动窗口注意力）。

### 旋钮 3：SwiGLU

GPT-2 的 MLP 是 `x -> gelu(xW1 + b1) -> (...)W2 + b2`。SwiGLU（Shazeer 2020）用门控乘积替换激活：

```
SwiGLU(x) = (xW1) * sigmoid(xW1) * xV
```

两个并行投影而不是一个，由 Swish 激活门控。经验上每参数困惑度更强。Llama 2 采用它，所有人跟随。MLP 的隐藏大小通常设置使总参数数匹配原始密集 MLP：如果 GPT-2 用 `ff_dim = 4 * hidden`，SwiGLU 用 `ff_dim = (2/3) * 4 * hidden = 8/3 * hidden`。

### 旋钮 4：注意力头共享

GPT-2 使用**多头注意力（MHA）**：每个头有自己的 Q、K、V 投影。

**多查询注意力（MQA, Shazeer 2019）**在所有头之间共享一个 K 和一个 V。将 KV 缓存减少 num_heads 倍，典型模型上是 12 到 32 倍减少。准确率在困难基准上略有下降。

**分组查询注意力（GQA, Ainslie et al. 2023）**是中间地带：G 组 Q 头共享一个 K 和一个 V。Llama 3 8B 使用 GQA，32 个 Q 头和 8 个 KV 头（G=8），所以 KV 缓存比全 MHA 缩小 4 倍。

**多头潜在注意力（MLA, DeepSeek 2024）**将 K 和 V 压缩到共享低秩潜在中，按头投影回来。进一步减少 KV 缓存同时保持每头表达力。DeepSeek-V2 和 V3 依赖此实现长上下文性能。

| 方案 | KV 头 | KV 缓存 | 准确率 |
|------|-------|---------|--------|
| MHA | num_heads | 完整 | 最好 |
| GQA | num_groups (G < num_heads) | num_heads / G 缩减 | 接近 MHA |
| MQA | 1 | num_heads 缩减 | 小幅下降 |
| MLA | 潜在，按头解压 | 比 MQA 更小 | 接近 MHA |

对于任何超过约 13B 参数的模型，GQA 或 MLA 实际上是必需的。规模化下的全 MHA 是 KV 缓存灾难。

### 旋钮 5：混合专家

密集 MLP 对每个 token 激活其所有参数。MoE MLP 每块有 K 个专家和一个路由器，为每个 token 选择 top-k 个专家（通常 top-2）。只有这些专家的权重对该 token 经历前向。

```
router_logits = xW_r
indices, weights = top_k(router_logits, k=2)
output = sum_i weights[i] * expert[indices[i]](x)
```

吸引力：你可以有 64 个大小 7B 的专家（所以总参数数巨大），同时每个 token 只运行其中 2 个（所以每 token 计算匹配密集 7B 模型）。Mixtral 8x7B 总共 47B 参数但每个 token 只激活 13B。DeepSeek-V3 总共 671B 参数但每个 token 只激活 37B。

```mermaid
graph LR
    I["Token 隐藏状态"] --> R["路由器\n(linear -> softmax)"]
    R --> T["Top-k 选择"]
    T --> E1["专家 1\n(MLP)"]
    T --> E2["专家 2\n(MLP)"]
    T --> EN["专家 64\n(MLP, 未使用)"]
    E1 --> S["加权求和"]
    E2 --> S
    S --> O["输出"]

    style EN fill:#eeeeee,stroke:#999,color:#999
    style E1 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style E2 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style R fill:#1a1a2e,stroke:#e94560,color:#fff
```

优点：相同计算，更多参数，更好容量。缺点：专家内存仍然需要放在某处（所以服务需要比密集等价物更多 VRAM），路由器负载均衡很难，对齐期间微调路由器是自己的研究领域。

### 旋钮 6：Pre-norm 保留

原始 transformer 在每个子层后应用层归一化。GPT-2 之后的每个开放模型将其放在每个子层*之前*。Pre-norm 在深度上严格更容易训练。没什么可争论的。

### 逐模型对比

这是使所有这些具体化的表格。

| 模型 | 年份 | 总参数 | 活跃参数 | 归一化 | 激活 | 位置 | 注意力 | MoE | 上下文 |
|------|------|--------|---------|--------|------|------|--------|-----|--------|
| GPT-2 Small | 2019 | 124M | 124M | LayerNorm | GELU | 学习 | MHA (12 heads) | 否 | 1k |
| Llama 3 8B | 2024 | 8B | 8B | RMSNorm | SwiGLU | RoPE | GQA (32/8) | 否 | 128k |
| Llama 3 70B | 2024 | 70B | 70B | RMSNorm | SwiGLU | RoPE | GQA (64/8) | 否 | 128k |
| Llama 3 405B | 2024 | 405B | 405B | RMSNorm | SwiGLU | RoPE | GQA (128/16) | 否 | 128k |
| Mistral 7B | 2023 | 7.2B | 7.2B | RMSNorm | SwiGLU | RoPE | GQA | 否 | 32k |
| Mixtral 8x7B | 2023 | 47B | 13B | RMSNorm | SwiGLU | RoPE | GQA | 是 (8 专家, top-2) | 32k |
| Gemma 2 9B | 2024 | 9B | 9B | RMSNorm (pre+post) | GeGLU | RoPE + 滑动 | GQA | 否 | 8k |
| Qwen 2.5 72B | 2024 | 72B | 72B | RMSNorm | SwiGLU | RoPE (YaRN) | GQA (64/8) | 否 | 128k |
| DeepSeek V2 236B | 2024 | 236B | 21B | RMSNorm | SwiGLU | RoPE | MLA | 是 (160 专家, top-6) | 128k |
| DeepSeek V3 | 2024 | 671B | 37B | RMSNorm | SwiGLU | RoPE | MLA | 是 (256 专家, top-8) | 128k |

扫描列。RMSNorm 是通用的。SwiGLU 或其 GeGLU 表亲是通用的。RoPE 是通用的。GQA 在 7B 之上是通用的，除非被 MLA 替换。MoE 是顶端的差异化因素。

### 阅读 config.json

Llama 3 8B 配置：

```
{
  "hidden_size": 4096,
  "intermediate_size": 14336,
  "num_hidden_layers": 32,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "max_position_embeddings": 131072,
  "rope_theta": 500000.0,
  "rms_norm_eps": 1e-5,
  "vocab_size": 128256
}
```

每个字段对应你已经实现的东西。

- `hidden_size`：嵌入维度。
- `intermediate_size`：MLP 隐藏大小（3.5 倍 hidden——SwiGLU 数学）。
- `num_hidden_layers`：堆叠深度。
- `num_attention_heads`：Q 头。
- `num_key_value_heads`：KV 头（GQA）。
- `max_position_embeddings`：训练上下文长度。
- `rope_theta`：RoPE 基础频率。Meta 将其从默认 10k 缩放至 500k 用于长上下文外推。
- `rms_norm_eps`：数值稳定性。
- `vocab_size`：token 数。

仅从这些你计算总参数、KV 缓存和峰值激活内存。精确公式见 `code/main.py`。

### 激活内存预算

激活在几十亿参数之上主导训练内存。预训练经验法则（带梯度检查点）：

```
activation_mem ~ batch_size * seq_len * hidden_size * num_layers * bytes_per_element
```

Llama 3 8B 批量 1、seq 8192、BF16、32 层、hidden 4096：仅激活带检查点约 8 GB，不带检查点 40 GB。这就是为什么 flash-attention 和 ring-attention 重要——它们重写注意力计算使激活放得下。

### KV 缓存预算

最大上下文推理：

```
kv_cache = 2 * num_layers * num_kv_heads * head_dim * max_seq_len * bytes_per_element
```

Llama 3 8B 128k 上下文、BF16、head_dim = hidden / num_heads = 128：
`2 * 32 * 8 * 128 * 131072 * 2 = 17.2 GB` 每序列。

8B 权重 BF16 下 16 GB。单个 128k 序列的 KV 缓存比权重大。这是驱动 GQA、MLA 和 KV 缓存量化的内存压力。

### 每个模型何时获胜

- **单 80GB GPU，无 MoE**：Llama 3 8B、Mistral 7B、Gemma 2 9B。易于服务，广泛工具。
- **单节点（8x80GB），大容量**：Llama 3 70B、Qwen 2.5 72B。最高密集开放能力。
- **最大开放能力，接受 MoE 复杂性**：DeepSeek V3、Mixtral 8x22B。每活跃 FLOP 最佳能力。
- **长上下文需求**：Llama 3（RoPE 缩放 128k）、DeepSeek（MLA 优势）。
- **低延迟服务**：Gemma 2 9B（滑动窗口减少长上下文计算）。

## 构建

本课代码是计算器。给定任何 config.json，它按组件打印参数计数、最大上下文时的 KV 缓存、SwiGLU MLP 比率和架构的简短判断（密集/GQA/MLA/MoE）。

```python
config = {
    "hidden_size": 4096, "intermediate_size": 14336,
    "num_hidden_layers": 32, "num_attention_heads": 32,
    "num_key_value_heads": 8, "vocab_size": 128256,
    "max_position_embeddings": 131072,
}
```

脚本逐字段遍历架构，计算嵌入、注意力（带 GQA 缩减）、MLP（带 SwiGLU 扩展）、layernorm 和头的参数计数。然后计算声明上下文长度的 KV 缓存并打印摘要。

实现见 `code/main.py`。

## 使用

在脚本中捆绑的 Llama 3 8B、Mistral 7B、Mixtral 8x7B 和 DeepSeek V3 配置上运行计算器。比较参数细分。注意 MoE 模型的总参数数使密集模型相形见绌但活跃参数数通常更小。注意 DeepSeek V3 的 KV 缓存比 Llama 3 405B 的更小尽管总参数更多——这就是 MLA 的作用。

然后插入你本地任何模型的配置，阅读摘要，决定它是否适合你的 GPU。

## 发布

本课生成 `outputs/skill-open-model-picker.md`。给定部署目标（GPU 类型、VRAM、上下文长度、延迟预算）和任务配置（聊天、代码、推理、长上下文），它推荐一个开放模型、第 11 课的量化方案和第 12 课的推理栈，对六个架构旋钮给出明确推理。

## 练习

1. 从 HuggingFace 阅读 Qwen 2.5 72B 配置。从头计算总参数。与 HF 报告的值比较并找出任何差异来自哪里（头维度舍入、KV 共享因子等）。

2. DeepSeek V3 使用 256 专家 top-8 路由。计算激活专家与总专家的比率并与 Mixtral 8x7B 的 8 中 top-2 比较。从稀疏（25%）到更密集稀疏（3%）的转变对每 FLOP 容量意味着什么？

3. 计算 Llama 3 405B 在 128k 上下文时 FP8 和 BF16 的 KV 缓存。FP8 下是 BF16 数字的一半。你可以在单个 8xH100 节点（每个 80GB = 总共 640GB，减去权重内存）上服务多少并行序列？

4. Gemma 2 交替全注意力和滑动窗口注意力层。写出当一半层使用 4096 token 滑动窗口代替完整上下文时的 KV 缓存数学。在 8k 总上下文时节省多少内存？

5. 找一个在本课编写后发布的最近前沿开放模型。识别它选择了六个旋钮中的哪个以及是否引入了第七个旋钮。新架构发布时课程会感觉过时——目标是更新你的表格而不重建你的心智模型。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------|----------|
| RMSNorm | "没有均值的 LayerNorm" | 仅按均方根归一化，带学习缩放——更便宜且与 LayerNorm 可比 |
| RoPE | "旋转位置" | 在 2D 对中按依赖位置的角度旋转每对 Q 和 K 向量——通过缩放技巧外推超过训练长度 |
| SwiGLU | "新 MLP 激活" | 带 Swish 的门控线性单元：`(xW1) * sigmoid(xW1) * xV`——2024+ 每个开放模型中的标准 |
| GQA | "中间注意力" | 分组查询注意力：G 组 Q 头共享一个 K 和一个 V 头——在没有 MQA 准确率损失下缩小 KV 缓存 |
| MLA | "DeepSeek 的注意力" | 多头潜在注意力：将 K/V 压缩到共享低秩潜在，按头解压——大型模型最小的 KV 缓存 |
| MoE | "稀疏专家" | 混合专家：每块 N 个 MLP，路由器为每个 token 选择 top-k——巨大总参数，小活跃参数 |
| Top-k routing | "每个 token 选 k 个专家" | 路由器计算每个专家的分数并激活最高的 k 个——典型 k 从 2（Mixtral）到 8（DeepSeek） |
| YaRN | "拉伸 RoPE" | 另一个 RoPE 扩展——在推理时插值旋转角度将上下文从 8k 扩展到 128k+ |
| Sliding-window attention | "不关注一切" | 每个 token 只关注最后 W 个 token——将每 token 注意力成本限制在 O(W)，用于 Gemma 2 和早期 Mistral |
| Active params | "每个 token 运行什么" | MoE 模型中每个 token 经历前向的参数计数（比总参数小得多）——控制每 token FLOP |

## 延伸阅读

- [Dubey et al., 2024 -- "The Llama 3 Herd of Models"](https://arxiv.org/abs/2407.21783) — 密集 Llama 3 系列的架构和训练参考
- [DeepSeek-AI, 2024 -- "DeepSeek-V3 Technical Report"](https://arxiv.org/abs/2412.19437) — MLA 加无辅助损失负载均衡加 671B MoE
- [Jiang et al., 2024 -- "Mixtral of Experts"](https://arxiv.org/abs/2401.04088) — 规范 MoE 开放模型论文
- [Su et al., 2021 -- "RoFormer: Enhanced Transformer with Rotary Position Embedding"](https://arxiv.org/abs/2104.09864) — RoPE 论文
- [Shazeer, 2020 -- "GLU Variants Improve Transformer"](https://arxiv.org/abs/2002.05202) — SwiGLU、GeGLU 等
- [Ainslie et al., 2023 -- "GQA: Training Generalized Multi-Query Transformer Models"](https://arxiv.org/abs/2305.13245) — GQA 论文
- [Gemma 2 Team, 2024 -- "Gemma 2: Improving Open Language Models at a Practical Size"](https://arxiv.org/abs/2408.00118) — 混合全+滑动注意力，pre+post-norm
- [Qwen Team, 2024 -- "Qwen 2.5 Technical Report"](https://arxiv.org/abs/2412.15115) — YaRN 上下文扩展和长上下文训练配方
