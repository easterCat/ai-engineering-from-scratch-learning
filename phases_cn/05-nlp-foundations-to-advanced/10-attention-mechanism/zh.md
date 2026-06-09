# 注意力机制 — 突破

> 解码器不再眯着眼睛看压缩的摘要，而是开始查看整个源序列。这之后的一切都是注意力加上工程。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段 5 · 09 (序列到序列模型)
**时间：** ~45 分钟

## 问题描述

第 09 课以一个有分寸的失败结束。在玩具复制任务上训练的 GRU 编码器-解码器从长度 5 时的 89% 准确率下降到长度 80 时的接近随机水平。原因是结构性的，而不是训练错误：编码器获取的每一比特信息都必须放入一个固定大小的隐藏状态中，而解码器从未看到其他任何东西。

Bahdanau、Cho 和 Bengio 在 2014 年发表了一个三行修复方案。不再只给解码器最终的编码器状态，而是保留每个编码器状态。在每个解码器步骤，计算编码器状态的加权平均，其中权重表示"解码器现在需要查看编码器位置 `i` 的程度？"那个加权平均就是上下文，它在每个解码器步骤都会变化。

这就是全部思想。Transformer 扩展了它。自注意力将其应用于单个序列。多头注意力并行运行它。但 2014 年的版本已经突破了瓶颈，一旦你有了它，转向 transformer 就是工程问题，而非概念问题。

## 核心概念

![Bahdanau 注意力：解码器查询所有编码器状态](../assets/attention.svg)

在每个解码器步骤 `t`：

1. 使用前一个解码器隐藏状态 `s_{t-1}` 作为**查询**。
2. 对每个编码器隐藏状态 `h_1, ..., h_T` 进行评分。每个编码器位置一个标量。
3. 对分数进行 softmax 得到注意力权重 `α_{t,1}, ..., α_{t,T}`，总和为 1。
4. 上下文向量 `c_t = Σ α_{t,i} * h_i`。编码器状态的加权平均。
5. 解码器取 `c_t` 加上前一个输出 token，产生下一个 token。

加权平均是关键。当解码器需要将"Je"翻译为"I"时，它对"Je"对应的编码器状态赋予高权重，其他赋予低权重。当需要"not"时，它对"pas"赋予高权重。上下文向量在每一步都重新塑造。

## 形状（每个人都会踩的坑）

这是每个注意力实现第一次都会出错的地方。请慢慢阅读。

| 事物 | 形状 | 备注 |
|------|------|------|
| 编码器隐藏状态 `H` | `(T_enc, d_h)` | 如果是 BiLSTM，`d_h = 2 * d_hidden` |
| 解码器隐藏状态 `s_{t-1}` | `(d_s,)` | 一个向量 |
| 注意力分数 `e_{t,i}` | 标量 | 每个编码器位置一个 |
| 注意力权重 `α_{t,i}` | 标量 | 对所有 `i` 进行 softmax 之后 |
| 上下文向量 `c_t` | `(d_h,)` | 与编码器状态相同形状 |

**Bahdanau（加性）分数。** `e_{t,i} = v_α^T * tanh(W_a * s_{t-1} + U_a * h_i)`。

- `s_{t-1}` 形状为 `(d_s,)`，`h_i` 形状为 `(d_h,)`。
- `W_a` 形状为 `(d_attn, d_s)`。`U_a` 形状为 `(d_attn, d_h)`。
- 它们在 tanh 内的和形状为 `(d_attn,)`。
- `v_α` 形状为 `(d_attn,)`。与 `v_α` 的内积坍缩为标量。**这就是 `v_α` 的作用。** 它不是魔法。它是将注意力维度向量转换为标量分数的投影。

**Luong（乘性）分数。** 三种变体：

- `dot`：`e_{t,i} = s_t^T * h_i`。要求 `d_s == d_h`。硬约束。如果你的编码器是双向的，跳过它。
- `general`：`e_{t,i} = s_t^T * W * h_i`，其中 `W` 形状为 `(d_s, d_h)`。消除了等维约束。
- `concat`：本质上是 Bahdanau 形式。很少使用，因为前两种更便宜。

**一个值得命名的 Bahdanau / Luong 陷阱。** Bahdanau 使用 `s_{t-1}`（生成当前词*之前*的解码器状态）。Luong 使用 `s_t`（生成*之后*的状态）。混淆它们会产生微妙的错误梯度，极难调试。选择一篇论文并坚持其约定。

## 动手实践

### 步骤 1：加性（Bahdanau）注意力

```python
import numpy as np


def additive_attention(decoder_state, encoder_states, W_a, U_a, v_a):
    projected_dec = W_a @ decoder_state
    projected_enc = encoder_states @ U_a.T
    combined = np.tanh(projected_enc + projected_dec)
    scores = combined @ v_a
    weights = softmax(scores)
    context = weights @ encoder_states
    return context, weights


def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()
```

对照上表检查你的形状。`encoder_states` 形状为 `(T_enc, d_h)`。`projected_enc` 形状为 `(T_enc, d_attn)`。`projected_dec` 形状为 `(d_attn,)` 并进行广播。`combined` 形状为 `(T_enc, d_attn)`。`scores` 形状为 `(T_enc,)`。`weights` 形状为 `(T_enc,)`。`context` 形状为 `(d_h,)`。完成。

### 步骤 2：Luong dot 和 general

```python
def dot_attention(decoder_state, encoder_states):
    scores = encoder_states @ decoder_state
    weights = softmax(scores)
    return weights @ encoder_states, weights


def general_attention(decoder_state, encoder_states, W):
    projected = W.T @ decoder_state
    scores = encoder_states @ projected
    weights = softmax(scores)
    return weights @ encoder_states, weights
```

每个三行。这就是 Luong 论文发表的原因。在大多数任务上准确率相同，代码量少得多。

### 步骤 3：一个实际的数值示例

给定三个编码器状态（大致对应"cat"、"sat"、"mat"）和一个与第一个最对齐的解码器状态，注意力分布集中在位置 0。如果解码器状态移动到与最后一个对齐，注意力移动到位置 2。上下文向量随之变化。

```python
H = np.array([
    [1.0, 0.0, 0.2],
    [0.5, 0.5, 0.1],
    [0.1, 0.9, 0.3],
])

s_close_to_cat = np.array([0.9, 0.1, 0.2])
ctx, w = dot_attention(s_close_to_cat, H)
print("weights:", w.round(3))
```

```
weights: [0.464 0.305 0.231]
```

第一行获胜。然后将解码器状态移近第三个编码器状态，观察权重变化。就是这样。注意力就是显式对齐。

### 步骤 4：为什么这是通向 transformer 的桥梁

将上述语言转换为 Q/K/V：

- **Query** = 解码器状态 `s_{t-1}`
- **Key** = 编码器状态（我们对之评分的东西）
- **Value** = 编码器状态（我们加权求和的东西）

在经典注意力中，key 和 value 是同一事物。自注意力将它们分开：你可以用一个序列查询自身，K 和 V 使用不同的学习投影。多头注意力使用不同的学习投影并行运行它。Transformer 将整个阶段堆叠多次并去掉 RNN。

数学相同。形状相同。从 Bahdanau 注意力到缩放点积注意力的教学跳跃主要是符号表示的差异。

## 实际应用

PyTorch 和 TensorFlow 直接提供注意力。

```python
import torch
import torch.nn as nn

mha = nn.MultiheadAttention(embed_dim=128, num_heads=8, batch_first=True)
query = torch.randn(2, 5, 128)
key = torch.randn(2, 10, 128)
value = torch.randn(2, 10, 128)

output, weights = mha(query, key, value)
print(output.shape, weights.shape)
```

```
torch.Size([2, 5, 128]) torch.Size([2, 5, 10])
```

这就是一个 transformer 注意力层。查询 batch 为 5 个位置，key/value batch 为 10 个位置，每个 128 维，8 个头。`output` 是新的上下文增强查询。`weights` 是你可以可视化的 5x10 对齐矩阵。

### 经典注意力仍然重要的场景

- 教学。单头、单层、基于 RNN 的版本使每个概念可见。
- 设备上序列任务，transformer 内存放不下。
- 2014-2017 年的任何论文。不了解 Bahdanau 的约定你会误读它。
- 机器翻译中的细粒度对齐分析。原始注意力权重即使在 transformer 模型上也是可解释性工具，阅读它们需要知道它们是什么。

### 注意力权重作为解释的陷阱

注意力权重看起来是可解释的。它们是跨位置求和为 1 的权重；你可以绘制它们；高值意味着"看了这个"。审稿人喜欢它们。

它们并不像看起来那样可解释。Jain 和 Wallace (2019) 表明，注意力分布可以被置换并替换为任意替代方案，而不会改变某些任务的模型预测。永远不要在没有消融或反事实检查的情况下将注意力权重报告为推理证据。

## 交付成果

保存为 `outputs/prompt-attention-shapes.md`：

```markdown
---
name: attention-shapes
description: 调试注意力实现中的形状错误。
phase: 5
lesson: 10
---

给定一个损坏的注意力实现，你识别形状不匹配。输出：

1. 哪个矩阵形状错误。命名张量。
2. 它的形状应该是什么，从 (d_s, d_h, d_attn, T_enc, T_dec, batch_size) 推导。
3. 一行修复。转置、重塑或投影。
4. 捕获回归的测试。通常：断言 `output.shape == (batch, T_dec, d_h)` 和 `weights.shape == (batch, T_dec, T_enc)` 和 `weights.sum(dim=-1) 接近 1`。

拒绝推荐静默广播的修复。隐藏广播的错误稍后会以静默准确率下降的形式出现，这是最糟糕的注意力错误类型。

对于 Bahdanau 混淆，坚持解码器输入是 `s_{t-1}`（步骤前状态）。对于 Luong，`s_t`（步骤后状态）。对于点积，标记查询和 key 之间的维度不匹配作为最常见的首次错误。
```

## 练习

1. **简单。** 实现 `softmax` 掩码，使编码器中的填充 token 获得零注意力权重。在具有可变长度序列的 batch 上测试。
2. **中等。** 将多头注意力添加到 Luong `general` 形式。将 `d_h` 分成 `n_heads` 组，每头运行注意力，然后拼接。验证单头情况与你之前的实现匹配。
3. **困难。** 在第 09 课的玩具复制任务上训练带有 Bahdanau 注意力的 GRU 编码器-解码器。绘制准确率与序列长度的关系图。与无注意力基线进行比较。你应该看到随着长度增长差距扩大，确认注意力提升了瓶颈。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Attention | 看东西 | 值序列的加权平均，权重从查询-键相似度计算 |
| Query, Key, Value | QKV | 三个投影：Q 提问，K 是匹配目标，V 是返回内容 |
| Additive attention | Bahdanau | 前馈分数：`v^T tanh(W q + U k)` |
| Multiplicative attention | Luong dot / general | 分数是 `q^T k` 或 `q^T W k`。更便宜，大多数任务准确率相同 |
| Alignment matrix | 漂亮的图片 | 注意力权重作为 `(T_dec, T_enc)` 网格。读取它以查看模型关注了什么 |

## 延伸阅读

- [Bahdanau, Cho, Bengio (2014). Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) — 论文本身。
- [Luong, Pham, Manning (2015). Effective Approaches to Attention-based Neural Machine Translation](https://arxiv.org/abs/1508.04025) — 三种分数变体及其比较。
- [Jain and Wallace (2019). Attention is not Explanation](https://arxiv.org/abs/1902.10186) — 可解释性注意事项。
- [Dive into Deep Learning — Bahdanau Attention](https://d2l.ai/chapter_attention-mechanisms-and-transformers/bahdanau-attention.html) — PyTorch 可运行的演练。
