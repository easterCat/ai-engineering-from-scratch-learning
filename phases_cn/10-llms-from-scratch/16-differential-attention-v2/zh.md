# 微分注意力 (V2)

> Softmax 注意力在每个不匹配的 token 上分布少量概率。超过 100k token 时这些噪声累积并淹没信号。微分 Transformer（Ye et al., ICLR 2025）通过将注意力计算为两个 softmax 的差来修复它，减去共享的噪声底。DIFF V2（Microsoft, 2026年1月）是生产栈重写：匹配基线 Transformer 的解码延迟，无自定义内核，FlashAttention 兼容。本课是 V1 到 V2 的端到端，带有可以在 stdlib Python 中运行的差分操作的工作玩具实现。

**类型:** Build
**语言:** Python（stdlib）
**前置条件:** Phase 7 · 02（自注意力）、Phase 7 · 15（注意力变体）、Phase 10 · 14（架构详解）
**时间:** ~60 分钟

## 学习目标

- 精确陈述 softmax 注意力为什么有噪声底以及为什么它随上下文长度增长。
- 推导微分注意力公式并解释为什么减法在保留信号的同时取消了共享噪声分量。
- 了解 V1 到 V2 的差异：什么变快了，什么变简单了，什么变稳定了，以及为什么每个改变对生产预训练都是必要的。
- 从头在纯 Python 中实现微分注意力，并在合成信号加噪声查询上经验验证噪声消除属性。

## 问题

标准 softmax 注意力有一个数学属性在规模化时变成了操作性难题。对于查询 `q`，注意力权重是 `softmax(qK^T / sqrt(d))`。Softmax 永远不能产生精确的零——每个不匹配的 token 都获得一些正的质量。那个残余质量是噪声，它随上下文长度缩放。在 128k token 时，即使每个不匹配的 token 只获得 0.001% 的概率，其中 127,999 个加起来贡献了约 12% 的总量。模型必须学习绕过一个随上下文增长的噪声底进行路由。

经验上这表现为注意力头干扰：长上下文 RAG 中的幻觉引用、100k token 检索任务中的中间丢失失败，以及 32k 之后大海捞针基准测试上的微妙精度下降。微分 Transformer 论文（arXiv:2410.05258, ICLR 2025）测量了差距：DIFF Transformer 比同等大小的基线达到更低的困惑度、更高的长上下文准确率和更少的幻觉。

DIFF V1 有三个问题阻碍它进入前沿预训练管道。它的值缓存需要每解码步骤加载两次，它需要破坏 FlashAttention 兼容性的自定义 CUDA 内核，它的每头 RMSNorm 在 70B 以上规模上不稳定长时间训练。DIFF V2（Microsoft unilm blog, 2026年1月20日）修复了所有三个。本课步行两个版本，构建差分算子，并在玩具查询上基准测试噪声消除。

## 概念

### Softmax 的噪声底

对于查询 `q` 和键 `K = [k_1, ..., k_N]`，注意力权重是：

```
w_i = exp(q . k_i / sqrt(d)) / sum_j exp(q . k_j / sqrt(d))
```

没有 `w_i` 曾经为零。如果 `k_i` 与 `q` 完全无关，分数 `q . k_i` 不是 0——它在零附近波动，方差为 `||q||^2 / d`。softmax 归一化后，每个无关 token 仍然在加权和中贡献 `O(1/N)`。无关 token 的总贡献是 `O((N-1)/N) = O(1)`——不是小量。

模型想要的是某种硬 top-k：匹配 token 上高权重，其他地方接近零。Softmax 太平滑不能直接做到这一点。

### 微分思想

将每个头的 Q 和 K 投影分为两半：Q = (Q_1, Q_2) 和 K = (K_1, K_2)。计算两个注意力图：

```
A_1 = softmax(Q_1 K_1^T / sqrt(d))
A_2 = softmax(Q_2 K_2^T / sqrt(d))
```

输出：

```
DiffAttn = (A_1 - lambda * A_2) V
```

减法取消两个图共享的任何噪声分布。如果两个图在 127k 无关 token 上大致均匀权重（随机初始化时确实如此），它们会取消。信号——在少数真正相关 token 上的峰值权重——只有在它以相同幅度出现在两个图中时才会取消，但模型训练后不会。

`lambda` 是每头可学习的标量，参数化为 `lambda = exp(lambda_q1 dot lambda_k1) - exp(lambda_q2 dot lambda_k2) + lambda_init`。它可以为负。`lambda_init` 默认为小的正数如 0.8。

### 为什么这匹配头级噪声消除

想想两个记录同一声音的噪声麦克风。两个都拾取扬声器加相关背景噪声。从一个减去另一个，共享噪声消失。声音存活因为两个信号在相位或幅度上差异足够大以防止完全取消。每头 `lambda` 正好学习这种平衡。

### V1 vs V2：差异

V1 保持参数计数与基线 Transformer 相等。要获得每头两个查询，它将头维度减半。这损害了头的表达力——更痛苦的是——将每头值缓存减半。解码必须每步骤加载值缓存两次（每个 softmax 分支一次）。结果：尽管参数计数匹配，解码比基线更慢。

V2 将查询头数量加倍并保持 KV 头相同（从上投影借参数）。头维度保持与基线相同。减法之后，额外维度被投影回来以匹配基线 Transformer 的 O_W 投影。三件事同时发生：

1. 解码速度匹配基线（KV 缓存只加载一次）。
2. FlashAttention 不变运行（无自定义内核）。
3. 解码时的算术密度增加（每从 HBM 加载的字节更多计算）。

V2 还移除了 V1 用来稳定减法的每头 RMSNorm。在 70B 级预训练规模下，那个 RMSNorm 在训练后期不稳定。V2 用更简单的初始化方案替换它，在没有额外模块的情况下保持训练稳定。

### 何时使用

| 工作负载 | 收益 |
|---------|------|
| 长上下文 RAG（64k+） | 更干净的注意力图，更少的幻觉引用 |
| 大海捞针基准测试 | 32k 后显著的准确率提升 |
| 多文档 QA | 更少的跨文档干扰 |
| 8k 代码补全 | 边际的，不值得架构变更 |
| 短聊天（< 4k） | 与基线基本无法区分 |

收益随上下文长度增长。在 4k token 时噪声底足够小，标准注意力没问题。在 128k 时它正在伤害你。

### 如何与 2026 年的其他旋钮堆叠

| 特性 | 与 DIFF V2 兼容？ |
|------|------------------|
| GQA | 是（V2 增加 Q 头，不是 KV 头） |
| MLA (DeepSeek) | 原则上是，无发表论文结合它们 |
| MoE | 是（注意力独立于 MLP 块） |
| RoPE | 是（不变） |
| YaRN / 长上下文缩放 | 是（正是 DIFF 帮助最大的地方） |
| FlashAttention | 在 V2 中是（在 V1 中不是） |
| 推测解码 | 是（注意力变更对推测解码循环不可见） |

## 构建

`code/main.py` 在纯 Python 中实现微分注意力。具有已知信号加噪声结构的玩具查询让你直接测量噪声消除比。

### 步骤 1：标准 softmax 注意力

Stdlib 矩阵操作：列表的列表，手动 matmul，带数值稳定性减法最大值的 softmax。

```python
def softmax(row):
    m = max(row)
    exps = [math.exp(x - m) for x in row]
    s = sum(exps)
    return [e / s for e in exps]
```

### 步骤 2：将 Q、K 分为两半

V1 风格：将头维度减半。V2 风格：保持头维度并加倍头数量。玩具实现使用 V1 以获得教学清晰度——数学相同，只有簿记不同。

### 步骤 3：两个 softmax 分支 + 减法

```python
A1 = [softmax([dot(q1, k) / scale for k in K1]) for q1 in Q1]
A2 = [softmax([dot(q2, k) / scale for k in K2]) for q2 in Q2]
diff_weights = [[a1 - lam * a2 for a1, a2 in zip(r1, r2)] for r1, r2 in zip(A1, A2)]
out = [[sum(w * v[j] for w, v in zip(row, V)) for j in range(d_v)] for row in diff_weights]
```

注意：输出权重可以为负。这没问题——值缓存仍然处理有符号贡献。后续 V 投影吸收符号。

### 步骤 4：噪声消除测量

构建长度 1024 的合成序列。将信号 token 放在已知位置，其余填充噪声。计算 (a) 标准 softmax 注意力在信号位置的权重和 (b) 微分注意力权重。测量每个的信噪比。DIFF 注意力可靠地产生高 3-10 倍的信噪比，取决于两个分支被训练成多大差异。

### 步骤 5：V1 vs V2 参数核算

给定配置（hidden=4096, heads=32, d_head=128），打印：

- 基线 Transformer：Q、K、V 各大小 `hidden * hidden`，MLP 为 4 * hidden。
- DIFF V1：Q、K 各大小 `hidden * hidden`，V 大小 `hidden * hidden`（不变），头维度内部减半。添加每头 `lambda` 参数（O(heads * d_head)）。
- DIFF V2：Q 大小 `2 * hidden * hidden`，K 大小 `hidden * hidden`，V 大小 `hidden * hidden`。O_W 前额外维度投影回来。添加相同 `lambda` 参数。

玩具测量 V2 的额外参数成本（约 `hidden * hidden` 每注意力块额外）并打印它。

## 使用

DIFF V2 截至 2026 年 4 月尚未在每个生产推理服务器中发布，但集成正在 vLLM 和 SGLang 中进行。同时该模式出现在：

- Microsoft 内部长上下文生产模型中。
- 多个以 256k+ 上下文为目标的开放模型训练运行中的研究复现。
- 在交替层上结合 DIFF 注意力与滑动窗口注意力的混合架构。

2026 年何时使用：

- 从头训练以 64k+ 有效上下文为目标的新模型。从一开始就添加微分注意力；以后重训练代价昂贵。
- 微调长上下文模型，其中中间丢失失败主导你的评估。在 Q 投影上的 LoRA 可以近似 DIFF 结构。

何时不用：

- 你正在服务具有稳定长上下文性能的预训练密集模型。重训练成本很少在现有权重上回本。
- 你的上下文总是在 16k 以下。噪声底可忽略。

## 发布

本课生成 `outputs/skill-diff-attention-integrator.md`。给定模型架构、目标上下文长度、幻觉分布和训练预算，它产生将微分注意力集成到新预训练运行或 LoRA 微调的计划。

## 练习

1. 运行 `code/main.py`。验证报告的微分注意力信噪比在合成查询上高于标准 softmax 注意力。改变噪声幅度并显示标准注意力变得不可用的交叉点。

2. 计算 7B 级模型（hidden=4096, heads=32, d_head=128, 32 层）从基线到 DIFF V1 和从基线到 DIFF V2 的参数计数差异。展示哪些组件获得了参数，哪些保持不变。

3. 阅读 DIFF V1 论文（arXiv:2410.05258）第 3 节和 DIFF V2 Hugging Face 博客第 2 节。用两句话解释为什么 V1 的每头 RMSNorm 是必要的，以及为什么 V2 可以移除它而不导致训练发散。

4. 实现消融：计算 `lambda = 0`（纯第一个 softmax）和 `lambda = 1`（完全减法）的微分注意力。在合成查询上，测量信噪比在扫描中的变化。找出最大化信噪比的 `lambda`。

5. 将玩具扩展到 GQA + DIFF V2。选择 8 个 KV 头和 32 个 Q 头。展示 KV 缓存大小与具有相同（8, 32）配置的基线 GQA 模型匹配。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------|----------|
| Differential attention | "两个 softmax 相减" | 将 Q、K 分为两半，计算两个 softmax 图，减去第二个（由 lambda 缩放），然后乘以 V |
| Noise floor | "softmax 的非零尾部" | softmax 在每个无关 token 上放置的 O(1/N) 权重，在长上下文中总计为 O(1) |
| lambda | "减法比例" | 每头可学习标量，参数化为 `exp(lq1.lk1) - exp(lq2.lk2) + lambda_init`；可以为负 |
| DIFF V1 | "ICLR 2025 版本" | 原始微分 Transformer；减半头维度以保持参数计数，需要自定义内核，解码更慢 |
| DIFF V2 | "2026 年 1 月修复" | 加倍 Q 头保持 KV 头；匹配基线解码速度，与 FlashAttention 兼容 |
| Per-head RMSNorm | "V1 稳定器" | V1 在减法后应用的额外归一化；V2 移除它以防止训练后期不稳定 |
| Signal-to-noise ratio | "多少注意力被浪费" | 真实信号位置上的权重与无关位置平均权重的比率 |
| Lost in the middle | "长上下文失败模式" | 经验现象，检索准确率在长上下文中间的文档下降——DIFF 注意力减少此现象 |
| Arithmetic intensity | "每加载字节的 FLOP" | V2 在解码时通过加倍每次 KV 加载的查询数增加的比率；对内存受限解码重要 |

## 延伸阅读

- [Ye et al. — Differential Transformer (arXiv:2410.05258, ICLR 2025)](https://arxiv.org/abs/2410.05258) — 带有噪声消除理论和长上下文消融的原始论文
- [Microsoft unilm — Differential Transformer V2 (Hugging Face blog, January 2026)](https://huggingface.co/blog/microsoft/diff-attn-v2) — 生产栈重写，匹配基线解码，FlashAttention 兼容
- [Understanding Differential Transformer Unchains Pretrained Self-Attentions (arXiv:2505.16333)](https://arxiv.org/abs/2505.16333) — 为什么减法恢复预训练注意力结构的理论分析
- [Shared DIFF Transformer (arXiv:2501.17900)](https://arxiv.org/html/2501.17900) — 参数共享变体
- [Vaswani et al. — Attention Is All You Need (arXiv:1706.03762)](https://arxiv.org/abs/1706.03762) — DIFF 减去的基线 Transformer
- [Liu et al. — Lost in the Middle (arXiv:2307.03172)](https://arxiv.org/abs/2307.03172) — DIFF 注意力针对的长上下文基准测试
