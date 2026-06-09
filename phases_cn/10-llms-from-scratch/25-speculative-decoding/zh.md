# 推测解码与 EAGLE

> 一个前沿 LLM 生成一个 token 需要对数十亿参数进行完整的前向传播。该前向传播是严重过度配置的：大多数时候，一个小得多的模型可以正确猜测接下来的 3-5 个 token，而大模型只需要*验证*猜测。当猜测正确时，你用一次的代价获得了 5 个 token。推测解码（Leviathan et al. 2023）使这变得精确，EAGLE-3（2025）将接受率推到约每次验证 4.5 个 token——在匹配输出分布下实现 4-5 倍加速。

**类型:** Build
**语言:** Python（使用 numpy）
**前置条件:** Phase 10 Lesson 12（推理优化）、Phase 10 Lesson 04（预训练 Mini-GPT）
**时间:** ~75 分钟

## 问题

70B 级模型在 H100 上的解码吞吐量通常为 40-80 token/秒。每个 token 需要从 HBM 读取所有模型权重的完整前向传播。你不能在不改变输出的情况下使模型变小。你不能将批量大小增加到超过内存。你被困住了——除非你能让模型在每次前向传播中输出多个 token。

自回归生成看起来本质上是串行的：`x_{t+1} = sample(p(· | x_{1:t}))`。但存在并发机会。如果你有一个便宜的预测器说"接下来的 4 个 token 可能是 [a, b, c, d]"，你可以在**大模型的一次前向传播**中验证所有 5 个位置并接受最长的匹配前缀。

Leviathan, Kalai, Matias（2023，"Fast Inference from Transformers via Speculative Decoding"）通过巧妙的接受/拒绝规则使这变得精确，该规则保留了目标模型的采样分布。相同的输出分布，2-4 倍更快。

## 概念

### 双模型设置

- **目标模型** `M_p`：你真正想从中采样的大而慢的高质量模型。分布：`p(x)`。
- **草稿模型** `M_q`：一个小而快但质量较低的模型。分布：`q(x)`。小 5-30 倍。

每步：

1. 荒稿模型自回归地提议 `K` 个 token：`x_1, x_2, ..., x_K ~ q`。
2. 目标模型在所有 `K+1` 个位置并行运行**一次**前向传播，为每个提议的 token 产生 `p(x_k)`。
3. 通过下面修改的拒绝采样规则从左到右接受/拒绝每个 token。接受最长的匹配前缀。
4. 如果任何 token 被拒绝，从修正的分布中采样替换并停止。否则从 `p(· | x_1...x_K)` 中采样一个额外 token。

如果草稿与目标完美匹配，你每次目标前向获得 K+1 个 token。如果草稿在位置 1 就错了，你只得到 1 个 token。

### 精确性规则

推测解码**可证明在分布上等同于从 p 采样**。拒绝规则：

```
对于每个草稿 token x_t:
    r ~ Uniform(0, 1)
    if r < p(x_t) / q(x_t):
        接受 x_t
    else:
        从残差中采样替换: (p - q)+ / ||(p - q)+||_1
        停止
```

其中 `(p - q)+` 表示逐点差的正部分。当草稿和目标一致时（`p ≈ q`），接受率接近 1。当它们不一致时，残差分布被构造使得整体样本仍然是精确的 `p`。

**贪心情况。** 对于 temperature=0 采样，只需检查 `argmax(p) == x_t`。如果是，接受；如果不是，输出 `argmax(p)` 并停止。

### 期望加速

如果草稿模型的 token 级接受率为 `α`，每次目标前向传播的期望 token 产出为：

```
E[tokens] = (1 - α^{K+1}) / (1 - α)        # K = 草稿长度, α ∈ [0, 1]
```

在 `α = 0.8, K = 4` 时：`(1 - 0.8^5)/(1 - 0.8) = 3.36` 个 token 每次前向。单次目标前向大约花费 `cost_q * K + cost_p`（K 个草稿步骤加一次目标验证）。如果 `cost_p >> cost_q * K`，加速比为 `3.36× / 1 = 3.36×` 吞吐量。

唯一真正的参数是 `α`，它完全取决于草稿-目标对齐。好的草稿就是一切。

### 训练草稿：蒸馏

随机的小模型作为草稿效果差。标准配方是从目标蒸馏：

1. 选择一个小架构（70B 目标约 1B，7B 目标约 500M）。
2. 在大型文本语料库上运行目标模型；存储其 next-token 分布。
3. 用 KL 散度针对目标的分布（而不是 ground-truth token）训练草稿。

结果：在编码上 `α` 通常 0.6-0.8，在自然语言聊天中 0.7-0.85。生产中加速 2-3 倍。

### EAGLE：树草稿 + 特征复用

Li, Wei, Zhang, Zhang（2024，"EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty"）观察到标准推测解码中的两个低效之处：

1. 草稿做 K 个串行步骤，每步都是全栈。但草稿可以复用目标从最近验证中计算的特征（隐藏状态）——目标已经计算了丰富的表示，草稿正在从头重新推导。
2. 草稿输出线性链。如果草稿可以输出*树*状的候选（每个节点多个猜测），目标的单次前向传播可以通过树注意力掩码并行验证多条候选路径，并选择最长的接受分支。

EAGLE-1 的改变：
- 草稿输入 = 目标在位置 t 的最终隐藏状态，不是原始 token。
- 草稿架构 = 1 个 Transformer 解码器层（不是单独的小模型）。
- 输出 = 每深度 K = 4-8 个候选的树，深度 4-6。

EAGLE-2（2024）添加了动态树拓扑：树在草稿不确定的地方变宽，在确定的地方保持窄。在不增加验证成本的情况下提高了 `α_effective`。

EAGLE-3（Li et al. 2025，"EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test"）移除了固定的顶层特征依赖，用新的"测试时模拟"损失训练草稿——草稿在匹配目标测试时分布的输出上训练，而不是教师强制训练分布。接受率从 0.75（EAGLE-2）升到 0.82（EAGLE-3），平均 token/验证从 3.0 升到 4.5。

### 树注意力验证

当草稿输出树时，目标模型使用**树注意力掩码**在单次前向传播中验证它——编码树拓扑而非纯线性的因果掩码。每个 token 只关注树中的祖先。验证仍然是一次前向、一次 matmul；拓扑掩码只增加了少量额外的 KV 条目。

```
        root
       /    \
      a      b
     / \    / \
    c  d   e   f
```

如果 `a, b` 是竞争第一个 token 的候选，`c, d, e, f` 是第二个 token 的候选，所有六个位置都在一次前向中被验证。输出是任何接受路径上的最长前缀。

### 何时获胜，何时失败

**获胜：**
- 可预测文本的聊天/补全（代码、普通英文、结构化输出）。`α` 很高。
- 解码期间 GPU 计算未被利用的场景（内存受限阶段）。树草稿使用可用的 FLOP。

**失败/无收益：**
- 高度随机输出（高温下的创意写作）。`α` 降至 `1/|vocab|`。
- 非常高并发的批处理服务——批处理已填满 FLOP，树验证没有空间。
- 非常小的目标模型，草稿并不小多少。

生产环境通常报告聊天上 2-3 倍的墙钟加速，代码生成上 3-5 倍，创意写作上接近零。

## 构建

`code/main.py`：

- 一个参考 `speculative_decode(target, draft, prompt, K, temperature)` 实现精确拒绝规则，并验证它保留了目标分布（经验 KL < 0.01 与纯目标采样相比）。
- 一个 EAGLE 风格的树草稿器，使用 top-p 分支构建深度 K 的树。
- 一个树注意力掩码构建器，为验证器生成正确的因果模式。
- 一个接受率测试工具，在小型 LM 上运行两者（从 GPT-2-medium 目标蒸馏一个 GPT-2-small）。

```python
def speculative_step(p_target, q_draft, K, temperature=1.0):
    """一轮推测解码。返回接受的 token 列表。"""
    # 1. 草稿 K 个 token
    draft_tokens = []
    q_probs = []
    state = draft_state_init()
    for _ in range(K):
        probs = softmax(q_draft(state) / temperature)
        t = np.random.choice(len(probs), p=probs)
        draft_tokens.append(t)
        q_probs.append(probs[t])
        state = draft_step(state, t)

    # 2. 目标在每个草稿位置 + 1 个额外位置计算 p
    p_probs_all = target_forward_batched(p_target, draft_tokens, temperature)

    # 3. 从左到右接受/拒绝
    accepted = []
    for k, tok in enumerate(draft_tokens):
        r = np.random.uniform()
        if r < p_probs_all[k][tok] / q_probs[k]:
            accepted.append(tok)
        else:
            residual = np.maximum(p_probs_all[k] - q_probs[k], 0)
            residual /= residual.sum()
            accepted.append(np.random.choice(len(residual), p=residual))
            return accepted
    # 4. 全部 K 个被接受 -> 从目标采样额外 token
    accepted.append(np.random.choice(len(p_probs_all[-1]), p=p_probs_all[-1]))
    return accepted
```

## 使用

- **vLLM** 和 **SGLang** 提供一流的推测解码支持。标志：`--speculative_model`、`--num_speculative_tokens`。通过 `--spec_decoding_algorithm eagle` 标志支持 EAGLE-2/3。
- **NVIDIA TensorRT-LLM** 原生支持 Medusa 和 EAGLE 树。
- **参考草稿模型**：`Qwen/Qwen3-0.6B-spec`（Qwen3-32B 的草稿）、`meta-llama/Llama-3.2-1B-Instruct-spec`（70B 的草稿）。
- **Medusa heads**（Cai et al. 2024，"Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads"）：在目标本身上添加 K 个并行预测头，而不是使用草稿模型。部署更简单，接受率略低于 EAGLE。

## 发布

本课生成 `outputs/skill-speculative-tuning.md`——一个分析目标模型工作负载并选择草稿模型、K（草稿长度）、树宽度、temperature 以及何时回退到纯解码的技能。

## 练习

1. 实现精确拒绝规则并经验验证。通过 `speculative_decode` 和纯目标采样各运行 10K 个样本；计算两个输出分布之间的 TV 距离。应小于 0.01。

2. 计算加速公式。给定固定的 `α` 和 `K`，绘制每次目标前向的期望 token 数。找到 α ∈ {0.5, 0.7, 0.9} 的最优 K。

3. 训练一个小型草稿。取一个 124M GPT-2 目标，用 KL 损失在 100M token 上蒸馏一个 30M GPT-2 草稿。在保留文本上测量 `α`。预期：0.6-0.7。

4. 实现 EAGLE 风格的树草稿。草稿在每个深度输出 top-3 分支而不是链。构建树注意力掩码。验证目标接受最长的正确分支。

5. 测量失败模式。在 temperature=1.5（高随机性）下运行推测解码。展示 α 崩溃，由于草稿开销算法比纯解码更慢。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------|----------|
| Target model | "大模型" | 你想从中采样的慢而高质量的模型（p 分布） |
| Draft model | "投机者" | 小而快的预测器（q 分布）；小 5-30 倍 |
| K / draft length | "前瞻" | 每次验证投机的 token 数 |
| α / acceptance rate | "命中率" | 草稿提议被接受的每 token 概率 |
| Exact rejection rule | "接受测试" | r < p/q 比较，保留目标分布 |
| Residual distribution | "修正的 p-q" | (p - q)+ / ||(p - q)+||_1，被拒绝时采样的分布 |
| Tree drafting | "分支投机" | 草稿输出候选树，用树结构注意力掩码一次验证 |
| Tree attention mask | "拓扑掩码" | 编码树拓扑的因果掩码，使每个节点只关注祖先 |
| Medusa heads | "并行头" | 目标本身上的 K 个额外预测头；无单独草稿模型 |
| EAGLE feature reuse | "隐藏状态草稿" | 草稿输入是目标的最后隐藏状态，不是原始 token，缩小草稿 |
| Test-time simulation loss | "EAGLE-3 训练" | 在匹配目标测试时分布的输出上训练草稿，不是教师强制 |

## 延伸阅读

- [Leviathan, Kalai, Matias, 2023 — "Fast Inference from Transformers via Speculative Decoding"](https://arxiv.org/abs/2211.17192) — 精确拒绝规则和理论加速分析
- [Chen, Borgeaud, Irving et al., 2023 — "Accelerating Large Language Model Decoding with Speculative Sampling"](https://arxiv.org/abs/2302.01318) — DeepMind 同期推测采样论文
- [Cai, Li, Geng, Wang, Wang, Zhu, Dao, 2024 — "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads"](https://arxiv.org/abs/2401.10774) — 草稿模型的并行头替代方案
- [Li, Wei, Zhang, Zhang, 2024 — "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty"](https://arxiv.org/abs/2401.15077) — 特征复用和树草稿
- [Li et al., 2024 — "EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees"](https://arxiv.org/abs/2406.16858) — 动态树拓扑
- [Li et al., 2025 — "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test"](https://arxiv.org/abs/2503.01840) — 训练时测试时匹配
- [Fu, Haotian, Peng et al., 2024 — "Break the Sequential Dependency of LLM Inference Using Lookahead Decoding"](https://arxiv.org/abs/2402.02057) — Jacobi/前瞻解码，无投机者的替代方案
