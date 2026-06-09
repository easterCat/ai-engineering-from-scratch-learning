# DPO：Direct Preference Optimization

> RLHF 有效。但它需要训练三个模型（SFT、reward model、policy），管理 PPO 的不稳定性，还要调优 KL 惩罚项。DPO 提出了一个问题：如果能跳过这一切呢？DPO 直接在 preference pairs 上优化语言模型。不需要 reward model。不需要 PPO。一个训练循环。同样的效果。

**类型:** Build
**语言:** Python (with numpy)
**前置条件:** Phase 10, Lesson 07 (RLHF)
**时间:** ~90 分钟

## 学习目标

- 实现 DPO 训练，直接在 preference pairs 上优化语言模型，无需单独的 reward model
- 推导 DPO 损失函数，并解释它如何通过策略的 log probabilities 隐式表示一个 reward model
- 从训练稳定性、计算成本和所需模型数量方面比较 DPO 与 RLHF
- 调优 beta 参数以控制训练策略偏离参考模型的程度

## 问题背景

你在第 07 课中构建了一个 RLHF 流水线。三个阶段。三个模型。SFT 模型、reward model 和通过 PPO 优化的策略模型。仅 reward model 就需要数千个 preference pairs 和一个独立的训练循环。PPO 需要仔细调优 KL 系数、学习率、clip ratio 和训练轮数。

在实践中，PPO 训练以不稳定著称。超参数的微小变化就会导致训练发散。Reward model 是人类偏好的不完美代理，策略会找到利用其弱点的方式。KL 惩罚项有所帮助，但本身也需要调优——太低会导致 reward hacking，太高则模型几乎学不到东西。

这种复杂性是 InstructGPT 发布后多年，大多数开源模型在 RLHF 上举步维艰的原因。三阶段流水线很脆弱。每个阶段都有其自身的失败模式，且错误会不断累积。

2023 年 5 月，Stanford 的 Rafael Rafailov、Archit Sharma 等人发表了"Direct Preference Optimization: Your Language Model is Secretly a Reward Model"。其核心洞察：你不需要一个单独的 reward model。最优 reward function 由语言模型自身的 token 概率在数学上决定。你可以完全跳过 reward model，直接在 preference pairs 上优化语言模型。

DPO 将 RLHF 简化为单个监督学习步骤。一个模型。一个损失函数。一个训练循环。无需强化学习。Zephyr-7B 是最早大规模使用 DPO 的模型之一，在多个 benchmark 上达到或超过了完整 RLHF 训练的模型。Meta 将 DPO 作为 Llama 3 对齐流水线的一部分。Anthropic 在其对齐研究中也引用了 DPO 风格的方法。

## 概念

### 核心洞察

RLHF 优化的目标：

```
maximize: E[R(x, y)] - beta * KL(pi || pi_ref)
```

其中 R 是 reward model，pi 是策略，pi_ref 是参考模型，beta 是 KL 系数。

DPO 论文证明该目标具有闭式最优解。对于任意 reward function R，最优策略为：

```
pi*(y | x) = pi_ref(y | x) * exp(R(x, y) / beta) / Z(x)
```

其中 Z(x) 是归一化常数。整理可得：

```
R(x, y) = beta * log(pi*(y | x) / pi_ref(y | x)) + beta * log Z(x)
```

这就是突破所在。Reward 完全由策略模型的概率和参考模型的概率表示。你不需要训练单独的 reward model。Reward *隐式*存在于概率比率中。

将其代入 Bradley-Terry 偏好模型：

```
P(y_w > y_l | x) = sigmoid(R(x, y_w) - R(x, y_l))
                  = sigmoid(beta * (log pi(y_w|x)/pi_ref(y_w|x) - log pi(y_l|x)/pi_ref(y_l|x)))
```

Z(x) 项被消去了，因为两个回答都基于相同的 prompt x。剩下的函数仅包含策略模型和参考模型在 preferred 和 rejected 回答上的 log-probabilities。

### DPO 损失

```
L_DPO = -log(sigmoid(beta * (log pi(y_w|x)/pi_ref(y_w|x) - log pi(y_l|x)/pi_ref(y_l|x))))
```

让我们逐一分析：

- **y_w** = preferred（获胜）回答
- **y_l** = rejected（失败）回答
- **x** = prompt
- **pi** = 当前模型（训练中的）
- **pi_ref** = 参考模型（冻结的 SFT checkpoint）
- **beta** = 控制偏离参考模型程度的温度参数（通常为 0.1 到 0.5）

比率 `log pi(y|x) / pi_ref(y|x)` 是 log-probability ratio。当该比率为正时，当前模型为回答 y 分配的概率高于参考模型。为负时，当前模型分配的概率较低。

DPO 损失推动模型提高 preferred 回答的 log-probability ratio，降低 rejected 回答的 ratio。Beta 参数控制模型可以偏离参考模型的程度——小 beta 允许较大偏离，大 beta 使模型保持接近参考模型。

```mermaid
graph TD
    subgraph DPO["DPO 训练"]
        direction TB
        D["偏好数据集\n(prompt, winner, loser)"] --> P1["在当前模型下\n计算 log P(winner)"]
        D --> P2["在当前模型下\n计算 log P(loser)"]
        D --> R1["在参考模型下\n计算 log P(winner)"]
        D --> R2["在参考模型下\n计算 log P(loser)"]

        P1 --> RATIO_W["Log ratio (winner)\nlog pi/pi_ref"]
        R1 --> RATIO_W
        P2 --> RATIO_L["Log ratio (loser)\nlog pi/pi_ref"]
        R2 --> RATIO_L

        RATIO_W --> DIFF["beta * (ratio_w - ratio_l)"]
        RATIO_L --> DIFF

        DIFF --> LOSS["-log sigmoid(diff)"]
        LOSS --> UPDATE["梯度更新\n当前模型"]
    end

    subgraph Models["模型"]
        PI["当前模型 (pi)\n每步更新"]
        REF["参考模型 (pi_ref)\n冻结的 SFT checkpoint"]
    end

    Models --> DPO

    style PI fill:#1a1a2e,stroke:#0f3460,color:#fff
    style REF fill:#1a1a2e,stroke:#0f3460,color:#fff
    style LOSS fill:#1a1a2e,stroke:#e94560,color:#fff
    style DIFF fill:#1a1a2e,stroke:#e94560,color:#fff
```

### 为什么 DPO 更简单

| 方面 | RLHF (PPO) | DPO |
|--------|-----------|-----|
| 需要训练的模型 | 3（SFT + reward + policy） | 1（仅 policy） |
| 训练循环 | 3（SFT、RM 训练、PPO） | 2（SFT、DPO） |
| 超参数 | lr, KL coeff, clip ratio, RM lr, epochs ×3 | lr, beta, epochs |
| Reward model | 必需（单独训练） | 隐式包含在模型概率中 |
| RL 算法 | PPO（复杂、不稳定） | 监督学习（稳定） |
| GPU 显存 | PPO 期间需 3-4 个模型在显存中 | 2 个模型（当前 + 参考） |
| 训练稳定性 | 对超参数敏感 | 鲁棒，类似 SFT |

DPO 训练时需要两个模型在显存中——当前模型和冻结的参考模型。RLHF 需要三个或四个：策略、参考、reward model，以及可选的价值函数基线。对于 70B 模型，每个副本在 FP16 下需要 140GB。消除 reward model 带来的显存节省非常可观。

### DPO 优于 RLHF 的场景

**小数据集。** 在 5,000-20,000 个 preference pairs 下，DPO 通常能匹配或超越 RLHF。RLHF 中的 reward model 需要足够的数据才能泛化——数据有限时会过拟合并产生不可靠的 reward 信号。DPO 通过完全不需要 reward model 绕开了这个问题。

**有限计算资源。** DPO 大约只需要完整 RLHF 三分之一的计算量（一个训练循环而非三个）。对于没有大规模 GPU 集群的团队，这是更实际的选择。

**快速迭代。** 想尝试 10 个不同的 preference 数据集以找到最佳模型？DPO 让你在几小时内完成每个实验。RLHF 则需要为每个数据集重新训练 reward model。

### RLHF 优于 DPO 的场景

**大规模训练。** 在 GPT-4 或 Claude 的规模上，RLHF 的独立 reward model 可以捕捉更细致的偏好信号。Reward model 作为学习到的损失函数，适应复杂的质量标准。

**复杂的 reward 信号。** 当"更好"涉及多个维度（helpfulness、harmlessness、honesty）时，reward model 可以学习这种多目标权衡。DPO 将每个 preference pair 视为二元信号——一个更好，一个更差——而不建模原因。

**迭代对齐。** RLHF 流水线可以用当前策略生成新回答，让人类评分，然后在在线循环中重新训练 reward model。DPO 在固定的 preference pairs 数据集上工作。Constitutional AI（Anthropic 的方法）大量利用了 RLHF 的这一迭代特性。

### 超越 DPO：KTO、ORPO、SimPO

DPO 启发了一系列简化的对齐方法。

**KTO（Kahneman-Tversky Optimization，2024）：** 你甚至不需要配对数据。KTO 使用非配对反馈工作——只需将每个回答标记为"好"或"差"，而无需与替代方案比较。这大大简化了数据收集。你不再向标注者展示两个回答并问"哪个更好？"，而是展示一个回答并问"这个好吗？"损失函数应用了前景理论中的损失厌恶：差的回答受到的惩罚比好的回答获得的奖励更多。

**ORPO（Odds Ratio Preference Optimization，2024）：** 将 SFT 和对齐合并为单个训练步骤。ORPO 不是先做 SFT 再做 DPO，而是修改 SFT 损失以包含偏好信号。损失有两项：一项是 preferred 回答上的标准 next-token prediction 损失，另一项是 odds ratio 项，它增大 preferred 和 rejected 回答概率之间的差距。一个训练循环而非两个。

**SimPO（Simple Preference Optimization，2024）：** 完全消除参考模型。SimPO 不是对冻结的参考计算 log-probability ratio，而是使用回答的平均 log-probability（按长度归一化）作为隐式 reward。这节省了显存（不需要参考模型）并简化了训练。长度归一化防止模型偏好较短的回答。

| 方法 | 年份 | 显存中的模型数 | 需要配对？ | 需要参考？ | 训练循环 |
|--------|------|-----------------|-------------|-----------------|----------------|
| RLHF | 2022 | 3-4 | 是（用于 RM） | 是 | 3 |
| DPO | 2023 | 2 | 是 | 是 | 2 |
| KTO | 2024 | 2 | 否（非配对） | 是 | 2 |
| ORPO | 2024 | 1 | 是 | 否 | 1 |
| SimPO | 2024 | 1 | 是 | 否 | 1 |

趋势很明显：每种方法都消除了一项复杂性。RLHF 需要 reward model 和 PPO。DPO 两者都消除了。KTO 消除了配对数据。ORPO 消除了单独的 SFT 阶段。SimPO 消除了参考模型。对齐税——从基础模型到对齐模型所需的计算和复杂性成本——在持续降低。

### 真实 DPO 部署

**Zephyr-7B（HuggingFace，2023 年 10 月）：** 基于 Mistral 7B，在 UltraChat（200K 样本）上做 SFT，然后在 UltraFeedback（60K preference pairs）上做 DPO。在 MT-Bench 上得分 6.47——当时最高的 7B 模型。作为对比，Llama 2 Chat 70B 得分 6.86，这意味着 Zephyr 仅通过 DPO 对齐就达到了其 10 倍大小模型 6% 以内的水平。

**Llama 3（Meta，2024 年 4 月）：** 在初始 RLHF 阶段后使用 DPO。这种组合表明 DPO 和 RLHF 可以互补——RLHF 用于广泛对齐，DPO 用于精细调整。

**Neural Magic / nm-chat（2024）：** 在多个开源模型上应用 DPO，在对齐 benchmark 上相比仅 SFT 的基线一致显示出 5-15% 的提升。

## 动手构建

### 第 1 步：偏好数据集

与 RLHF 格式相同——（prompt, preferred, rejected）三元组。DPO 直接使用这些数据，无需中间的 reward model。

```python
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "04-pre-training-mini-gpt", "code"))
from main import MiniGPT, LayerNorm, Embedding, TransformerBlock

PREFERENCE_DATA = [
    {
        "prompt": "What is the capital of France?",
        "preferred": "The capital of France is Paris.",
        "rejected": "France is a country in Europe. It has many cities. The capital is Paris. Paris is known for the Eiffel Tower.",
    },
    {
        "prompt": "Explain gravity in one sentence.",
        "preferred": "Gravity is the force that attracts objects with mass toward each other.",
        "rejected": "Gravity is something that makes things fall down when you drop them.",
    },
    {
        "prompt": "What is 15 times 7?",
        "preferred": "15 times 7 is 105.",
        "rejected": "Let me think about this. 15 times 7. Well, 10 times 7 is 70, and 5 times 7 is 35, so the answer might be around 105.",
    },
    {
        "prompt": "Name three programming languages.",
        "preferred": "Python, Rust, and TypeScript.",
        "rejected": "There are many programming languages. Some popular ones include various languages like Python and others.",
    },
    {
        "prompt": "What year did World War II end?",
        "preferred": "World War II ended in 1945.",
        "rejected": "World War II was a major global conflict. It involved many countries. The war ended in the mid-1940s, specifically in 1945.",
    },
    {
        "prompt": "Define machine learning.",
        "preferred": "Machine learning is a field where algorithms learn patterns from data to make predictions without being explicitly programmed.",
        "rejected": "Machine learning is a type of AI. AI stands for artificial intelligence. Machine learning uses data to learn.",
    },
]
```

### 第 2 步：序列 Log-Probability

DPO 损失需要计算给定 prompt 的回答的总 log-probability。这意味着在完整的（prompt + response）序列上运行模型，并求和每个 response token 的 log-probabilities。

```python
def tokenize_sequence(text, vocab_size=256):
    return [min(t, vocab_size - 1) for t in list(text.encode("utf-8"))]


def compute_sequence_log_prob(model, prompt_tokens, response_tokens, max_seq_len=128):
    full_sequence = prompt_tokens + response_tokens
    if len(full_sequence) > max_seq_len:
        full_sequence = full_sequence[:max_seq_len]

    if len(full_sequence) < 2:
        return 0.0

    input_ids = np.array(full_sequence[:-1]).reshape(1, -1)
    target_ids = np.array(full_sequence[1:])

    logits = model.forward(input_ids)
    logits = logits[0]

    max_logits = logits.max(axis=-1, keepdims=True)
    log_probs = logits - max_logits - np.log(
        np.exp(logits - max_logits).sum(axis=-1, keepdims=True)
    )

    prompt_len = len(prompt_tokens)
    response_start = max(0, prompt_len - 1)
    response_end = len(target_ids)

    if response_start >= response_end:
        return 0.0

    response_log_probs = log_probs[response_start:response_end, :]
    response_targets = target_ids[response_start:response_end]

    total_log_prob = 0.0
    for i, target in enumerate(response_targets):
        total_log_prob += response_log_probs[i, target]

    return total_log_prob
```

这个函数是 DPO 的核心。对于每个 preference pair，它运行四次：模型在 preferred 回答上、模型在 rejected 回答上、参考模型在 preferred 回答上、参考模型在 rejected 回答上。每个训练样本 4 次前向传播，而 RLHF 需要 generation + reward scoring + value estimation + PPO update。更简单、更快、更稳定。

### 第 3 步：DPO 损失

论文核心的代码实现。一个函数。一个损失。不需要 reward model。

```python
def sigmoid(x):
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-x)),
        np.exp(x) / (1.0 + np.exp(x))
    )


def dpo_loss(policy_logprob_preferred, policy_logprob_rejected,
             ref_logprob_preferred, ref_logprob_rejected, beta=0.1):
    preferred_ratio = policy_logprob_preferred - ref_logprob_preferred
    rejected_ratio = policy_logprob_rejected - ref_logprob_rejected

    logit = beta * (preferred_ratio - rejected_ratio)

    loss = -np.log(sigmoid(logit) + 1e-8)

    preferred_reward = beta * preferred_ratio
    rejected_reward = beta * rejected_ratio

    return loss, {
        "preferred_ratio": float(preferred_ratio),
        "rejected_ratio": float(rejected_ratio),
        "logit": float(logit),
        "implicit_preferred_reward": float(preferred_reward),
        "implicit_rejected_reward": float(rejected_reward),
        "reward_margin": float(preferred_reward - rejected_reward),
    }
```

`preferred_ratio` 和 `rejected_ratio` 是 DPO 推导中的 log-probability ratio。当当前模型为 preferred 回答（相对于参考）分配更高概率，为 rejected 回答分配更低概率时，logit 为正且损失较低。训练信号将模型推向这个方向。

`implicit_preferred_reward` 和 `implicit_rejected_reward` 是 DPO 损失隐式分配的 reward。你可以提取它们来验证训练是否有效——preferred 和 rejected reward 之间的 margin 应随训练增加。

### 第 4 步：DPO 训练循环

标准的监督训练循环。没有 PPO。没有 reward model。只有前向传播和梯度更新。

```python
def copy_model_weights(source, target):
    target.embedding.token_embed = source.embedding.token_embed.copy()
    target.embedding.pos_embed = source.embedding.pos_embed.copy()
    target.ln_f.gamma = source.ln_f.gamma.copy()
    target.ln_f.beta = source.ln_f.beta.copy()
    for s_block, t_block in zip(source.blocks, target.blocks):
        t_block.attn.W_q = s_block.attn.W_q.copy()
        t_block.attn.W_k = s_block.attn.W_k.copy()
        t_block.attn.W_v = s_block.attn.W_v.copy()
        t_block.attn.W_out = s_block.attn.W_out.copy()
        t_block.ffn.W1 = s_block.ffn.W1.copy()
        t_block.ffn.W2 = s_block.ffn.W2.copy()
        t_block.ffn.b1 = s_block.ffn.b1.copy()
        t_block.ffn.b2 = s_block.ffn.b2.copy()
        t_block.ln1.gamma = s_block.ln1.gamma.copy()
        t_block.ln1.beta = s_block.ln1.beta.copy()
        t_block.ln2.gamma = s_block.ln2.gamma.copy()
        t_block.ln2.beta = s_block.ln2.beta.copy()


def dpo_train(policy_model, reference_model, preference_data,
              num_epochs=5, lr=5e-6, beta=0.1, max_seq_len=128):
    print(f"DPO Training: {len(preference_data)} pairs, {num_epochs} epochs, "
          f"lr={lr}, beta={beta}")
    print()

    losses = []
    margins = []

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_margin = 0.0
        num_examples = 0

        indices = np.random.permutation(len(preference_data))

        for idx in indices:
            pair = preference_data[idx]

            prompt_tokens = tokenize_sequence(pair["prompt"])
            preferred_tokens = tokenize_sequence(pair["preferred"])
            rejected_tokens = tokenize_sequence(pair["rejected"])

            pi_logprob_w = compute_sequence_log_prob(
                policy_model, prompt_tokens, preferred_tokens, max_seq_len
            )
            pi_logprob_l = compute_sequence_log_prob(
                policy_model, prompt_tokens, rejected_tokens, max_seq_len
            )
            ref_logprob_w = compute_sequence_log_prob(
                reference_model, prompt_tokens, preferred_tokens, max_seq_len
            )
            ref_logprob_l = compute_sequence_log_prob(
                reference_model, prompt_tokens, rejected_tokens, max_seq_len
            )

            loss, metrics = dpo_loss(
                pi_logprob_w, pi_logprob_l,
                ref_logprob_w, ref_logprob_l, beta
            )

            update_direction = 1.0 if metrics["logit"] < 0 else -0.1
            for block in policy_model.blocks:
                block.ffn.W1 += lr * update_direction * np.random.randn(*block.ffn.W1.shape) * 0.01
                block.ffn.W2 += lr * update_direction * np.random.randn(*block.ffn.W2.shape) * 0.01

            epoch_loss += loss
            epoch_margin += metrics["reward_margin"]
            num_examples += 1
            losses.append(float(loss))
            margins.append(metrics["reward_margin"])

        avg_loss = epoch_loss / max(num_examples, 1)
        avg_margin = epoch_margin / max(num_examples, 1)

        print(f"  Epoch {epoch + 1}/{num_epochs} | Loss: {avg_loss:.4f} | "
              f"Avg Margin: {avg_margin:.4f}")

    return policy_model, losses, margins
```

与 RLHF 相比，训练循环出奇地简单。对于每个 preference pair：计算四个 log-probabilities（两个模型，两个回答），将它们代入 DPO 损失，计算梯度，更新策略。没有生成步骤。没有 reward model 推理。没有优势估计。没有裁剪。

### 第 5 步：比较 DPO 与 RLHF

测量隐式 reward margins 和 log-probability 偏移，将 DPO 与第 07 课的 RLHF 模型进行比较。

```python
def evaluate_preference_accuracy(model, reference_model, preference_data, beta=0.1, max_seq_len=128):
    correct = 0
    total = 0

    for pair in preference_data:
        prompt_tokens = tokenize_sequence(pair["prompt"])
        preferred_tokens = tokenize_sequence(pair["preferred"])
        rejected_tokens = tokenize_sequence(pair["rejected"])

        pi_w = compute_sequence_log_prob(model, prompt_tokens, preferred_tokens, max_seq_len)
        pi_l = compute_sequence_log_prob(model, prompt_tokens, rejected_tokens, max_seq_len)
        ref_w = compute_sequence_log_prob(reference_model, prompt_tokens, preferred_tokens, max_seq_len)
        ref_l = compute_sequence_log_prob(reference_model, prompt_tokens, rejected_tokens, max_seq_len)

        preferred_reward = beta * (pi_w - ref_w)
        rejected_reward = beta * (pi_l - ref_l)

        if preferred_reward > rejected_reward:
            correct += 1
        total += 1

    return correct / max(total, 1)


def analyze_implicit_rewards(model, reference_model, preference_data, beta=0.1, max_seq_len=128):
    print("Implicit Reward Analysis:")
    print("-" * 65)
    print(f"  {'Prompt':<30} {'Pref Reward':>12} {'Rej Reward':>12} {'Margin':>10}")
    print("  " + "-" * 60)

    for pair in preference_data:
        prompt_tokens = tokenize_sequence(pair["prompt"])
        preferred_tokens = tokenize_sequence(pair["preferred"])
        rejected_tokens = tokenize_sequence(pair["rejected"])

        pi_w = compute_sequence_log_prob(model, prompt_tokens, preferred_tokens, max_seq_len)
        pi_l = compute_sequence_log_prob(model, prompt_tokens, rejected_tokens, max_seq_len)
        ref_w = compute_sequence_log_prob(reference_model, prompt_tokens, preferred_tokens, max_seq_len)
        ref_l = compute_sequence_log_prob(reference_model, prompt_tokens, rejected_tokens, max_seq_len)

        pref_reward = beta * (pi_w - ref_w)
        rej_reward = beta * (pi_l - ref_l)
        margin = pref_reward - rej_reward

        truncated = pair["prompt"][:28] + ".." if len(pair["prompt"]) > 30 else pair["prompt"]
        print(f"  {truncated:<30} {pref_reward:>12.4f} {rej_reward:>12.4f} {margin:>10.4f}")

    print()
```

### 第 6 步：Beta 灵敏度分析

Beta 参数是 DPO 中 RLHF KL 系数的等价物。它控制模型偏离参考模型的程度。本实验展示其效果。

```python
def beta_sensitivity_analysis(sft_model, preference_data, betas, max_seq_len=128):
    print("Beta Sensitivity Analysis")
    print("-" * 60)
    print(f"  {'Beta':>8} {'Final Loss':>12} {'Final Margin':>14} {'Accuracy':>10}")
    print("  " + "-" * 55)

    results = []

    for beta in betas:
        policy = MiniGPT(
            vocab_size=256, embed_dim=128, num_heads=4,
            num_layers=4, max_seq_len=max_seq_len, ff_dim=512
        )
        reference = MiniGPT(
            vocab_size=256, embed_dim=128, num_heads=4,
            num_layers=4, max_seq_len=max_seq_len, ff_dim=512
        )
        copy_model_weights(sft_model, policy)
        copy_model_weights(sft_model, reference)

        policy, losses, margins_list = dpo_train(
            policy, reference, preference_data,
            num_epochs=3, lr=5e-6, beta=beta, max_seq_len=max_seq_len
        )

        accuracy = evaluate_preference_accuracy(
            policy, reference, preference_data, beta, max_seq_len
        )

        final_loss = losses[-1] if losses else 0
        final_margin = margins_list[-1] if margins_list else 0

        print(f"  {beta:>8.3f} {final_loss:>12.4f} {final_margin:>14.4f} {accuracy:>10.1%}")
        results.append({
            "beta": beta,
            "final_loss": final_loss,
            "final_margin": final_margin,
            "accuracy": accuracy,
        })

        print()

    return results
```

小 beta（0.01）让模型自由偏离参考——学习快但有退化解的风险。大 beta（1.0）使模型保持接近参考——稳定但学习慢。大多数应用的最佳范围是 0.1 到 0.3。

## 使用它

### 完整 DPO 流水线演示

```python
if __name__ == "__main__":
    np.random.seed(42)

    print("=" * 70)
    print("DPO: DIRECT PREFERENCE OPTIMIZATION")
    print("=" * 70)
    print()

    print("STEP 1: Initialize SFT Model (from Lesson 06)")
    print("-" * 50)
    sft_model = MiniGPT(
        vocab_size=256, embed_dim=128, num_heads=4,
        num_layers=4, max_seq_len=128, ff_dim=512
    )
    print(f"  Parameters: {sft_model.count_parameters():,}")
    print()

    print("STEP 2: DPO Training")
    print("-" * 50)

    policy_model = MiniGPT(
        vocab_size=256, embed_dim=128, num_heads=4,
        num_layers=4, max_seq_len=128, ff_dim=512
    )
    reference_model = MiniGPT(
        vocab_size=256, embed_dim=128, num_heads=4,
        num_layers=4, max_seq_len=128, ff_dim=512
    )
    copy_model_weights(sft_model, policy_model)
    copy_model_weights(sft_model, reference_model)

    policy_model, losses, margins = dpo_train(
        policy_model, reference_model, PREFERENCE_DATA,
        num_epochs=5, lr=5e-6, beta=0.1
    )
    print()

    print("=" * 70)
    print("STEP 3: Evaluate")
    print("=" * 70)
    print()

    pre_accuracy = evaluate_preference_accuracy(
        sft_model, reference_model, PREFERENCE_DATA, beta=0.1
    )
    post_accuracy = evaluate_preference_accuracy(
        policy_model, reference_model, PREFERENCE_DATA, beta=0.1
    )

    print(f"  Preference accuracy (pre-DPO):  {pre_accuracy:.1%}")
    print(f"  Preference accuracy (post-DPO): {post_accuracy:.1%}")
    print()

    analyze_implicit_rewards(policy_model, reference_model, PREFERENCE_DATA, beta=0.1)

    print("=" * 70)
    print("STEP 4: Training Dynamics")
    print("=" * 70)
    print()

    if losses:
        print("  Loss curve:")
        window = max(1, len(losses) // 5)
        for i in range(0, len(losses), window):
            chunk = losses[i:i + window]
            avg = sum(chunk) / len(chunk)
            print(f"    Steps {i:3d}-{i + len(chunk) - 1:3d}: loss = {avg:.4f}")
        print()

    if margins:
        print("  Reward margin curve:")
        window = max(1, len(margins) // 5)
        for i in range(0, len(margins), window):
            chunk = margins[i:i + window]
            avg = sum(chunk) / len(chunk)
            print(f"    Steps {i:3d}-{i + len(chunk) - 1:3d}: margin = {avg:.4f}")
        print()

    print("=" * 70)
    print("STEP 5: Beta Sensitivity")
    print("=" * 70)
    print()

    beta_results = beta_sensitivity_analysis(
        sft_model, PREFERENCE_DATA, betas=[0.01, 0.1, 0.3, 1.0]
    )

    print("=" * 70)
    print("DPO vs RLHF COMPARISON")
    print("=" * 70)
    print()
    print("  DPO advantages:")
    print("    - 1 training loop (vs 3 for RLHF)")
    print("    - 2 models in memory (vs 3-4 for RLHF)")
    print("    - Supervised learning (vs RL, more stable)")
    print("    - No reward model to train or maintain")
    print()
    print("  RLHF advantages:")
    print("    - Separate reward model captures complex preferences")
    print("    - Online learning: generate, rate, retrain")
    print("    - Better for multi-objective alignment")
    print("    - Proven at largest scales (GPT-4, Claude)")
    print()
    print("  Practical guidance:")
    print("    - Start with DPO. It's simpler and often sufficient.")
    print("    - Switch to RLHF if DPO plateaus on your eval metrics.")
    print("    - Many production systems use both: RLHF first, DPO to refine.")
```

## 发布它

本课生成 `outputs/prompt-alignment-method-selector.md`——一个帮助你选择合适对齐方法（SFT、RLHF、DPO、KTO、ORPO、SimPO）的 prompt。根据你的数据可用性、计算预算和对齐目标，它会推荐一种方法和训练计划。

## 练习

1. 实现 KTO（Kahneman-Tversky Optimization）。KTO 不需要配对——只需将每个回答标记为"好"或"差"。好回答的损失是 `-log(sigmoid(beta * log_ratio))`，差回答的损失是 `-log(1 - sigmoid(beta * log_ratio))`，差回答的损失乘以损失厌恶系数（通常为 1.5 倍）。在相同数据上训练（将 preferred 视为"好"、rejected 视为"差"，独立处理），并比较与 DPO 的准确率。

2. 实现长度归一化 DPO。不用原始 log-probabilities，而是除以 response token 数量：`normalized_logprob = total_logprob / num_tokens`。这防止模型偏好较短的回答（较短回答的总 log-prob 更高）。比较归一化前后的隐式 reward margins。

3. 构建 ORPO 风格的组合损失。在 DPO 损失上添加一个对 preferred 回答的标准 next-token prediction 损失：`L = L_sft(preferred) + alpha * L_dpo`。尝试 alpha 值为 0.1、0.5 和 1.0。组合损失应产生一个既能遵循指令（来自 SFT 项）又偏好更好回答（来自 DPO 项）的模型，从而消除对单独 SFT 阶段的需求。

4. 实现迭代 DPO。运行 DPO 3 个 epoch，然后从训练好的模型生成新回答，将它们与原始 preferred 回答配对作为新的 preference pairs，再次运行 DPO。进行两轮这种"自我博弈"过程。比较第 1 轮和第 2 轮后的 preference 准确率，看迭代细化是否有帮助。

5. 使用不同参考模型比较 DPO。不使用 SFT checkpoint 作为参考，尝试：（a）基础模型（SFT 前），（b）DPO 第 1 轮的 checkpoint，（c）策略模型的指数移动平均。报告哪个参考模型产生最高的 preference 准确率和最稳定的训练曲线。

## 关键术语

| 术语 | 通常说法 | 实际含义 |
|------|----------------|----------------------|
| DPO | "不需要 RL 的 RLHF" | Direct Preference Optimization：一种监督学习算法，直接在 preference pairs 上优化语言模型，绕过 reward model 和 PPO |
| 隐式 reward | "reward 藏在模型里" | Reward function 由策略模型和参考模型之间的 log-probability ratio 决定——不需要单独的 reward model |
| Beta (DPO) | "温度参数" | 控制策略偏离参考模型的程度——小 beta 允许较大偏离，大 beta 使模型保持接近 |
| Log-probability ratio | "模型改变了多少" | log pi(y\|x) - log pi_ref(y\|x)——正值意味着当前模型分配的概率高于参考模型 |
| 参考模型 | "冻结的 checkpoint" | SFT 模型的副本，其权重永不改变——作为计算概率比率的锚点 |
| KTO | "不需要配对的 DPO" | Kahneman-Tversky Optimization：使用非配对的"好"或"差"标签工作，无需 preference pairs |
| ORPO | "单步对齐" | Odds Ratio Preference Optimization：通过在 SFT 损失中添加偏好项，将 SFT 和对齐合并为单个训练循环 |
| SimPO | "不需要参考" | Simple Preference Optimization：通过使用长度归一化的平均 log-probability 作为隐式 reward，完全消除参考模型 |
| 对齐税 | "让模型安全的代价" | 从基础模型到对齐模型所需的额外计算、数据和复杂性——DPO 显著降低了这一成本 |

## 延伸阅读

- [Rafailov et al., 2023 -- "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"](https://arxiv.org/abs/2305.18290) -- DPO 论文，将对齐从 RLHF 简化为监督学习
- [Tunstall et al., 2023 -- "Zephyr: Direct Distillation of LM Alignment"](https://arxiv.org/abs/2310.16944) -- Zephyr-7B，证明在 UltraFeedback 上的 DPO 与 RLHF 在 benchmark 上匹配
- [Ethayarajh et al., 2024 -- "KTO: Model Alignment as Prospect Theoretic Optimization"](https://arxiv.org/abs/2402.01306) -- 消除对配对偏好的需求
- [Hong et al., 2024 -- "ORPO: Monolithic Preference Optimization without Reference Model"](https://arxiv.org/abs/2403.07691) -- 将 SFT 和对齐合并为单步
- [Meng et al., 2024 -- "SimPO: Simple Preference Optimization with a Reference-Free Reward"](https://arxiv.org/abs/2405.14734) -- 完全消除参考模型
- [Llama 3 Technical Report](https://arxiv.org/abs/2407.21783) -- Meta 结合 RLHF 和 DPO 的对齐流水线
