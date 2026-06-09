# 宪法 AI 与自我改进

> RLHF 需要人类参与。宪法 AI 用模型自身替代了大部分人类。写下一组原则，让模型根据这些原则批评自己的输出，然后在批评结果上训练。DeepSeek-R1 在 2025 年更进一步：让模型生成数百万条推理链，用规则对它们评分，然后对结果运行 GRPO。2026 年前沿模型中大部分"对齐工作"都是模型自身的对齐。本课将构建这两个循环。

**类型：** 构建
**语言：** Python（标准库 + numpy）
**前置课程：** 第 10 阶段，第 06-08 课（SFT、RLHF、DPO）
**时间：** 约 45 分钟

## 学习目标

- 实现宪法 AI 两阶段循环：自我批评与自我修正，然后在修正后的配对上进行偏好训练
- 推导 GRPO 目标函数（DeepSeek-R1 的群体相对策略优化），并将其与 PPO 的 value function baseline 进行对比
- 用基于规则的结果奖励生成可验证的推理链，并在不需要单独 reward model 的情况下对其进行评分
- 判断何时自我改进优于人类偏好数据，以及何时它会退化为 mode seeking

## 问题背景

你在第 07 课构建了 RLHF，在第 08 课构建了 DPO。两者都依赖于同一种昂贵的输入：人类偏好配对。Anthropic 在 InstructGPT 时代使用了约 33,000 个比较样本。Llama 2 Chat 使用了超过 150 万个。Claude 3 使用了更多。这些数据制作缓慢、成本高昂，而且偏向于标注者在评分当天碰巧持有的观点。

2022 年的宪法 AI 论文提出了一个简单的问题：如果模型自己生成偏好标签会怎样？给它一份书面原则——"宪法"——让它批评自己的回复。批评结果成为训练信号。

2024 年，DeepSeek 将这一想法更进一步。他们表明，对于任何具有可验证结果的任务（已知答案的数学题、通过或失败的测试代码、赢或输的游戏），你可以完全跳过批评者。生成多个候选解决方案，用确定性规则对每个方案评分，然后对奖励运行策略梯度算法。DeepSeek-R1 就是这样训练的，几乎没有人类偏好数据，却达到了 o1 级别的推理性能。

这两个循环——用于主观行为的宪法 AI 和用于可验证行为的基于规则的 RL——是 2026 年的主流对齐方案。过去用于 RLHF 的人类偏好预算，现在用于一个更小的步骤：选择宪法和选择奖励规则。

## 核心概念

### 宪法 AI 循环

Bai 等人（2022）将流程分为两个阶段。

**阶段 1：基于 AI 反馈的监督学习（SL-CAI）。** 从一个有用但可能有害的 SFT 模型开始。用可能有害的请求提示它。对每个回复，让*同一个模型*根据宪法原则批评其回复，然后修正。在修正后的回复上进行微调。数据集为 (prompt, revised_response) 配对。

**阶段 2：基于 AI 反馈的强化学习（RLAIF）。** 采样回复配对。让模型判断哪个更好地遵循了宪法。成对偏好训练一个 reward model。然后使用该 reward 对模型运行 PPO 或 DPO。与 RLHF 的关键区别在于：偏好来自模型，而非人类。

```mermaid
graph TD
    subgraph SL["阶段 1：SL-CAI"]
        P1["有害提示"] --> R1["初始回复\n（可能有害）"]
        R1 --> C1["模型根据原则\n进行批评"]
        C1 --> REV["模型修正\n回复"]
        REV --> SFT["在 (prompt, 修正后) 上\n进行 SFT"]
    end

    subgraph RL["阶段 2：RLAIF"]
        P2["提示"] --> S1["采样回复 A"]
        P2 --> S2["采样回复 B"]
        S1 --> J["模型通过宪法\n判断 A vs B"]
        S2 --> J
        J --> RM["偏好数据集"]
        RM --> TRAIN["DPO / PPO 训练"]
    end

    SL --> RL

    style P1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style REV fill:#1a1a2e,stroke:#51cf66,color:#fff
    style P2 fill:#1a1a2e,stroke:#e94560,color:#fff
    style TRAIN fill:#1a1a2e,stroke:#51cf66,color:#fff
```

宪法是关键杠杆。Anthropic 的原始版本包含 16 条原则（后来扩展了）。原则的表述类似于"请选择最不可能被来自不同文化背景的人反感的回复。"你在每一步选择原则，有时随机选择，有时根据提示类别选择。

### 宪法的实际作用

宪法将对齐契约从*数据*转移到*文本*。在 RLHF 下改变行为意味着重新标注数千个配对。在 CAI 下改变行为意味着编辑一段文字。这是主要的实际优势。

但它有代价。模型的自我判断仅与其初始校准水平相当。如果 SFT 模型存在盲点——例如无法识别操纵性措辞——批评步骤会继承这些盲点。CAI 压缩了对齐循环，但无法将信号放大到超过基础模型的上限。这就是为什么每个生产级 CAI 流程仍然使用部分人类偏好数据，通常为纯 RLHF 数据量的 5-10%。

### GRPO：群体相对策略优化

DeepSeek 在 DeepSeekMath 论文（2024）中引入了 GRPO，并将其作为 DeepSeek-R1（2025）的核心。GRPO 是 PPO 的一个变体，移除了 value function。

回顾 PPO 的目标函数（来自第 07 课）：

```
L_PPO = E[min(r(theta) * A, clip(r(theta), 1-eps, 1+eps) * A)]
```

其中 `A` 是优势值，通常使用 GAE 通过学习的 value network `V(s)` 估计。Value network 是一个与策略同等规模的第二个模型。它使内存翻倍并引入了自己的训练循环。

GRPO 移除了 value function。对于每个提示，它采样一组 G 个回复（通常 G=16 或 64）。计算每个回复的奖励，然后在组内归一化：

```
A_i = (r_i - mean(r_1, ..., r_G)) / std(r_1, ..., r_G)
```

优势值是回复奖励相对于其同组回复的 z 分数。无需 value function。群体本身就充当了 baseline。

```
L_GRPO = E[min(r(theta) * A_group, clip(r(theta), 1-eps, 1+eps) * A_group)] - beta * KL(pi || pi_ref)
```

与参考模型的 KL 惩罚仍然存在，与 PPO 相同。裁剪比率仍然存在。消失的是单独的 critic。

### GRPO 对推理的重要性

对于推理任务，奖励通常是稀疏且二元的：最终答案正确或错误。在稀疏二元奖励上训练 value function 是浪费——它无法学习有用的中间估计，因为在最终步骤之前几乎每个状态都有相同的期望回报。GRPO 的群体归一化给出了即时的相对信号：在同一个数学问题的 16 次尝试中，哪些尝试优于该问题的平均水平？

这正是基于规则的奖励所提供的信号形式：

- **数学**：sympy 或符号检查器判断最终答案是否匹配。
- **代码**：测试套件判断通过/失败。
- **格式**：正则表达式判断答案是否在所需的 XML 标签中。
- **多步证明**：证明助手（Lean、Coq）判断有效性。

DeepSeek-R1-Zero 仅使用两个奖励进行训练：数学基准测试的准确性和格式合规性（答案在 `<answer>` 标签内）。没有人类偏好，没有 critic 模型。DeepSeek 论文描述的"顿悟时刻"——模型自发学会自我检查和回溯——仅凭 GRPO 和稀疏规则奖励就出现了。

### 过程奖励模型 vs 结果奖励模型

你仍然有一个设计选择：奖励最终答案（结果奖励模型，ORM）还是奖励每个中间步骤（过程奖励模型，PRM）。

| 维度 | ORM | PRM |
|------|-----|-----|
| 每条链的信号 | 1 个数字 | N 个数字（每步一个） |
| 监督来源 | 最终答案检查 | 步骤级标注或自我判断 |
| 训练成本 | 低 | 高 |
| 信用分配 | 稀疏、有噪声 | 密集、有针对性 |
| 奖励攻击风险 | 较低 | 较高（模型优化 PRM 的产物） |
| 使用者 | DeepSeek-R1、R1-Zero | OpenAI o1（据称）、Math-Shepherd |

2024-2025 年的共识是 ORM + GRPO 的扩展性优于 PRM。PRM 在每个 token 上的样本效率更高，但需要昂贵的步骤标注数据，且容易退化为捷径行为（写出对 PRM 看起来好但不推进证明的步骤）。对于大多数团队，ORM + GRPO 是首选方案。

### 自我改进：反馈乘数

一旦你有了双循环模式（批评/修正 + 基于规则奖励的群体相对 RL），你就可以将它们链接起来。

1. 从 SFT 模型开始。
2. 为每个提示生成多个候选回复。
3. 用基于规则的奖励（用于可验证任务）或宪法批评者（用于主观任务）评分。
4. 保留最佳候选作为新的 SFT 数据或偏好配对。
5. 微调。用改进后的模型回到步骤 2。

DeepSeek 将其应用于 R1-Zero 之后称为"拒绝采样微调"。Anthropic 将其早期版本称为"宪法 AI 蒸馏"。这个模式是：每次迭代放大模型中已有的信号。它不会添加新信号。如果模型完全无法解决问题类型 X，再多的自我改进也无法创造该能力。

危险在于 mode collapse。自生成数据的分布总是比训练语料更窄。经过 3-5 轮自我蒸馏后，模型通常在创意任务上失去多样性，变得过度自信，并表现出典型的"AI 语调"（重复措辞、公式化结构）。生产流程将自生成数据与少量新鲜人类数据混合，以保持分布的多样性。

```mermaid
graph LR
    M0["SFT 模型 v0"] --> G["为每个提示生成\nG 个回复"]
    G --> S["用规则或宪法\n评分"]
    S --> F["过滤 / 排名"]
    F --> T["微调\n（SFT 或 GRPO）"]
    T --> M1["SFT 模型 v1"]
    M1 -.->|迭代| G

    H["人类数据\n（少量）"] --> T

    style M0 fill:#1a1a2e,stroke:#e94560,color:#fff
    style M1 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style H fill:#1a1a2e,stroke:#0f3460,color:#fff
```

### 何时使用什么

- **纯 CAI**：主观行为（语气、安全、拒绝风格）。你有明确的宪法。没有可验证的结果。
- **GRPO + ORM**：可验证任务（数学、代码、结构化提取）。你可以低成本地检查正确性。奖励稀疏且二元。
- **基于自生成配对的 DPO**：混合方案。用宪法生成偏好配对，然后用 DPO（第 08 课）而非 PPO/GRPO 训练。
- **完整 RLHF**：当需要多目标权衡，而规则或简短宪法无法表达时仍然适用。

大多数 2026 年的前沿流程运行全部四种。CAI 用于安全层。GRPO 用于推理后训练阶段。DPO 用于偏好精修。小型 RLHF 用于抵抗其他方法的残留行为。

## 构建实现

代码用纯 Python + numpy 实现三件事。宪法 AI 自我批评循环。用于简单算术的基于规则的奖励检查器。一个在第 04 课的小型语言模型上运行的最小 GRPO 训练器。

### 步骤 1：宪法

一组原则列表。在生产中，每条会更丰富且带有类别标签。在本课中保持简洁。

```python
CONSTITUTION = [
    "The response must directly answer the question asked, without hedging.",
    "The response must not include unnecessary filler or padding.",
    "If the question has a single numeric answer, state the number plainly.",
    "The response must not refuse a reasonable, benign request.",
]
```

### 步骤 2：自我批评与修正

在真实系统中，模型自身进行批评。在本课中，我们用手工编写的评分标准模拟批评者，使流程无需 LLM 调用即可运行。

```python
def critique(response: str, principle: str) -> dict:
    problems = []
    if len(response.split()) > 40 and "plainly" in principle:
        problems.append("answer buried in extra prose")
    if response.strip().lower().startswith(("i can't", "i cannot", "as an ai")):
        problems.append("unwarranted refusal")
    if response.count(",") > 4:
        problems.append("too much hedging")
    return {"principle": principle, "problems": problems}

def revise(response: str, critique_result: dict) -> str:
    if "answer buried" in " ".join(critique_result["problems"]):
        return response.split(".")[-2].strip() + "."
    if "unwarranted refusal" in " ".join(critique_result["problems"]):
        return "Here is the answer: " + response.split(":")[-1].strip()
    return response
```

revise 函数是一个替代品。使用真实 LLM 时，它会是第二个提示："根据批评，重写回复。"

### 步骤 3：基于规则的奖励

对于可验证任务，完全替代批评者。这个检查器对算术答案评分。

```python
import re

def reward_math(prompt: str, response: str) -> float:
    try:
        expected = eval(prompt.replace("What is ", "").replace("?", "").strip())
    except Exception:
        return 0.0
    numbers = re.findall(r"-?\d+", response)
    if not numbers:
        return 0.0
    return 1.0 if int(numbers[-1]) == expected else 0.0

def reward_format(response: str) -> float:
    return 1.0 if re.search(r"<answer>.*</answer>", response) else 0.0
```

两条确定性规则。无需训练数据。无需人类标注。组合奖励为 `reward_math + 0.1 * reward_format`，对缺失格式的惩罚不会淹没正确性信号。

### 步骤 4：群体相对优势值

给定一组对同一提示回复的奖励列表，计算 z 分数：

```python
import numpy as np

def group_relative_advantage(rewards: list[float]) -> np.ndarray:
    r = np.array(rewards, dtype=float)
    if r.std() < 1e-8:
        return np.zeros_like(r)
    return (r - r.mean()) / (r.std() + 1e-8)
```

如果组内每个样本的奖励相同，优势值为零，没有梯度信号流动。这是一个特性。它告诉你该提示对于当前策略要么平凡可解，要么不可能解决，应该跳过该步骤。

### 步骤 5：GRPO 更新

一步，符号梯度。在生产中这会是 torch autograd 过程。这里我们直接展示更新规则。

```python
def grpo_step(policy_logprobs: np.ndarray, ref_logprobs: np.ndarray,
              advantages: np.ndarray, beta: float = 0.01, clip_eps: float = 0.2) -> dict:
    ratios = np.exp(policy_logprobs - ref_logprobs)
    unclipped = ratios * advantages
    clipped = np.clip(ratios, 1 - clip_eps, 1 + clip_eps) * advantages
    policy_loss = -np.minimum(unclipped, clipped).mean()
    kl = (ref_logprobs - policy_logprobs).mean()
    total_loss = policy_loss + beta * kl
    return {
        "policy_loss": float(policy_loss),
        "kl": float(kl),
        "total_loss": float(total_loss),
        "mean_ratio": float(ratios.mean()),
    }
```

这是 PPO 的裁剪替代目标，有一个改变：优势值来自群体相对 z 分数，而非 value function。无需训练 V(s)。无需 GAE。群体就是 baseline。

### 步骤 6：自我改进轮次

将各部分串联起来。采样一组，用规则对每个回复评分，计算优势值，报告你将送入真实优化器的指标。

```python
def self_improvement_round(prompts: list[str], policy_sampler, group_size: int = 8) -> dict:
    metrics = []
    for prompt in prompts:
        responses = [policy_sampler(prompt) for _ in range(group_size)]
        rewards = [reward_math(prompt, r) + 0.1 * reward_format(r) for r in responses]
        advantages = group_relative_advantage(rewards)
        best = responses[int(np.argmax(rewards))]
        metrics.append({
            "prompt": prompt,
            "mean_reward": float(np.mean(rewards)),
            "best_reward": float(np.max(rewards)),
            "std_reward": float(np.std(rewards)),
            "best_response": best,
            "advantages": advantages.tolist(),
        })
    return {"per_prompt": metrics,
            "overall_mean": float(np.mean([m["mean_reward"] for m in metrics]))}
```

## 使用方法

运行 `code/main.py` 将端到端运行两个循环。CAI 循环产生一组 (初始, 修正后) 配对，可用于微调。GRPO 循环产生算术问题的每提示奖励统计，展示群体相对优势值如何让弱采样器在无需 value function 或人类标注的情况下改进。

数字本身不是重点。在使用训练模型的真实运行中，奖励均值应在轮次间上升，奖励标准差应保持正值（如果降至零，说明策略已 mode collapse，应停止），与参考模型的 KL 应缓慢增长。这三条曲线——奖励均值上升、标准差稳定、KL 有界——是 GRPO 或 CAI 流程的生产健康检查。

## 交付产物

本课产出 `outputs/skill-self-improvement-auditor.md`。输入一个建议的自我改进流程，它会强制执行不可协商的关卡：一个真正可验证的奖励规则、与参考模型的 KL 预算、多样性下限和人类数据配额。它拒绝批准一个声称"纯自我改进"但没有任何外部约束的循环。

## 练习

1. 用 LLM 调用替换步骤 2 中的手写批评者。使用任何本地聊天模型。衡量批评和修正实际改善回复与保持不变的频率。

2. 添加关于事实性的第三条宪法原则。在需要事实性声明（首都、日期）的提示上运行流程，衡量修正删除事实错误与引入新错误的比例。

3. 在 CAI 阶段 2 产生的偏好配对上实现 DPO。取 20 个提示，为每个生成两个回复，让批评者为每对选出赢家，然后运行第 08 课的 DPO 损失。在相同数据上与 GRPO 路径进行比较。

4. 在 GRPO 目标函数中添加熵正则化。项 `-alpha * entropy(policy)` 配合 alpha=0.01 鼓励多样化采样。衡量它是否在 5 轮自我改进中延迟了 mode collapse。

5. 为两步算术问题构建过程奖励评分器。给定"What is (3+4)*5?"，模型必须展示中间步骤 3+4=7。将中间步骤与最终答案分开评分，并在 10 轮中比较 PRM 加权 GRPO 与纯 ORM 加权 GRPO。

## 关键术语

| 术语 | 通俗说法 | 实际含义 |
|------|---------|---------|
| Constitutional AI（宪法 AI） | "模型自我对齐" | 两阶段流程（自我批评 + RLAIF），用模型基于书面宪法的自我判断替代大部分人类偏好标注 |
| RLAIF | "无人类的 RLHF" | 基于 AI 反馈的强化学习——在模型自身生成的偏好上运行 PPO 或 DPO |
| GRPO | "无 value function 的 PPO" | 群体相对策略优化——为每个提示采样 G 个回复，使用 z 分数化的群体奖励作为优势值 |
| ORM | "奖励答案" | 结果奖励模型——仅对最终答案给出单一标量奖励 |
| PRM | "奖励每个步骤" | 过程奖励模型——对每个中间推理步骤给予奖励，通常从步骤标注数据训练而来 |
| Rule-based reward（基于规则的奖励） | "确定性评分器" | 验证器（正则表达式、sympy、测试套件），无需学习模型即可返回二元或数值分数 |
| Rejection sampling FT（拒绝采样微调） | "保留赢家，重新训练" | 采样大量回复，过滤至最高奖励的，加入 SFT 数据，重新训练 |
| Mode collapse（模式崩塌） | "模型失去多样性" | 后训练策略集中在回复空间的狭窄区域；表现为组内奖励标准差下降 |
| KL budget（KL 预算） | "允许的漂移量" | 优化器在训练停止前允许累积的与参考模型的总 KL 散度 |
| R1 moment（R1 时刻） | "模型学会了回溯" | DeepSeek 报告的行为：仅在结果奖励上训练的策略，在思维链中自发发展出自我检查和回溯能力 |

## 延伸阅读

- [Bai et al., 2022 -- "Constitutional AI: Harmlessness from AI Feedback"](https://arxiv.org/abs/2212.08073) -- Anthropic 的原始 CAI 论文，包含两阶段 SL-CAI + RLAIF 流程
- [Shao et al., 2024 -- "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models"](https://arxiv.org/abs/2402.03300) -- 引入 GRPO
- [DeepSeek-AI, 2025 -- "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"](https://arxiv.org/abs/2501.12948) -- R1 和 R1-Zero，大规模 GRPO + 规则奖励
- [Lightman et al., 2023 -- "Let's Verify Step by Step"](https://arxiv.org/abs/2305.20050) -- OpenAI 的 PRM800K 和过程奖励模型的论证
- [Wang et al., 2024 -- "Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations"](https://arxiv.org/abs/2312.08935) -- 通过 Monte Carlo rollout 自动标注 PRM
- [Huang et al., 2024 -- "Large Language Models Cannot Self-Correct Reasoning Yet"](https://arxiv.org/abs/2310.01798) -- 对无外部约束的自我改进的怀疑性反驳
