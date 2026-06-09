# 推测解码与 EAGLE-3

> Phase 7 · Lesson 16 证明了数学：Leviathan 拒绝规则精确保留验证器的分布。本课是 2026 年生产推测解码的训练栈视图。EAGLE-3 将草稿模型从廉价近似转变为专门为验证器自身隐藏状态训练的小型网络，然后添加了训练时测试循环来对齐其训练和推理分布。结果：3 倍到 6.5 倍的端到端加速，聊天中每 token 接受率高于 0.9，无分布权衡。2026 年的每个生产推理栈默认发布它。

**类型:** Build
**语言:** Python（stdlib）
**前置条件:** Phase 7 · 16（推测解码数学）、Phase 10 · 12（推理优化）
**时间:** ~75 分钟

## 学习目标

- 用一句话陈述 Leviathan 定理并证明推测循环产生与验证器同分布的样本。
- 了解从原生推测解码（Leviathan 2023）到 EAGLE、EAGLE-2 和 EAGLE-3 的两年进展，并命名每一步消除的确切限制。
- 从接受率 `α` 和草稿与验证器成本比 `c` 计算期望加速，并为每种情况选择最优草稿长度 `N`。
- 从头实现完整的推测循环：草稿、验证、从残差拒绝采样、拒绝时回滚 KV 缓存、完全接受时发出额外 token。

## 问题

70B 模型上的自回归解码在 H100 上运行速度大约每秒 35 个 token。GPU 远未饱和。内存带宽是上限：每个 token 从 HBM 加载 70B 权重，做一步算术，产生一个浮点数。计算单元大部分空闲。

推测解码将其转化为你实际可以解决的吞吐量问题。廉价草稿在 `N` 个小型前向中提议 `N` 个 token。验证器在前缀加所有 `N` 个草稿上运行一次。如果验证器在位置 `i` 的分布与草稿一致（在我们即将精确化的统计意义上），我们接受；如果不一致，我们拒绝并从残差分布中采样修正。单次大模型前向产生最多 `N+1` 个接受的 token，而不是一个。

重要的定理是 Leviathan, Kalman, Matias（ICML 2023）：输出分布与直接从验证器采样产生的分布相同。不是近似。是相同的。这就是推测解码在生产中可接受的全部原因——它是纯延迟优化，没有质量权衡。

Phase 7 · Lesson 16 给你的是数学。本课给你的是训练栈。好的草稿比廉价草稿多值 2 倍的加速。EAGLE、EAGLE-2 和 EAGLE-3（Li et al., 2024–2025）将"草稿 = 相同模型的较小版本"转变为精确的工程学科。2026 年生产推理服务器默认使用 EAGLE-3。

## 概念

### 不变量：Leviathan 拒绝采样

令 `p(t)` 为给定前缀时草稿对下一个 token 的分布，`q(t)` 为验证器的。采样草稿 token `d ~ p`。以概率 `min(1, q(d) / p(d))` 接受。拒绝时从残差分布 `(q - p)_+ / ||(q - p)_+||_1` 采样。结果样本按 `q` 分布。无论 `p` 多差都成立——越差越经常拒绝，但输出保持精确。

将 `N` 个这样的调用串联，使用一次验证器前向在 `prefix + d_1 + ... + d_N` 上。验证器同时返回 `q_1, q_2, ..., q_{N+1}`。从左到右遍历。在位置 `j` 的第一次拒绝时，从 `residual(q_j, p_j)` 采样并停止。完全接受时从 `q_{N+1}` 采样一个额外 token。

### 什么决定加速

令 `α` 为每个草稿 token 的期望接受率。令 `c = cost(draft) / cost(verifier)` 为成本比。每次验证器前向的期望接受 token 数为：

```
E[accepted] = (1 - α^(N+1)) / (1 - α)
```

每个接受 token 的期望总墙钟时间为 `(N * c + 1) / E[accepted]`。关于 `N` 最小化它得到最佳点。对于 `α = 0.8, c = 0.05`：最优 `N` 约 5–7，加速 3.2×。对于 `α = 0.95, c = 0.02`：最优 `N` 约 8–10，加速达 5×。

最大的杠杆是 `α`。固定 `N = 5` 从 `α = 0.6`（原生草稿）到 `α = 0.9`（EAGLE-3），把你从每次验证器前向 2.2 个期望接受 token 带到 4.1。同一验证器近 2 倍吞吐量。

### 两年进展

**原生推测（Leviathan, 2023）。** 草稿模型是同系列独立训练的较小 LLM。容易接线，`α ≈ 0.6`，加速最好约 2 倍。

**EAGLE-1（Li et al., 2024）。** 草稿是小型 transformer——通常一两层——以验证器最后层隐藏状态为输入直接预测下一个 token。因为草稿看到验证器的特征表示，其分布更接近验证器。`α` 升到 0.7–0.8。

**EAGLE-2（Li et al., 2024）。** 添加动态草稿树：提议一个小的候选树，在一次前向中用验证器评分每个（树注意力），遍历最高概率路径。草稿长度变为每步自适应。每接受路径 token 的 `α` 升到 0.85 以上。

**EAGLE-3（Li et al., 2025, NeurIPS）。** 两个改变。第一，完全放弃特征预测损失——EAGLE-1/2 训练草稿匹配验证器的隐藏状态，这限制了数据的帮助。EAGLE-3 直接在 token 预测上训练。第二，训练时测试（TTT）：草稿训练期间，将草稿自身的先前预测反馈为多步输入，与推理时操作方式相同。这对齐训练和测试分布并阻止错误累积。测量加速：聊天上高达 6.5 倍，SGLang 在 H100 上批量 64 时 38% 吞吐量改进。

### KV 缓存回滚

验证在一次前向中将验证器的 KV 缓存扩展 `N` 个条目。如果拒绝发生在位置 `j`，位置 `j-1` 之后的缓存内容现在是错误的。两种常见实现：写入暂存缓冲区并在接受时提交（vLLM、TensorRT-LLM），或保留物理 KV 缓存加逻辑长度并在拒绝时截断。无论哪种方式，回滚成本是每层每头的字节数，与前向成本相比可忽略。

对于 EAGLE-2 树搜索，验证器用尊重树拓扑的非因果掩码运行注意力。工程很繁琐但计算是标准的 flash-attention 调用，使用自定义掩码。

### 2026 年的草稿架构

| 策略 | 草稿类型 | `α` | 加速 | 训练成本 |
|------|---------|-----|------|---------|
| 原生 | 独立的小 LLM | 0.55-0.70 | 1.8-2.3× | 无（复用现有小模型） |
| Medusa | 验证器上的额外 LM 头 | 0.65-0.75 | 2-3× | ~1B SFT token |
| EAGLE-1 | 隐藏状态上的 1 层 transformer | 0.70-0.80 | 2.5-3× | ~60B token |
| EAGLE-2 | EAGLE-1 + 动态草稿树 | 0.80-0.88 | 3-4× | ~60B token |
| EAGLE-3 | 多层特征融合 + TTT | 0.88-0.92 | 3.5-6.5× | ~60-200B token |
| Lookahead | 无草稿（Jacobi 迭代） | N/A | 1.3-1.6× | 无 |

2026 年生产中：vLLM 和 SGLang 在可用时默认使用 EAGLE-3，否则使用 EAGLE-2。TensorRT-LLM 对 Meta 和 NVIDIA 公共模型有最快的 Medusa 路径。llama.cpp 为 CPU 部署发布原生草稿。

## 构建

见 `code/main.py`。这是完整的 Leviathan 推测循环，包含所有部分：N 的草稿、验证器并行前向、每位置拒绝、残差采样、额外 token、KV 回滚以及输出分布匹配直接从 `q` 采样的经验验证。

### 步骤 1：拒绝规则

```python
def accept(q_prob, p_prob, u):
    if p_prob <= 0:
        return True
    return u < min(1.0, q_prob / p_prob)
```

### 步骤 2：残差分布

```python
def residual(q, p):
    raw = [max(0.0, qi - pi) for qi, pi in zip(q, p)]
    s = sum(raw)
    if s == 0:
        return list(q)
    return [r / s for r in raw]
```

### 步骤 3：完整的推测步骤

`spec_step` 函数从 `p` 草稿 `N` 个 token，然后在一次并行 `q` 评估中验证所有 token。对每个草稿 token 应用拒绝规则，第一次拒绝时从残差采样修正。如果全部接受，从 `q_{N+1}` 发出额外 token。

### 步骤 4：KV 回滚簿记

模拟器跟踪每个 worker 的逻辑 `kv_length`。接受 `k` 个草稿时，`kv_length += k`。位置 `j` 拒绝时，缓存已经写入 `j` 之后，但逻辑长度设为 `prefix_length + j + 1`——修正 token 之后一个。后续读取截断到逻辑长度。

### 步骤 5：Leviathan 检查

运行 50,000 个推测步骤。计算接受 token 的经验分布。与 50,000 个直接从 `q` 采样的比较。卡方统计量应远低于临界值。定理在实践中通过。

### 步骤 6：加速 vs α

通过以不同幅度扰动 `p` 远离 `q` 来扫描草稿质量。测量 `α`，然后绘制期望 token 每验证器调用作为 `α` 和 `N` 的函数。代码打印表格，展示 EAGLE-3 级草稿质量（`α ≈ 0.9`）如何解锁每次验证器调用 4-5 个 token。

## 使用

带 EAGLE-3 的生产级 `vllm serve`：

```bash
vllm serve meta-llama/Llama-3.3-70B-Instruct \
  --speculative-config '{
    "model": "yuhuili/EAGLE3-LLaMA3.3-Instruct-70B",
    "num_speculative_tokens": 5,
    "method": "eagle3"
  }'
```

SGLang 在 H100 上批量 64 使用 EAGLE-3：根据 EAGLE-3 论文，比批量 64 原生解码约多 1.38 倍吞吐量。

何时使用推测解码：

- 任何 p50 延迟比峰值吞吐量更重要的交互式聊天工作负载。
- 代码生成和结构化输出（JSON、SQL）。`α` 高于 0.9，因为目标分布高度可预测。
- 长格式生成（数千 token）。摊销加速持续回报。

何时不用：

- 非常小的模型（< 3B）。草稿不比验证器便宜多少。
- 微小批量 1 的 CPU 部署。草稿模型的内存开销可能不值得。
- 非常高温度的创意采样，`α` 崩溃。

## 发布

本课生成 `outputs/skill-eagle3-tuner.md`。给定推理工作负载（模型、批量大小、目标延迟、任务配置文件），它推荐推测解码策略和调优参数（草稿系列、`N`、树深度、温度感知切换）。

## 练习

1. 运行 `code/main.py`。确认 50,000 个样本的 Leviathan 分布检查卡方统计量保持在 95% 临界值以下。

2. 扫描 `N` 从 1 到 10，固定 `α = 0.9` 和 `c = 0.04`。绘制期望 token 每验证器调用和实际墙钟时间每 token。找出最小化墙钟时间的 `N`。解释曲线形状。

3. 修改代码模拟 EAGLE-2 树搜索：每步草稿提议形状 `[2, 2, 2]` 的树（八条候选路径）。验证器运行一次，最高概率接受路径获胜。计算每叶 `α` 和总 token 每验证器调用。与等效计算的线性链推测解码比较。

4. 实现两个并发序列的批量 KV 回滚模拟器。序列 A 所有草稿被接受；序列 B 在位置 2 拒绝。展示正确的 `kv_length` 按序列更新，没有工作被浪费。

5. 阅读 EAGLE-3 论文第 4 节（训练时测试）。用两句话解释没有 TTT 的朴素草稿训练为什么遭受暴露偏差，以及为什么训练期间将草稿自己的预测反馈修复它。将其与 seq2seq 中的定采样文献联系起来。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------|----------|
| Leviathan rule | "min(1, q 除以 p)" | 概率 `min(1, q(d)/p(d))` 的伯努利接受/拒绝，拒绝时从残差采样精确保留验证器分布 |
| Residual distribution | "(q 减 p) 正部分，归一化" | `(q - p)_+` 在零处截断并重新归一化——拒绝时采样的正确分布 |
| Acceptance rate α | "草稿正确的频率" | 拒绝规则下的期望每 token 伯努利成功概率；控制所有加速数学 |
| EAGLE-1 | "隐藏状态草稿" | 以验证器最后层隐藏状态为条件的小型 transformer 草稿（Li et al., 2024） |
| EAGLE-2 | "动态草稿树" | EAGLE-1 加上候选续写树，用树注意力在一次验证器前向中评分 |
| EAGLE-3 | "训练时测试" | 放弃特征预测损失，直接在 token 预测上训练，草稿训练期间喂入自身输出 |
| Training-time test (TTT) | "暴露偏差修复" | 训练期间自回归运行草稿使训练和测试输入分布匹配——定采样的直接类似物 |
| KV rollback | "撤销拒绝的草稿" | 拒绝后将验证器 KV 缓存重置为接受前缀长度的簿记 |
| Bonus token | "免费的那个" | 当所有 `N` 个草稿接受时，无额外验证器成本从 `q_{N+1}` 采样一个额外 token |
| Tree attention | "一次验证多个候选" | 带尊重草稿树拓扑的非因果掩码的注意力；在一次前向中为树中每个节点计算 `q_i` |

## 延伸阅读

- [Leviathan, Kalman, Matias — Fast Inference from Transformers via Speculative Decoding (arXiv:2211.17192, ICML 2023)](https://arxiv.org/abs/2211.17192) — 基础论文和等价定理
- [Chen et al. — Accelerating Large Language Model Decoding with Speculative Sampling (arXiv:2302.01318)](https://arxiv.org/abs/2302.01318) — 并发独立介绍，带有清晰证明
- [Li et al. — EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty (arXiv:2401.15077)](https://arxiv.org/abs/2401.15077) — EAGLE-1，隐藏状态条件草稿
- [Li et al. — EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees (arXiv:2406.16858)](https://arxiv.org/abs/2406.16858) — 动态树搜索
- [Li et al. — EAGLE-3: Scaling up Inference Acceleration via Training-Time Test (arXiv:2503.01840, NeurIPS 2025)](https://arxiv.org/abs/2503.01840) — 2026 年生产默认
- [Cai et al. — Medusa: Multiple Decoding Heads (arXiv:2401.10774)](https://arxiv.org/abs/2401.10774) — 无草稿替代方案
- [vLLM Speculative Decoding documentation](https://docs.vllm.ai/en/latest/features/spec_decode.html) — 所有策略接线的规范生产参考
