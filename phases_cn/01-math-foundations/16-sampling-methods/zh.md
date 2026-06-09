# 采样方法

> 采样是AI探索可能性空间的方式。

**类型：** Build
**语言：** Python
**前置要求：** 阶段1，课程06-07（概率、贝叶斯定理）
**时间：** ~120分钟

## 学习目标

- 仅使用均匀随机数从零开始实现逆CDF、拒绝和重要性采样
- 为语言模型token生成构建温度、top-k和top-p（核）采样
- 解释重参数化技巧及其为什么能够在VAE中通过采样进行反向传播
- 运行Metropolis-Hastings MCMC从非标准化目标分布采样

## 问题

语言模型完成处理你的提示，产生50,000个logits的向量。为其词汇表中的每个token一个。现在它必须选择一个。如何选择？

如果它总是选择最高概率的token，每个响应都是相同的。确定性的。无聊的。如果它均匀随机选择，输出是胡言乱语。答案存在于这些极端之间的某个地方，而那个地方由采样控制。

采样不仅限于文本生成。强化学习通过采样轨迹来估计策略梯度。VAE通过从学习到的分布中采样并通过随机性反向传播来学习潜在表示。扩散模型通过采样噪声并迭代去噪来生成图像。蒙特卡洛方法估计没有闭式解的积分。MCMC算法探索不可能枚举的高维后验分布。

每个生成AI系统都是一个采样系统。采样策略决定输出的质量、多样性和可控性。本课程从零开始构建每个主要采样方法，从均匀随机数开始，以驱动现代LLM和生成模型的技术结束。

## 概念

### 为什么采样很重要

采样在AI和机器学习中扮演四个基本角色：

**生成。** 语言模型、扩散模型和GAN都通过采样产生输出。采样算法直接控制创造力、连贯性和多样性。温度、top-k和nucleus采样是工程师每天调整的旋钮。

**训练。** 随机梯度下降采样小批量。Dropout采样要停用的神经元。数据增强采样随机变换。重要性采样重新加权样本以减少强化学习中的梯度方差（PPO、TRPO）。

**估计。** 机器学习中的许多量没有闭式解。数据分布上的期望损失、基于能量模型的配分函数、贝叶斯推断中的证据。蒙特卡洛估计通过对样本取平均来近似所有这些。

**探索。** MCMC算法探索贝叶斯推断中的后验分布。进化策略采样参数扰动。Thompson采样在bandits中平衡探索和利用。

核心挑战：你只能从简单分布（均匀、正态）直接采样。对于其他所有内容，你需要一种方法将简单样本转换为目标分布的样本。

### 均匀随机采样

每个采样方法从这里开始。均匀随机数生成器产生[0, 1)中的值，其中每个等长子区间具有相等概率。

```
U ~ Uniform(0, 1)

P(a <= U <= b) = b - a    对于 0 <= a <= b <= 1

性质：
  E[U] = 0.5
  Var(U) = 1/12
```

要从n个项目的离散集合中均匀采样，生成U并返回floor(n * U)。要从连续范围[a, b]中采样，计算a + (b - a) * U。

关键洞察：单个均匀随机数包含恰好正确数量的随机性，可以从任何分布产生一个样本。诀窍是找到正确的变换。

### 逆CDF方法（逆变换采样）

累积分布函数（CDF）将值映射到概率：

```
F(x) = P(X <= x)

性质：
  F是非递减的
  F(-inf) = 0
  F(+inf) = 1
  F将实线映射到[0, 1]
```

逆CDF将概率映射回值。如果U ~ Uniform(0, 1)，那么X = F_inverse(U)遵循目标分布。

```
算法：
  1. 生成 u ~ Uniform(0, 1)
  2. 返回 F_inverse(u)

为什么有效：
  P(X <= x) = P(F_inverse(U) <= x) = P(U <= F(x)) = F(x)
```

**指数分布示例：**

```
PDF: f(x) = lambda * exp(-lambda * x),   x >= 0
CDF: F(x) = 1 - exp(-lambda * x)

求解 F(x) = u 得 x：
  u = 1 - exp(-lambda * x)
  exp(-lambda * x) = 1 - u
  x = -ln(1 - u) / lambda

由于 (1 - U) 和 U 具有相同分布：
  x = -ln(u) / lambda
```

### 拒绝采样

当逆CDF难以计算时，拒绝采样从提案分布中采样并接受/拒绝。

```
算法：
  1. 从提案分布 g(x) 中采样 x
  2. 计算接受率 alpha = f(x) / (M * g(x))
     其中 M 是使得 f(x) <= M * g(x) 的常数
  3. 从 Uniform(0, 1) 采样 u
  4. 如果 u <= alpha，接受 x；否则拒绝

接受概率 = 1/M
```

**指数分布示例（使用均匀提案）：**

```python
import math
import random

def exponential_rejection(lambda_param, x_max, n_samples):
    """使用拒绝采样从指数分布采样"""
    samples = []
    while len(samples) < n_samples:
        # 从均匀分布提案采样
        x = random.uniform(0, x_max)
        # 目标pdf
        f_x = lambda_param * math.exp(-lambda_param * x)
        # 提案pdf（均匀）
        g_x = 1 / x_max
        # M * g(x) 必须 >= f(x)
        M = lambda_param  # 对于指数分布
        # 接受率
        alpha = f_x / (M * g_x)
        # 接受/拒绝
        if random.random() <= alpha:
            samples.append(x)
    return samples

samples = exponential_rejection(1.0, 5.0, 1000)
print(f"样本均值: {sum(samples)/len(samples):.4f} (期望: 1.0)")
```

### 重要性采样

重要性采样通过从提议分布采样并重新加权来估计期望。

```
E[f(x)] = sum( f(x_i) * w(x_i) ) / sum( w(x_i) )

其中 w(x_i) = p(x_i) / q(x_i)
p = 目标分布
q = 提议分布
```

**优势：** 可以从更容易采样的分布估计难以采样的分布的期望。

### MCMC：Metropolis-Hastings

Metropolis-Hastings从难以直接采样的分布采样。

```
算法：
  1. 初始化 x_current
  2. 对于每次迭代：
     a. 从提案分布 q(x'|x_current) 采样 x_proposed
     b. 计算接受率：
        alpha = min(1, (p(x_proposed) * q(x_current|x_proposed)) / 
                     (p(x_current) * q(x_proposed|x_current)))
     c. 从 Uniform(0, 1) 采样 u
     d. 如果 u <= alpha，x_current = x_proposed

对于对称提案（如高斯），q(x'|x) = q(x|x')，所以：
  alpha = min(1, p(x_proposed) / p(x_current))
```

**Gibbs采样：** Metropolis-Hastings的特例，其中提案是条件分布。

### 语言模型采样

**温度采样：**

```
probs = softmax(logits / temperature)

temperature < 1: 更尖锐的分布（更确定性）
temperature = 1: 原始分布
temperature > 1: 更平坦的分布（更随机）
```

**Top-k采样：**

```
1. 按概率排序token
2. 保留前k个token
3. 重新归一化概率
4. 从这k个token中采样
```

**Top-p（核）采样：**

```
1. 按概率排序token
2. 计算累积概率
3. 移除累积概率超过p的token
4. 从剩余token中采样
```

### 重参数化技巧

在VAE中，我们需要通过随机采样步骤反向传播。重参数化技巧将随机性从参数中分离出来。

```
标准采样：z ~ N(mu, sigma^2)
  无法反向传播通过随机节点

重参数化：z = mu + sigma * epsilon,  epsilon ~ N(0, 1)
  随机性在epsilon中，z通过mu和sigma可微
```

## 构建它

### 步骤1：逆CDF采样

```python
import math
import random

def inverse_cdf_exponential(lambda_param, n_samples):
    """使用逆CDF从指数分布采样"""
    samples = []
    for _ in range(n_samples):
        u = random.random()
        x = -math.log(1 - u) / lambda_param
        samples.append(x)
    return samples

def inverse_cdf_uniform(a, b, n_samples):
    """使用逆CDF从均匀分布采样"""
    samples = []
    for _ in range(n_samples):
        u = random.random()
        x = a + (b - a) * u
        samples.append(x)
    return samples

# 测试
exp_samples = inverse_cdf_exponential(1.0, 1000)
print(f"指数分布样本均值: {sum(exp_samples)/len(exp_samples):.4f} (期望: 1.0)")

uniform_samples = inverse_cdf_uniform(0, 10, 1000)
print(f"均匀分布样本均值: {sum(uniform_samples)/len(uniform_samples):.4f} (期望: 5.0)")
```

### 步骤2：拒绝采样

```python
import math
import random

def rejection_sampling(target_pdf, proposal_pdf, proposal_sampler, M, n_samples):
    """拒绝采样"""
    samples = []
    while len(samples) < n_samples:
        x = proposal_sampler()
        u = random.random()
        alpha = target_pdf(x) / (M * proposal_pdf(x))
        if u <= alpha:
            samples.append(x)
    return samples

# 从指数分布采样（使用均匀提案）
lambda_param = 1.0
target = lambda x: lambda_param * math.exp(-lambda_param * x) if x >= 0 else 0
proposal = lambda x: 0.2 if 0 <= x <= 5 else 0  # 均匀(0,5)
sampler = lambda: random.uniform(0, 5)
M = lambda_param  # 对于指数分布

samples = rejection_sampling(target, proposal, sampler, M, 1000)
print(f"拒绝采样样本均值: {sum(samples)/len(samples):.4f} (期望: 1.0)")
```

### 步骤3：MCMC Metropolis-Hastings

```python
import math
import random

def metropolis_hastings(target_pdf, initial_x, n_iterations, proposal_std=0.5):
    """Metropolis-Hastings MCMC"""
    x_current = initial_x
    samples = [x_current]

    for _ in range(n_iterations):
        # 提案：对称高斯
        x_proposed = random.gauss(x_current, proposal_std)

        # 接受率（对称提案）
        alpha = min(1, target_pdf(x_proposed) / target_pdf(x_current))

        # 接受/拒绝
        if random.random() <= alpha:
            x_current = x_proposed

        samples.append(x_current)

    return samples

# 从混合高斯分布采样
def target(x):
    return 0.3 * math.exp(-(x+2)**2/2) + 0.7 * math.exp(-(x-2)**2/2)

samples = metropolis_hastings(target, 0.0, 10000)
print(f"MCMC样本均值: {sum(samples)/len(samples):.4f} (期望: 0.8)")  # 0.3*(-2) + 0.7*(2) = 0.8
```

### 步骤4：语言模型采样

```python
import math
import random

def softmax(logits, temperature=1.0):
    """温度softmax"""
    scaled = [logit / temperature for logit in logits]
    max_scaled = max(scaled)
    exps = [math.exp(s - max_scaled) for s in scaled]
    sum_exps = sum(exps)
    return [e / sum_exps for e in exps]

def sample_with_temperature(logits, temperature=1.0):
    """温度采样"""
    probs = softmax(logits, temperature)
    r = random.random()
    cumulative = 0
    for i, p in enumerate(probs):
        cumulative += p
        if r <= cumulative:
            return i
    return len(probs) - 1

def sample_top_k(logits, k):
    """Top-k采样"""
    indexed = [(i, logit) for i, logit in enumerate(logits)]
    indexed.sort(key=lambda x: x[1], reverse=True)
    top_k = indexed[:k]

    # 重新归一化概率
    max_logit = top_k[0][1]
    exps = [math.exp(logit - max_logit) for _, logit in top_k]
    sum_exps = sum(exps)
    probs = [e / sum_exps for e in exps]

    # 采样
    r = random.random()
    cumulative = 0
    for i, (idx, _) in enumerate(top_k):
        cumulative += probs[i]
        if r <= cumulative:
            return idx
    return top_k[-1][0]

def sample_top_p(logits, p):
    """Top-p（核）采样"""
    indexed = [(i, logit) for i, logit in enumerate(logits)]
    indexed.sort(key=lambda x: x[1], reverse=True)

    # 计算累积概率
    max_logit = indexed[0][1]
    exps = [math.exp(logit - max_logit) for _, logit in indexed]
    sum_exps = sum(exps)
    probs = [e / sum_exps for e in exps]

    cumulative = 0
    nucleus = []
    for i, (idx, prob) in enumerate(zip([i for i, _ in indexed], probs)):
        cumulative += prob
        nucleus.append((idx, prob))
        if cumulative >= p:
            break

    # 重新归一化
    nucleus_probs = [p for _, p in nucleus]
    sum_nucleus = sum(nucleus_probs)
    nucleus_probs = [p / sum_nucleus for p in nucleus_probs]

    # 采样
    r = random.random()
    cumulative = 0
    for i, (idx, prob) in enumerate(nucleus):
        cumulative += prob
        if r <= cumulative:
            return idx
    return nucleus[-1][0]

# 测试
logits = [1.0, 2.0, 3.0, 4.0, 5.0]

print("温度采样:")
for temp in [0.5, 1.0, 2.0]:
    samples = [sample_with_temperature(logits, temp) for _ in range(1000)]
    avg = sum(samples) / len(samples)
    print(f"  温度={temp}: 平均token={avg:.2f}")

print("\nTop-k采样:")
for k in [1, 2, 3]:
    samples = [sample_top_k(logits, k) for _ in range(1000)]
    avg = sum(samples) / len(samples)
    print(f"  k={k}: 平均token={avg:.2f}")

print("\nTop-p采样:")
for p in [0.5, 0.9, 1.0]:
    samples = [sample_top_p(logits, p) for _ in range(1000)]
    avg = sum(samples) / len(samples)
    print(f"  p={p}: 平均token={avg:.2f}")
```

## 使用它

```python
import numpy as np

# 基本采样
print("均匀采样:", np.random.uniform(0, 1, 5))
print("正态采样:", np.random.normal(0, 1, 5))
print("指数采样:", np.random.exponential(1.0, 5))

# 从分布采样
probs = [0.1, 0.2, 0.3, 0.4]
print("分类采样:", np.random.choice(4, size=5, p=probs))

# MCMC（使用scipy）
from scipy.stats import norm

def target_pdf(x):
    return 0.3 * norm.pdf(x, -2, 1) + 0.7 * norm.pdf(x, 2, 1)

# 简单MCMC
n_samples = 1000
samples = []
x = 0.0
for _ in range(n_samples):
    x_proposed = np.random.normal(x, 0.5)
    alpha = min(1, target_pdf(x_proposed) / target_pdf(x))
    if np.random.random() < alpha:
        x = x_proposed
    samples.append(x)

print(f"MCMC样本均值: {np.mean(samples):.4f}")
```

## 练习

1. 实现Gibbs采样用于二元变量
2. 实现重要性采样估计正态分布的期望
3. 比较不同温度设置对文本生成的影响
4. 实现哈密顿蒙特卡洛（HMC）采样

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 采样 | "随机选择" | 从概率分布中生成随机点 |
| 逆CDF | "逆变换" | 使用累积分布函数的逆进行采样 |
| 拒绝采样 | "接受/拒绝" | 从提案分布采样并按概率接受 |
| 重要性采样 | "重新加权" | 从提议分布采样并重新加权以估计期望 |
| MCMC | "马尔可夫链采样" | 使用马尔可夫链从复杂分布采样 |
| 温度 | "随机性控制" | 控制softmax分布的尖锐程度 |
| Top-k | "前k个选择" | 仅从概率最高的k个选项中采样 |
| Top-p | "核采样" | 从累积概率达到p的最小选项集中采样 |
| 重参数化 | "可微采样" | 使采样步骤可微分以进行反向传播 |
| 蒙特卡洛 | "随机估计" | 使用随机采样估计数值量 |