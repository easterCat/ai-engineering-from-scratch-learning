# 随机过程

> 具有结构的随机性。随机游走、马尔可夫链和扩散模型背后的数学。

**类型：** Learn
**语言：** Python
**前置要求：** 阶段1，课程06-07（概率、贝叶斯）
**时间：** ~75分钟

## 学习目标

- 模拟1D和2D随机游走并验证位移的sqrt(n)缩放
- 构建马尔可夫链模拟器并通过特征分解计算其平稳分布
- 实现Metropolis-Hastings MCMC和Langevin动力学从目标分布采样
- 将前向扩散过程与布朗运动联系起来，并解释逆过程如何生成数据

## 问题

许多AI系统涉及随时间演变的随机性。不是静态随机性——是结构化的、顺序的随机性，其中每一步都依赖于之前发生的事情。

语言模型一次生成一个token。每个token依赖于之前的上下文。模型输出概率分布，从中采样，然后继续。这是一个随机过程。

扩散模型逐步向图像添加噪声，直到它变成纯静态。然后它们反转过程，逐步去噪，直到出现新图像。前向过程是马尔可夫链。逆过程是学习到的向后运行的马尔可夫链。

强化学习代理在环境中采取行动。每个行动导致具有某些概率的新状态。代理在随机世界中遵循随机策略。整个事情是一个马尔可夫决策过程。

MCMC采样——贝叶斯推断的支柱——构建一个马尔可夫链，其平稳分布是你想要采样的后验。

所有这些都建立在四个基础思想之上：
1. 随机游走——最简单的随机过程
2. 马尔可夫链——具有转移矩阵的结构化随机性
3. Langevin动力学——带噪声的梯度下降
4. Metropolis-Hastings——从任何分布采样

## 概念

### 随机游走

从位置0开始。每一步，抛一枚公平硬币。正面：向右移动（+1）。反面：向左移动（-1）。

n步后，你的位置是n个随机+/-1值的和。期望位置是0（游走是无偏的）。但与原点的期望距离增长为sqrt(n)。

这违反直觉。游走是公平的——没有向任一方向的漂移。但随着时间的推移，它离起点越来越远。n步后的标准差是sqrt(n)。

```
步骤0：  位置 = 0
步骤1：  位置 = +1 或 -1
步骤2：  位置 = +2, 0, 或 -2
...
步骤100：与原点的期望距离 ~ 10 (sqrt(100))
步骤10000：与原点的期望距离 ~ 100 (sqrt(10000))
```

**在2D中**，游走以相等概率向上、下、左、右移动。相同的sqrt(n)缩放适用于与原点的距离。路径描绘出类似分形的图案。

**为什么是sqrt(n)？** 每一步以相等概率为+1或-1。n步后，位置S_n = X_1 + X_2 + ... + X_n，其中每个X_i是+/-1。每一步的方差是1，步骤是独立的，所以Var(S_n) = n。标准差 = sqrt(n)。根据中心极限定理，S_n / sqrt(n)收敛到标准正态分布。

这种sqrt(n)缩放在机器学习中无处不在。SGD噪声缩放为1/sqrt(batch_size)。嵌入维度缩放为sqrt(d)。平方根是独立随机加法的特征。

**与布朗运动的联系。** 取步长为1/sqrt(n)、每单位时间n步的随机游走。当n趋于无穷大时，游走收敛到布朗运动B(t)——一个连续时间过程，其中B(t)正态分布，均值为0，方差为t。

布朗运动是扩散的数学基础。它模拟流体中粒子的随机晃动、股票价格的波动，以及——关键的是——扩散模型中的噪声过程。

**赌徒破产。** 从位置k开始的随机游走者，在0和N处有吸收壁。在到达0之前到达N的概率是多少？对于公平游走：P(到达N) = k/N。这出奇地简单和优雅。它与鞅理论联系起来——公平随机游走是鞅（期望未来值 = 当前值）。

### 马尔可夫链

马尔可夫链是根据固定概率在状态之间转换的系统。关键性质：下一个状态仅依赖于当前状态，不依赖于历史。

```
P(X_{t+1} = j | X_t = i, X_{t-1} = ...) = P(X_{t+1} = j | X_t = i)
```

这是马尔可夫性质。它意味着你可以用转移矩阵P描述整个动力学：

```
P[i][j] = 从状态i到状态j的概率
```

P的每行和为1（你必须去某个地方）。

**示例——天气：**

```
状态：晴天(0)，雨天(1)，多云(2)

P = [[0.7, 0.1, 0.2],    （如果晴天：70%晴天，10%雨天，20%多云）
     [0.3, 0.4, 0.3],    （如果雨天：30%晴天，40%雨天，30%多云）
     [0.4, 0.2, 0.4]]    （如果多云：40%晴天，20%雨天，40%多云）
```

从任何状态开始。经过多次转换后，状态分布收敛到平稳分布π，其中π * P = π。这是P的左特征向量，特征值为1。

对于天气链，平稳分布可能是[0.53, 0.18, 0.29]——长期来看，无论起始状态如何，53%的时间是晴天。

```mermaid
graph LR
    S["晴天"] -->|0.7| S
    S -->|0.1| R["雨天"]
    S -->|0.2| C["多云"]
    R -->|0.3| S
    R -->|0.4| R
    R -->|0.3| C
    C -->|0.4| S
    C -->|0.2| R
    C -->|0.4| C
```

### 平稳分布

平稳分布是转换后保持不变的分布。

```
π * P = π

其中 π 是行向量，P 是转移矩阵

计算：
  1. 求解 (P^T - I)π^T = 0
  2. 添加约束 Σπ_i = 1
  3. 使用特征分解：π 是 P^T 的特征值1对应的特征向量
```

### 详细平衡

如果对于所有i, j：π_i * P_ij = π_j * P_ji，则马尔可夫链满足详细平衡。

**含义：** 详细平衡保证平稳分布是π。这是MCMC工作的关键。

### MCMC采样

MCMC构建一个马尔可夫链，其平稳分布是目标分布。

```
Metropolis-Hastings算法：
  1. 从任意状态开始
  2. 从提议分布采样提议状态
  3. 以概率 alpha = min(1, p(提议)/p(当前)) 接受提议
  4. 重复
```

### Langevin动力学

Langevin动力学是带噪声的梯度下降。它采样目标分布。

```
dx = -∇U(x)dt + √(2T)dW

其中：
  -∇U(x) 是梯度（下坡）
  √(2T)dW 是噪声（随机扰动）
  T 是温度（噪声大小）
```

**物理类比：** 粒子在势能U(x)中运动，受热噪声扰动。

### 扩散模型

扩散模型使用随机过程生成数据。

```
前向过程（添加噪声）：
  q(x_t | x_{t-1}) = N(x_t; √(1-β_t)x_{t-1}, β_t I)

  逐步添加噪声，直到数据变成纯噪声。

逆向过程（去噪）：
  p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), Σ_θ(x_t, t))

  学习去噪步骤。

生成：
  从纯噪声 x_T ~ N(0, I) 开始
  迭代应用逆向过程
  得到 x_0（生成的数据）
```

**关键洞察：** 前向过程是马尔可夫链。逆向过程是学习到的马尔可夫链。两者都使用相同的数学框架。

## 构建它

### 步骤1：随机游走

```python
import random
import math

def random_walk_1d(n_steps):
    """1D随机游走"""
    position = 0
    positions = [position]

    for _ in range(n_steps):
        step = random.choice([-1, 1])
        position += step
        positions.append(position)

    return positions

def random_walk_2d(n_steps):
    """2D随机游走"""
    x, y = 0, 0
    positions = [(x, y)]

    for _ in range(n_steps):
        direction = random.choice([(1, 0), (-1, 0), (0, 1), (0, -1)])
        x += direction[0]
        y += direction[1]
        positions.append((x, y))

    return positions

# 测试
random.seed(42)
positions_1d = random_walk_1d(1000)
positions_2d = random_walk_2d(1000)

print(f"1D随机游走最终位置: {positions_1d[-1]}")
print(f"1D与原点距离: {abs(positions_1d[-1]):.2f} (期望: ~{math.sqrt(1000):.2f})")

print(f"2D随机游走最终位置: {positions_2d[-1]}")
distance_2d = math.sqrt(positions_2d[-1][0]**2 + positions_2d[-1][1]**2)
print(f"2D与原点距离: {distance_2d:.2f} (期望: ~{math.sqrt(1000):.2f})")
```

### 步骤2：马尔可夫链

```python
import numpy as np

class MarkovChain:
    def __init__(self, transition_matrix, states):
        self.P = np.array(transition_matrix)
        self.states = states
        self.n_states = len(states)

    def stationary_distribution(self):
        """计算平稳分布"""
        # 求解 πP = π
        A = self.P.T - np.eye(self.n_states)
        A[-1] = 1  # 添加约束 Σπ_i = 1
        b = np.zeros(self.n_states)
        b[-1] = 1

        pi = np.linalg.solve(A, b)
        return pi

    def simulate(self, initial_state, n_steps):
        """模拟马尔可夫链"""
        current = initial_state
        history = [current]

        for _ in range(n_steps):
            probs = self.P[current]
            next_state = np.random.choice(self.n_states, p=probs)
            current = next_state
            history.append(current)

        return history

# 测试
P = [[0.7, 0.1, 0.2],
     [0.3, 0.4, 0.3],
     [0.4, 0.2, 0.4]]

states = ["晴天", "雨天", "多云"]
mc = MarkovChain(P, states)

pi = mc.stationary_distribution()
print("平稳分布:")
for state, prob in zip(states, pi):
    print(f"  {state}: {prob:.4f}")

# 模拟
np.random.seed(42)
history = mc.simulate(0, 1000)
print(f"\n1000步模拟:")
for state in states:
    count = history.count(states.index(state))
    print(f"  {state}: {count/1000:.4f} (期望: {pi[states.index(state)]:.4f})")
```

### 步骤3：Metropolis-Hastings MCMC

```python
import numpy as np

def metropolis_hastings(target_pdf, initial_x, n_samples, proposal_std=0.5):
    """Metropolis-Hastings MCMC"""
    x_current = initial_x
    samples = [x_current]

    for _ in range(n_samples):
        # 提案：对称高斯
        x_proposed = np.random.normal(x_current, proposal_std)

        # 接受率（对称提案）
        alpha = min(1, target_pdf(x_proposed) / target_pdf(x_current))

        # 接受/拒绝
        if np.random.random() < alpha:
            x_current = x_proposed

        samples.append(x_current)

    return samples

# 测试：从混合高斯采样
def target(x):
    return 0.3 * np.exp(-(x+2)**2/2) + 0.7 * np.exp(-(x-2)**2/2)

np.random.seed(42)
samples = metropolis_hastings(target, 0.0, 10000)
print(f"MCMC样本均值: {np.mean(samples):.4f} (期望: 0.8)")
print(f"MCMC样本方差: {np.var(samples):.4f}")
```

### 步骤4：Langevin动力学

```python
import numpy as np

def langevin_dynamics(gradient, initial_x, n_steps, dt=0.01, temperature=1.0):
    """Langevin动力学"""
    x = initial_x
    history = [x]

    for _ in range(n_steps):
        grad = gradient(x)
        noise = np.random.normal(0, np.sqrt(2 * dt * temperature))
        x = x - grad * dt + noise
        history.append(x)

    return history

# 测试：采样分布 p(x) ∝ exp(-x^2/2)
def gradient(x):
    return x  # -∇ log p(x) = x

np.random.seed(42)
samples = langevin_dynamics(gradient, 5.0, 10000)
print(f"Langevin样本均值: {np.mean(samples):.4f} (期望: 0)")
print(f"Langevin样本方差: {np.var(samples):.4f} (期望: 1)")
```

## 使用它

```python
import numpy as np

# 随机游走
walk = np.cumsum(np.random.choice([-1, 1], size=1000))
print(f"随机游走最终位置: {walk[-1]}")

# 马尔可夫链
P = np.array([[0.7, 0.1, 0.2],
              [0.3, 0.4, 0.3],
              [0.4, 0.2, 0.4]])

# 平稳分布
eigenvalues, eigenvectors = np.linalg.eig(P.T)
idx = np.argmin(np.abs(eigenvalues - 1))
pi = np.real(eigenvectors[:, idx])
pi = pi / np.sum(pi)
print(f"平稳分布: {pi}")

# MCMC
from scipy.stats import norm

def target(x):
    return 0.3 * norm.pdf(x, -2, 1) + 0.7 * norm.pdf(x, 2, 1)

samples = []
x = 0.0
for _ in range(10000):
    x_proposed = np.random.normal(x, 0.5)
    alpha = min(1, target(x_proposed) / target(x))
    if np.random.random() < alpha:
        x = x_proposed
    samples.append(x)

print(f"MCMC样本均值: {np.mean(samples):.4f}")
```

## 练习

1. 实现Gibbs采样用于二元变量
2. 实现模拟退火用于优化
3. 使用扩散模型生成简单图像
4. 实现隐马尔可夫模型（HMM）

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 随机过程 | "随机演变" | 随时间演变的随机变量序列 |
| 随机游走 | "醉汉走路" | 每步随机移动的简单过程 |
| 马尔可夫链 | "无记忆链" | 下一个状态仅依赖于当前状态 |
| 平稳分布 | "长期分布" | 转换后保持不变的分布 |
| MCMC | "马尔可夫链采样" | 使用马尔可夫链从复杂分布采样 |
| Langevin动力学 | "梯度下降+噪声" | 带噪声的梯度下降用于采样 |
| 扩散模型 | "去噪生成" | 通过反转噪声过程生成数据 |
| 布朗运动 | "连续随机游走" | 连续时间的随机过程 |
| 详细平衡 | "可逆条件" | 保证平稳分布的条件 |
| 转移概率 | "下一步概率" | 从一个状态到另一个状态的概率 |