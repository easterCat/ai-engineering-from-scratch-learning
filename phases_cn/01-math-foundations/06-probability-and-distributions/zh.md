# 概率与分布

> 概率是AI用来表达不确定性的语言。

**类型：** Learn
**语言：** Python
**前置要求：** 阶段1，课程01-04
**时间：** ~75分钟

## 学习目标

- 从零开始为伯努利、分类、泊松、均匀和正态分布实现PMF和PDF
- 计算期望值、方差，并使用中心极限定理解释为什么高斯分布占主导地位
- 使用数值稳定性技巧（减去最大logit）构建softmax和log-softmax函数
- 从logits计算交叉熵损失，并将其与负对数似然联系起来

## 问题

分类器输出 `[0.03, 0.91, 0.06]`。语言模型从50,000个候选中选择下一个词。扩散模型通过从学习到的分布中采样生成图像。所有这些都在起作用。

模型的每个预测都是一个概率分布。每个损失函数衡量预测分布与真实分布的距离。每个训练步骤调整参数以使一个分布看起来更像另一个。没有概率，你无法阅读一篇机器学习论文、调试一个模型，或理解为什么你的训练损失是NaN。

## 概念

### 事件、样本空间和概率

样本空间S是所有可能结果的集合。事件是样本空间的子集。概率将事件映射到0和1之间的数字。

```
抛硬币：
  S = {H, T}
  P(H) = 0.5,  P(T) = 0.5

掷骰子：
  S = {1, 2, 3, 4, 5, 6}
  P(偶数) = P({2, 4, 6}) = 3/6 = 0.5
```

三个公理定义了所有概率：
1. 对于任何事件A，P(A) >= 0
2. P(S) = 1（总会有事情发生）
3. 当A和B不能同时发生时，P(A或B) = P(A) + P(B)

其他一切（贝叶斯定理、期望、分布）都遵循这三条规则。

### 条件概率和独立性

P(A|B)是在B发生的情况下A的概率。

```
P(A|B) = P(A且B) / P(B)

示例：一副扑克牌
  P(K | 人脸牌) = P(K且人脸牌) / P(人脸牌)
                  = (4/52) / (12/52)
                  = 4/12 = 1/3
```

当知道一个事件对另一个事件一无所知时，两个事件是独立的：

```
独立：  P(A|B) = P(A)
等价于：P(A且B) = P(A) * P(B)
```

抛硬币是独立的。不放回地抽牌则不是。

### 概率质量函数与概率密度函数

离散随机变量具有概率质量函数（PMF）。每个结果都有一个特定的概率，你可以直接读取。

```
PMF: P(X = k)

公平骰子：
  P(X = 1) = 1/6
  P(X = 2) = 1/6
  ...
  P(X = 6) = 1/6

  所有概率之和 = 1
```

连续随机变量具有概率密度函数（PDF）。单点处的密度不是概率。概率来自对密度在区间上的积分。

```
PDF: f(x)

P(a <= X <= b) = 从a到b的f(x)积分

f(x)可以大于1（密度，不是概率）
从-∞到+∞的f(x) dx积分 = 1
```

这种区别在机器学习中很重要。分类输出是PMF（离散选择）。VAE潜在空间使用PDF（连续）。

### 常见分布

**伯努利：** 一次试验，两个结果。建模二分类。

```
伯努利(p):
  P(X = 1) = p
  P(X = 0) = 1-p

  期望值: p
  方差: p(1-p)

  示例: 掷硬币 (p=0.5), 垃圾邮件分类 (p=0.3)
```

**分类：** 一次试验，K个结果。建模多分类。

```
分类(p1, p2, ..., pk):
  P(X = i) = pi
  所有pi之和 = 1

  示例: MNIST数字 (10类), 文本生成 (词汇表大小)
```

**泊松：** 在固定时间/空间内发生k次事件。计数数据。

```
泊松(λ):
  P(X = k) = (λ^k * e^(-λ)) / k!

  期望值: λ
  方差: λ

  示例: 每小时到达次数, 每页错误数
```

**均匀：** 区间内所有值等可能。

```
均匀(a, b):
  f(x) = 1/(b-a) 对于 a <= x <= b

  期望值: (a+b)/2
  方差: (b-a)^2/12

  示例: 随机初始化, 蒙特卡洛采样
```

**正态（高斯）：** 钟形曲线。自然界中最常见的分布。

```
正态(μ, σ²):
  f(x) = (1/√(2πσ²)) * e^(-(x-μ)²/(2σ²))

  期望值: μ
  方差: σ²

  标准正态: μ=0, σ=1

  示例: 误差, 噪声, 权重初始化
```

### 中心极限定理

独立随机变量的和（无论其原始分布如何）都趋向正态分布。

```
如果 X1, X2, ..., Xn 是独立同分布的，
那么 (X1 + X2 + ... + Xn) / √n → 正态分布

这就是为什么正态分布无处不在：
- 测量误差是许多小误差的和
- 样本均值是许多随机样本的和
- 神经网络中的信号是许多小贡献的和
```

### 期望值和方差

**期望值（均值）：** 平均结果。

```
离散: E[X] = Σ x * P(X=x)
连续: E[X] = ∫ x * f(x) dx

线性: E[aX + b] = aE[X] + b
```

**方差：** 变异性。

```
Var(X) = E[(X - μ)²] = E[X²] - (E[X])²

标准差: σ = √Var(X)

性质:
Var(aX + b) = a²Var(X)
独立: Var(X+Y) = Var(X) + Var(Y)
```

### Softmax函数

将logits转换为概率分布。

```
softmax(z_i) = e^(z_i) / Σ e^(z_j)

性质:
- 所有值在0和1之间
- 所有值之和 = 1
- 保持相对顺序
```

**数值稳定性：** 减去最大logit以防止溢出。

```
softmax(z_i) = e^(z_i - max(z)) / Σ e^(z_j - max(z))

为什么有效: e^(z_i - max(z)) = e^(z_i) / e^(max(z))
分子分母中的 e^(max(z)) 抵消。
```

### 交叉熵损失

衡量两个概率分布之间的差异。

```
H(p, q) = -Σ p(x) * log(q(x))

对于分类（p是one-hot）:
H(p, q) = -log(q(正确类别))

从logits计算:
loss = -log(softmax(logits)[正确类别])
     = -logits[正确类别] + log(Σ e^(logits))
```

**与最大似然的联系：** 最小化交叉熵等价于最大化似然。

```
最大似然: max Σ log P(y_i | x_i)
对于分类: max Σ log softmax(z_i)[y_i]
等价于: min Σ cross_entropy(one_hot(y_i), softmax(z_i))
```

## 构建它

### 步骤1：从零开始的PMF和PDF

```python
import math

def pmf_bernoulli(k, p):
    """伯努利分布PMF"""
    if k == 0:
        return 1 - p
    elif k == 1:
        return p
    else:
        return 0

def pmf_poisson(k, lam):
    """泊松分布PMF"""
    return (lam ** k * math.exp(-lam)) / math.factorial(k)

def pdf_uniform(x, a, b):
    """均匀分布PDF"""
    if a <= x <= b:
        return 1 / (b - a)
    else:
        return 0

def pdf_normal(x, mu, sigma):
    """正态分布PDF"""
    return (1 / math.sqrt(2 * math.pi * sigma ** 2)) * \
           math.exp(-(x - mu) ** 2 / (2 * sigma ** 2))

# 测试
print(f"Bernoulli(0.3) P(X=1) = {pmf_bernoulli(1, 0.3)}")
print(f"Poisson(λ=3) P(X=2) = {pmf_poisson(2, 3)}")
print(f"Uniform(0,1) f(0.5) = {pdf_uniform(0.5, 0, 1)}")
print(f"Normal(0,1) f(0) = {pdf_normal(0, 0, 1)}")
```

### 步骤2：期望值和方差

```python
def expectation(values, probs):
    """离散随机变量的期望值"""
    return sum(v * p for v, p in zip(values, probs))

def variance(values, probs):
    """离散随机变量的方差"""
    mu = expectation(values, probs)
    return expectation([(v - mu) ** 2 for v in values], probs)

# 伯努利分布
values = [0, 1]
probs = [0.7, 0.3]
print(f"Bernoulli(0.3):")
print(f"  E[X] = {expectation(values, probs)}")
print(f"  Var(X) = {variance(values, probs)}")

# 均匀分布
values = [1, 2, 3, 4, 5, 6]
probs = [1/6] * 6
print(f"\nFair die:")
print(f"  E[X] = {expectation(values, probs)}")
print(f"  Var(X) = {variance(values, probs)}")
```

### 步骤3：Softmax和数值稳定性

```python
def softmax(logits):
    """标准softmax（可能溢出）"""
    exps = [math.exp(z) for z in logits]
    sum_exps = sum(exps)
    return [e / sum_exps for e in exps]

def softmax_stable(logits):
    """数值稳定的softmax"""
    max_logit = max(logits)
    exps = [math.exp(z - max_logit) for z in logits]
    sum_exps = sum(exps)
    return [e / sum_exps for e in exps]

# 测试数值稳定性
logits = [1000, 1001, 1002]
print("Standard softmax:", softmax(logits))  # 可能溢出
print("Stable softmax:", softmax_stable(logits))  # 正常工作
```

### 步骤4：交叉熵损失

```python
def cross_entropy_from_logits(logits, target):
    """从logits计算交叉熵损失"""
    # 数值稳定的softmax
    max_logit = max(logits)
    exps = [math.exp(z - max_logit) for z in logits]
    sum_exps = sum(exps)
    probs = [e / sum_exps for e in exps]

    # 交叉熵
    return -math.log(probs[target])

def cross_entropy(true_probs, pred_probs):
    """从概率计算交叉熵"""
    return -sum(p * math.log(q) for p, q in zip(true_probs, pred_probs))

# 测试
logits = [2.0, 1.0, 0.1]
target = 0  # 正确类别
loss = cross_entropy_from_logits(logits, target)
print(f"Cross-entropy loss: {loss:.4f}")

# 验证
probs = softmax_stable(logits)
print(f"Probabilities: {[f'{p:.4f}' for p in probs]}")
print(f"Manual CE: {-math.log(probs[0]):.4f}")
```

### 步骤5：中心极限定理演示

```python
import random
import math

def sample_uniform():
    """从均匀分布采样"""
    return random.random()

def sample_sum(n_samples):
    """n个均匀样本的和"""
    return sum(sample_uniform() for _ in range(n_samples))

# 演示中心极限定理
n_experiments = 10000
sample_sizes = [1, 5, 10, 30]

for n in sample_sizes:
    sums = [sample_sum(n) for _ in range(n_experiments)]
    mean = sum(sums) / len(sums)
    variance = sum((s - mean) ** 2 for s in sums) / len(sums)
    std = math.sqrt(variance)

    print(f"n={n:2d}: mean={mean:.4f} (期望={n/2:.4f}), "
          f"std={std:.4f} (期望={math.sqrt(n/12):.4f})")
```

### 步骤6：从零开始的朴素贝叶斯分类器

```python
import math
from collections import defaultdict

class NaiveBayes:
    def __init__(self):
        self.class_probs = {}
        self.feature_probs = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self.classes = set()

    def fit(self, X, y):
        n = len(y)
        class_counts = defaultdict(int)

        # 统计类别和特征
        for xi, yi in zip(X, y):
            class_counts[yi] += 1
            self.classes.add(yi)
            for j, xij in enumerate(xi):
                self.feature_probs[yi][j][xij] += 1

        # 计算概率
        for c in self.classes:
            self.class_probs[c] = class_counts[c] / n
            for j in self.feature_probs[c]:
                total = sum(self.feature_probs[c][j].values())
                for val in self.feature_probs[c][j]:
                    self.feature_probs[c][j][val] /= total

    def predict(self, X):
        predictions = []
        for xi in X:
            scores = {}
            for c in self.classes:
                scores[c] = math.log(self.class_probs[c])
                for j, xij in enumerate(xi):
                    if xij in self.feature_probs[c][j]:
                        scores[c] += math.log(self.feature_probs[c][j][xij])
                    else:
                        scores[c] += math.log(1e-10)  # 拉普拉斯平滑
            predictions.append(max(scores, key=scores.get))
        return predictions

# 简单示例
X = [[1, 0], [1, 1], [0, 1], [0, 0]]
y = [1, 1, 0, 0]

nb = NaiveBayes()
nb.fit(X, y)
predictions = nb.predict(X)
print(f"Predictions: {predictions}")
```

## 使用它

```python
import numpy as np
from scipy import stats

# 创建分布
bernoulli = stats.bernoulli(p=0.3)
poisson = stats.poisson(mu=3)
normal = stats.norm(loc=0, scale=1)

# 采样
print(f"Bernoulli samples: {bernoulli.rvs(size=5)}")
print(f"Poisson samples: {poisson.rvs(size=5)}")
print(f"Normal samples: {normal.rvs(size=5)}")

# PMF/PDF
print(f"Bernoulli P(X=1): {bernoulli.pmf(1)}")
print(f"Poisson P(X=2): {poisson.pmf(2)}")
print(f"Normal f(0): {normal.pdf(0)}")

# 交叉熵
from scipy.special import rel_entr
p = np.array([0.1, 0.7, 0.2])
q = np.array([0.2, 0.6, 0.2])
ce = np.sum(rel_entr(p, q))
print(f"Cross-entropy: {ce:.4f}")
```

## 练习

1. 实现拉普拉斯平滑的朴素贝叶斯分类器，在文本分类上测试
2. 从零开始实现核密度估计（KDE），与直方图比较
3. 推导并实现Beta分布的PMF，展示它如何作为伯努利分布的共轭先验
4. 实现拒绝采样从复杂分布生成样本

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 概率 | "可能性" | 事件发生的度量，0到1之间 |
| PMF | "离散概率" | 离散随机变量每个可能值的概率 |
| PDF | "连续概率" | 连续随机变量的密度函数 |
| 期望值 | "均值" | 平均结果，概率加权平均 |
| 方差 | "变异性" | 值分布的度量 |
| 中心极限定理 | "和趋向正态" | 独立随机变量的和趋向正态分布 |
| Softmax | "概率转换" | 将logits转换为概率分布 |
| 交叉熵 | "损失函数" | 衡量两个概率分布之间的差异 |
| 负对数似然 | "等价损失" | 最小化交叉熵等价于最大化似然 |