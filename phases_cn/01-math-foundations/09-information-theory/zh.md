# 信息论

> 信息论衡量惊讶。损失函数建立在它之上。

**类型：** Learn
**语言：** Python
**前置要求：** 阶段1，课程06（概率）
**时间：** ~60分钟

## 学习目标

- 从零开始计算熵、交叉熵和KL散度，并解释它们之间的关系
- 推导为什么最小化交叉熵损失等价于最大化对数似然
- 计算特征和目标之间的互信息以对特征重要性排序
- 解释困惑度作为语言模型选择的有效词汇大小

## 问题

你在每个训练的分类模型中调用 `CrossEntropyLoss()`。你在每篇语言模型论文中看到"困惑度"。你在VAE、蒸馏和RLHF中读到KL散度。这些不是不相关的概念。它们都是同一个想法，只是戴着不同的帽子。

信息论为你提供了推理不确定性、压缩和预测的语言。Claude Shannon在1948年发明它来解决通信问题。结果，训练神经网络是一个通信问题：模型试图通过学习权重的噪声信道传输正确的标签。

本课程从零开始构建每个公式，以便你看到它们来自哪里以及为什么有效。

## 概念

### 信息内容（惊讶）

当不太可能发生的事情发生时，它携带更多信息。硬币正面朝上？不惊讶。彩票中奖？非常惊讶。

概率为p的事件的信息内容是：

```
I(x) = -log(p(x))
```

使用以2为底的对数给你比特。使用自然对数给你奈特。相同的想法，不同的单位。

```
事件              概率    惊讶（比特）
公平硬币正面    0.5            1.0
掷出6        0.167          2.58
千分之一事件    0.001          9.97
确定事件      1.0            0.0
```

确定事件携带零信息。你已经知道它们会发生。

### 熵（平均惊讶）

熵是分布所有可能结果的期望惊讶。

```
H(P) = -sum( p(x) * log(p(x)) )  对于所有x
```

公平硬币对二元变量具有最大熵：1比特。有偏硬币（99%正面）具有低熵：0.08比特。你已经知道会发生什么，所以每次抛掷几乎什么都没告诉你。

```
公平硬币：    H = -(0.5 * log2(0.5) + 0.5 * log2(0.5)) = 1.0 比特
有偏硬币：  H = -(0.99 * log2(0.99) + 0.01 * log2(0.01)) = 0.08 比特
```

熵衡量分布中不可减少的不确定性。你无法压缩到它以下。

### 交叉熵（你每天使用的损失函数）

交叉熵衡量当你使用分布Q编码实际来自分布P的事件时的平均惊讶。

```
H(P, Q) = -sum( p(x) * log(q(x)) )  对于所有x
```

P是真实分布（标签）。Q是你的模型的预测。如果Q完美匹配P，交叉熵等于熵。任何不匹配都会使其更大。

在分类中，P是one-hot向量（真实类别概率为1，其他为0）。这简化了交叉熵为：

```
H(P, Q) = -log(q(true_class))
```

这就是分类的整个交叉熵损失公式。最大化正确类别的预测概率。

### KL散度（分布之间的距离）

KL散度衡量你使用Q而不是P得到多少额外惊讶。

```
D_KL(P || Q) = sum( p(x) * log(p(x) / q(x)) )  对于所有x
             = H(P, Q) - H(P)
```

交叉熵是熵加上KL散度。由于真实分布的熵在训练期间是常数，最小化交叉熵与最小化KL散度相同。你在推动你的模型分布向真实分布。

KL散度不是对称的：D_KL(P || Q) != D_KL(Q || P)。它不是真正的距离度量。

### 互信息

互信息衡量知道一个变量告诉你多少关于另一个变量的信息。

```
I(X; Y) = sum( p(x,y) * log(p(x,y) / (p(x) * p(y))) )  对于所有x,y
         = D_KL(P(X,Y) || P(X) * P(Y))
         = H(X) - H(X|Y)
         = H(Y) - H(Y|X)
```

如果X和Y独立，I(X; Y) = 0。如果X完全确定Y，I(X; Y) = H(Y)。

### 困惑度

困惑度是交叉熵的指数：

```
PPL(Q) = 2^H(P, Q)  或  exp(H(P, Q))
```

直观地，困惑度是模型在每一步平均选择的"有效选项"数。

```
困惑度1：确定性选择（总是猜同一个）
困惑度V：随机选择（V是词汇表大小）
困惑度< V：比随机好
```

对于语言模型，困惑度越低越好。GPT-2的困惑度约为30-50，意味着它在每一步平均从30-50个词中选择。

### 熵编码

信息论也给出最优编码长度。

**霍夫曼编码：** 高概率符号用短码，低概率符号用长码。

```
符号    概率    霍夫曼码
A      0.5     0
B      0.25    10
C      0.125   110
D      0.125   111

平均码长 = 0.5*1 + 0.25*2 + 0.125*3 + 0.125*3 = 1.75 比特
熵 = 1.75 比特（达到最优）
```

**算术编码：** 将整个消息编码为一个数字。更接近熵极限。

### 数据处理不等式

对于马尔可夫链 X → Y → Z：

```
I(X; Z) <= I(X; Y)
```

处理不能增加信息。这解释了为什么深层网络难以训练：每一层都丢失一些信息。

## 构建它

### 步骤1：从零开始的熵

```python
import math

def entropy(probs):
    """计算分布的熵"""
    return -sum(p * math.log2(p) for p in probs if p > 0)

# 测试
fair_coin = [0.5, 0.5]
biased_coin = [0.99, 0.01]
uniform = [1/6] * 6

print(f"公平硬币熵: {entropy(fair_coin):.4f} 比特")
print(f"有偏硬币熵: {entropy(biased_coin):.4f} 比特")
print(f"公平骰子熵: {entropy(uniform):.4f} 比特")
```

### 步骤2：交叉熵

```python
def cross_entropy(p_probs, q_probs):
    """计算交叉熵 H(P, Q)"""
    return -sum(p * math.log2(q) for p, q in zip(p_probs, q_probs) if p > 0)

# 测试
p = [0.5, 0.5]  # 真实分布
q1 = [0.5, 0.5]  # 完美预测
q2 = [0.9, 0.1]  # 不完美预测
q3 = [0.1, 0.9]  # 错误预测

print(f"完美预测: {cross_entropy(p, q1):.4f}")
print(f"不完美预测: {cross_entropy(p, q2):.4f}")
print(f"错误预测: {cross_entropy(p, q3):.4f}")
```

### 步骤3：KL散度

```python
def kl_divergence(p_probs, q_probs):
    """计算KL散度 D_KL(P || Q)"""
    kl = 0
    for p, q in zip(p_probs, q_probs):
        if p > 0:
            if q > 0:
                kl += p * math.log2(p / q)
            else:
                kl = float('inf')  # 如果q=0但p>0，KL为无穷大
    return kl

# 测试
p = [0.5, 0.5]
q_perfect = [0.5, 0.5]
q_good = [0.6, 0.4]
q_bad = [0.1, 0.9]

print(f"完美匹配: {kl_divergence(p, q_perfect):.4f}")
print(f"良好匹配: {kl_divergence(p, q_good):.4f}")
print(f"错误匹配: {kl_divergence(p, q_bad):.4f}")

# 验证 H(P,Q) = H(P) + D_KL(P||Q)
print(f"\n验证:")
print(f"交叉熵: {cross_entropy(p, q_good):.4f}")
print(f"熵 + KL: {entropy(p) + kl_divergence(p, q_good):.4f}")
```

### 步骤4：互信息

```python
def mutual_information(joint_probs, marg_x, marg_y):
    """计算互信息 I(X; Y)"""
    mi = 0
    for i, px in enumerate(marg_x):
        for j, py in enumerate(marg_y):
            pxy = joint_probs[i][j]
            if pxy > 0:
                mi += pxy * math.log2(pxy / (px * py))
    return mi

# 示例：相关变量
joint = [
    [0.3, 0.1],  # X=0, Y=0 和 X=0, Y=1
    [0.1, 0.5],  # X=1, Y=0 和 X=1, Y=1
]

marg_x = [sum(row) for row in joint]
marg_y = [sum(row[i] for row in joint) for i in range(2)]

mi = mutual_information(joint, marg_x, marg_y)
print(f"互信息: {mi:.4f} 比特")
```

### 步骤5：困惑度

```python
def perplexity(probs):
    """计算困惑度"""
    ent = entropy(probs)
    return 2 ** ent

# 测试
fair_coin = [0.5, 0.5]
biased_coin = [0.99, 0.01]
uniform_6 = [1/6] * 6

print(f"公平硬币困惑度: {perplexity(fair_coin):.4f}")
print(f"有偏硬币困惑度: {perplexity(biased_coin):.4f}")
print(f"公平骰子困惑度: {perplexity(uniform_6):.4f}")
```

### 步骤6：从零开始的交叉熵损失

```python
def cross_entropy_loss(logits, target):
    """从logits计算交叉熵损失"""
    # 数值稳定的softmax
    max_logit = max(logits)
    exps = [math.exp(z - max_logit) for z in logits]
    sum_exps = sum(exps)
    probs = [e / sum_exps for e in exps]

    # 交叉熵损失
    return -math.log(probs[target])

# 测试
logits = [2.0, 1.0, 0.1]
target = 0
loss = cross_entropy_loss(logits, target)
print(f"交叉熵损失: {loss:.4f}")

# 验证
probs = [math.exp(z - max(logits)) for z in logits]
probs = [p / sum(probs) for p in probs]
print(f"概率: {[f'{p:.4f}' for p in probs]}")
print(f"手动计算: {-math.log(probs[0]):.4f}")
```

### 步骤7：特征重要性排名

```python
import math

def feature_importance_by_mi(X, y):
    """基于互信息的特征重要性"""
    n_samples = len(y)
    n_features = len(X[0])

    # 计算目标熵
    class_counts = {}
    for yi in y:
        class_counts[yi] = class_counts.get(yi, 0) + 1
    target_entropy = entropy([count / n_samples for count in class_counts.values()])

    importances = []

    for j in range(n_features):
        # 计算特征值分布
        feature_vals = [X[i][j] for i in range(n_samples)]
        feature_counts = {}
        for f in feature_vals:
            feature_counts[f] = feature_counts.get(f, 0) + 1

        # 计算条件熵 H(Y|X_j)
        conditional_entropy = 0
        for f, count in feature_counts.items():
            prob_f = count / n_samples
            # 给定特征值下的目标分布
            y_given_f = [y[i] for i in range(n_samples) if X[i][j] == f]
            y_counts = {}
            for yi in y_given_f:
                y_counts[yi] = y_counts.get(yi, 0) + 1
            y_probs = [c / len(y_given_f) for c in y_counts.values()]
            conditional_entropy += prob_f * entropy(y_probs)

        # 互信息 I(Y; X_j) = H(Y) - H(Y|X_j)
        mi = target_entropy - conditional_entropy
        importances.append((j, mi))

    # 按重要性排序
    importances.sort(key=lambda x: x[1], reverse=True)
    return importances

# 示例
X = [
    [1, 0, 1],
    [1, 1, 0],
    [0, 0, 1],
    [0, 1, 0],
]
y = [0, 1, 0, 1]

importances = feature_importance_by_mi(X, y)
print("特征重要性:")
for idx, imp in importances:
    print(f"  特征 {idx}: {imp:.4f} 比特")
```

## 使用它

```python
import numpy as np
from scipy.stats import entropy as scipy_entropy
from sklearn.feature_selection import mutual_info_classif

# 计算熵
p = np.array([0.5, 0.5])
q = np.array([0.9, 0.1])

# scipy熵（自然对数）
H_p = scipy_entropy(p, base=2)
H_q = scipy_entropy(q, base=2)
print(f"熵 P: {H_p:.4f}")
print(f"熵 Q: {H_q:.4f}")

# KL散度
from scipy.special import rel_entr
kl = np.sum(rel_entr(p, q))
print(f"KL散度: {kl:.4f}")

# 互信息
X = np.array([[1, 0], [1, 1], [0, 0], [0, 1]])
y = np.array([0, 1, 0, 1])
mi = mutual_info_classif(X, y, discrete_features=True)
print(f"互信息: {mi}")
```

## 练习

1. 实现霍夫曼编码，计算给定概率分布的最优编码长度
2. 推导并实现Rényi散度，与KL散度比较
3. 计算条件互信息 I(X; Y | Z)，解释其含义
4. 实现变分下界（ELBO），展示其与KL散度的关系

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 信息 | "惊讶" | 事件携带的信息量，-log(p) |
| 熵 | "不确定性" | 平均惊讶，分布不可压缩性的度量 |
| 交叉熵 | "损失函数" | 使用错误分布编码的平均惊讶 |
| KL散度 | "分布距离" | 从Q编码比从P编码多多少惊讶 |
| 互信息 | "相关性" | 知道一个变量告诉你多少关于另一个变量的信息 |
| 困惑度 | "有效词汇大小" | 模型在每一步平均选择的选项数 |
| 霍夫曼编码 | "最优编码" | 高概率符号用短码，低概率符号用长码 |
| 数据处理不等式 | "信息丢失" | 处理不能增加信息 |