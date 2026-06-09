# 贝叶斯定理

> 概率是关于你期望的。贝叶斯定理是关于你学到的。

**类型：** Build
**语言：** Python
**前置要求：** 阶段1，课程06（概率基础）
**时间：** ~75分钟

## 学习目标

- 应用贝叶斯定理从先验、似然和证据计算后验概率
- 从零开始构建朴素贝叶斯文本分类器，包含拉普拉斯平滑和对数空间计算
- 比较MLE和MAP估计，并解释MAP如何对应L2正则化
- 使用Beta-二项共轭先验实现序贯贝叶斯更新进行A/B测试

## 问题

一种医学测试准确率为99%。你测试呈阳性。你实际患病的机会是多少？

大多数人说是99%。真实答案取决于疾病的罕见程度。如果每10,000人中有1人患病，阳性结果只给你大约1%的患病机会。其他99%的阳性结果是健康人的假警报。

这不是一个陷阱问题。这是贝叶斯定理。每个垃圾邮件过滤器、每个医疗诊断、每个量化不确定性的机器学习模型都使用这种完全相同的推理。你从一个信念开始。你看到证据。你更新。

如果你在不理解这一点的情况下构建机器学习系统，你将误解模型输出，设置错误的阈值，并发布过于自信的预测。

## 概念

### 从联合概率到贝叶斯

你从课程06已经知道条件概率是：

```
P(A|B) = P(A且B) / P(B)
```

对称地：

```
P(B|A) = P(A且B) / P(A)
```

两个表达式共享相同的分子：P(A且B)。将它们相等并重新排列：

```
P(A且B) = P(A|B) * P(B) = P(B|A) * P(A)

因此：

P(A|B) = P(B|A) * P(A) / P(B)
```

这就是贝叶斯定理。四个量，一个方程。

### 四个部分

| 部分 | 名称 | 含义 |
|------|------|---------------|
| P(A\|B) | 后验 | 在看到证据B后你对A的更新信念 |
| P(B\|A) | 似然 | 如果A为真，证据B的概率 |
| P(A) | 先验 | 在看到任何证据之前你对A的信念 |
| P(B) | 证据 | 在所有可能性下看到B的总概率 |

证据项P(B)充当归一化器。你可以使用全概率公式展开它：

```
P(B) = P(B|A) * P(A) + P(B|非A) * P(非A)
```

### 医学测试示例

一种疾病影响每10,000人中的1人。测试准确率为99%（捕获99%的病人，1%的时间给出假阳性）。

```
P(患病)          = 0.0001     (先验：疾病罕见)
P(阳性|患病) = 0.99       (似然：测试捕获它)
P(阳性|健康) = 0.01    (假阳性率)

P(阳性) = P(阳性|患病) * P(患病) + P(阳性|健康) * P(健康)
        = 0.99 * 0.0001 + 0.01 * 0.9999
        = 0.000099 + 0.009999
        = 0.010098

P(患病|阳性) = P(阳性|患病) * P(患病) / P(阳性)
             = 0.99 * 0.0001 / 0.010098
             = 0.0098
             = 0.98%
```

不到1%。先验占主导地位。当疾病罕见时，即使准确的测试也会产生大多数假阳性。这就是为什么医生会要求确认测试。

### 垃圾邮件过滤器示例

你收到一封包含"lottery"一词的电子邮件。它是垃圾邮件吗？

```
P(垃圾邮件)                = 0.3      (30%的电子邮件是垃圾邮件)
P("lottery"|垃圾邮件)      = 0.05     (5%的垃圾邮件包含"lottery")
P("lottery"|非垃圾邮件)  = 0.001    (0.1%的合法电子邮件包含"lottery")

P(垃圾邮件|"lottery") = P("lottery"|垃圾邮件) * P(垃圾邮件) / P("lottery")

P("lottery") = 0.05 * 0.3 + 0.001 * 0.7 = 0.015 + 0.0007 = 0.0157

P(垃圾邮件|"lottery") = 0.05 * 0.3 / 0.0157 = 0.955
```

95.5%是垃圾邮件。这个词强烈指示垃圾邮件，但先验（30%是垃圾邮件）也有影响。

### 最大似然估计（MLE）

找到使观测数据概率最大的参数。

```
MLE: θ_MLE = argmax P(data | θ)

对于伯努利试验（抛硬币）:
P(data | p) = p^k * (1-p)^(n-k)

其中 k = 正面次数, n = 总次数

导数设为0:
d/dp [p^k * (1-p)^(n-k)] = 0
k*p^(k-1)*(1-p)^(n-k) - (n-k)*p^k*(1-p)^(n-k-1) = 0
p = k/n

所以 p_MLE = 正面次数 / 总次数
```

### 最大后验估计（MAP）

找到给定数据下最可能的参数，包括先验。

```
MAP: θ_MAP = argmax P(θ | data) = argmax P(data | θ) * P(θ)

对于伯努利试验，使用Beta先验:
P(p) = p^(α-1) * (1-p)^(β-1) / B(α,β)

后验:
P(p | data) ∝ p^(k+α-1) * (1-p)^(n-k+β-1)

MAP估计:
p_MAP = (k + α - 1) / (n + α + β - 2)
```

**与正则化的联系：** MAP对应正则化。

```
对于高斯先验（均值为0）:
log P(θ|data) = log P(data|θ) + log P(θ)
             = log P(data|θ) - λ||θ||²

这等价于:
最小化 损失 + λ||θ||²

这就是L2正则化（权重衰减）！
```

### 朴素贝叶斯分类器

假设特征条件独立。

```
P(y | x1, ..., xn) ∝ P(y) * Π P(xi | y)

对于文本分类:
P(垃圾邮件 | 单词) ∝ P(垃圾邮件) * Π P(单词_i | 垃圾邮件)

使用对数避免下溢:
log P(垃圾邮件 | 单词) = log P(垃圾邮件) + Σ log P(单词_i | 垃圾邮件)
```

**拉普拉斯平滑：** 防止零概率。

```
P(单词 | 类别) = (count(单词, 类别) + 1) / (count(类别) + |词汇表|)
```

### Beta-二项共轭先验

对于二项分布，Beta先验给出Beta后验。

```
先验: p ~ Beta(α, β)
似然: k ~ Binomial(n, p)
后验: p | k ~ Beta(α + k, β + n - k)

均值: E[p] = α / (α + β)
众数: (α - 1) / (α + β - 2) 如果 α, β > 1
```

**序贯更新：** 后验成为新的先验。

```
初始: Beta(1, 1) (均匀)
观察1次成功: Beta(2, 1)
观察1次失败: Beta(2, 2)
观察10次成功: Beta(12, 2)
...
```

## 构建它

### 步骤1：从零开始的贝叶斯定理

```python
def bayes_theorem(p_a, p_b_given_a, p_b_given_not_a):
    """计算P(A|B)"""
    p_not_a = 1 - p_a
    p_b = p_b_given_a * p_a + p_b_given_not_a * p_not_a
    return (p_b_given_a * p_a) / p_b

# 医学测试示例
p_sick = 0.0001
p_positive_given_sick = 0.99
p_positive_given_healthy = 0.01

p_sick_given_positive = bayes_theorem(
    p_sick, p_positive_given_sick, p_positive_given_healthy
)
print(f"P(sick|positive) = {p_sick_given_positive:.4f} = {p_sick_given_positive*100:.2f}%")
```

### 步骤2：从零开始的朴素贝叶斯

```python
import math
from collections import defaultdict

class NaiveBayesClassifier:
    def __init__(self, alpha=1.0):
        self.alpha = alpha  # 拉普拉斯平滑参数
        self.class_counts = defaultdict(int)
        self.feature_counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        self.total_count = 0
        self.classes = set()
        self.vocabularies = defaultdict(set)

    def fit(self, X, y):
        """训练朴素贝叶斯分类器"""
        for features, label in zip(X, y):
            self.class_counts[label] += 1
            self.total_count += 1
            self.classes.add(label)

            for i, feature in enumerate(features):
                self.feature_counts[label][i][feature] += 1
                self.vocabularies[i].add(feature)

    def _log_prob(self, feature, label, feature_index):
        """计算对数概率P(feature | label)"""
        count = self.feature_counts[label][feature_index][feature]
        total = self.class_counts[label]
        vocab_size = len(self.vocabularies[feature_index])

        # 拉普拉斯平滑
        return math.log((count + self.alpha) / (total + self.alpha * vocab_size))

    def _log_prior(self, label):
        """计算对数先验P(label)"""
        return math.log(self.class_counts[label] / self.total_count)

    def predict(self, X):
        """预测类别"""
        predictions = []
        for features in X:
            log_probs = {}
            for label in self.classes:
                log_prob = self._log_prior(label)
                for i, feature in enumerate(features):
                    log_prob += self._log_prob(feature, label, i)
                log_probs[label] = log_prob
            predictions.append(max(log_probs, key=log_probs.get))
        return predictions

# 测试
X = [
    ["buy", "now", "discount"],
    ["meeting", "tomorrow", "office"],
    ["buy", "cheap", "now"],
    ["meeting", "schedule", "office"],
]
y = ["spam", "not_spam", "spam", "not_spam"]

classifier = NaiveBayesClassifier()
classifier.fit(X, y)

test = [["buy", "cheap", "meeting"]]
prediction = classifier.predict(test)
print(f"Prediction: {prediction[0]}")
```

### 步骤3：MLE与MAP

```python
def mle_bernoulli(successes, trials):
    """伯努利分布的MLE"""
    return successes / trials

def map_bernoulli(successes, trials, alpha=1, beta=1):
    """伯努利分布的MAP（Beta先验）"""
    return (successes + alpha - 1) / (trials + alpha + beta - 2)

# 比较
successes = 8
trials = 10

mle = mle_bernoulli(successes, trials)
map_estimate = map_bernoulli(successes, trials)

print(f"MLE: p = {mle}")
print(f"MAP (Beta(1,1)): p = {map_estimate}")

# 不同先验的影响
for alpha, beta in [(1, 1), (2, 2), (5, 1)]:
    map_est = map_bernoulli(successes, trials, alpha, beta)
    prior_mean = alpha / (alpha + beta)
    print(f"MAP (Beta({alpha},{beta})): p = {map_est:.4f}, 先验均值 = {prior_mean:.4f}")
```

### 步骤4：Beta-二项共轭

```python
import math

def beta_pdf(x, alpha, beta):
    """Beta分布PDF"""
    def beta_func(a, b):
        return math.gamma(a) * math.gamma(b) / math.gamma(a + b)

    if x < 0 or x > 1:
        return 0
    return (x ** (alpha - 1) * (1 - x) ** (beta - 1)) / beta_func(alpha, beta)

def beta_posterior(alpha prior, beta_prior, successes, failures):
    """Beta后验参数"""
    return alpha_prior + successes, beta_prior + failures

# 示例：硬币偏差
alpha_prior, beta_prior = 1, 1  # 均匀先验
successes, failures = 7, 3

alpha_post, beta_post = beta_posterior(alpha_prior, beta_prior, successes, failures)

print(f"先验: Beta({alpha_prior}, {beta_prior})")
print(f"数据: {successes}次成功, {failure}次失败")
print(f"后验: Beta({alpha_post}, {beta_post})")
print(f"后验均值: {alpha_post / (alpha_post + beta_post):.4f}")

# 序贯更新
print("\n序贯更新:")
alpha, beta = 1, 1
data = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]  # 1=成功, 0=失败
for i, x in enumerate(data):
    if x == 1:
        alpha += 1
    else:
        beta += 1
    mean = alpha / (alpha + beta)
    print(f"观察 {i+1}: 数据={x}, 后验均值={mean:.4f}")
```

### 步骤5：A/B测试

```python
def ab_test_alpha_beta(conversions_a, trials_a, conversions_b, trials_b,
                       alpha_prior=1, beta_prior=1):
    """使用Beta-二项共轭进行A/B测试"""
    # 后验参数
    alpha_a = alpha_prior + conversions_a
    beta_a = beta_prior + trials_a - conversions_a
    alpha_b = alpha_prior + conversions_b
    beta_b = beta_prior + trials_b - conversions_b

    # 通过采样估计P(B > A)
    n_samples = 100000
    import random
    b_better_count = 0

    for _ in range(n_samples):
        sample_a = random.betavariate(alpha_a, beta_a)
        sample_b = random.betavariate(alpha_b, beta_b)
        if sample_b > sample_a:
            b_better_count += 1

    prob_b_better = b_better_count / n_samples

    return {
        'alpha_a': alpha_a, 'beta_a': beta_a,
        'alpha_b': alpha_b, 'beta_b': beta_b,
        'prob_b_better': prob_b_better,
        'mean_a': alpha_a / (alpha_a + beta_a),
        'mean_b': alpha_b / (alpha_b + beta_b)
    }

# 示例：网页测试
results = ab_test_alpha_beta(
    conversions_a=120, trials_a=1000,
    conversions_b=150, trials_b=1000
)

print(f"版本A: 转化率 = {results['mean_a']:.4f}")
print(f"版本B: 转化率 = {results['mean_b']:.4f}")
print(f"P(B > A) = {results['prob_b_better']:.4f}")
```

## 使用它

```python
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.feature_extraction.text import CountVectorizer

# 文本分类
texts = ["buy now discount", "meeting tomorrow office", "buy cheap now"]
labels = [1, 0, 1]  # 1=垃圾邮件, 0=非垃圾邮件

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

clf = MultinomialNB(alpha=1.0)
clf.fit(X, labels)

test = ["buy cheap meeting"]
X_test = vectorizer.transform(test)
prediction = clf.predict(X_test)
print(f"Prediction: {'spam' if prediction[0] == 1 else 'not spam'}")
```

## 练习

1. 实现拉普拉斯平滑的朴素贝叶斯分类器，在新闻文章分类上测试
2. 推导并实现高斯朴素贝叶斯，处理连续特征
3. 实现贝叶斯线性回归，与普通最小二乘比较
4. 使用Beta-二项模型构建一个简单的A/B测试工具

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 贝叶斯定理 | "更新信念" | P(A|B) = P(B|A) * P(A) / P(B) |
| 后验 | "更新后的信念" | 在看到证据后对参数的信念 |
| 似然 | "证据强度" | 如果假设为真，观测到证据的概率 |
| 先验 | "初始信念" | 在看到任何数据之前对参数的信念 |
| 证据 | "归一化" | 在所有可能性下观测到数据的总概率 |
| MLE | "最佳拟合" | 使观测数据概率最大的参数 |
| MAP | "正则化拟合" | 给定先验和数据下最可能的参数 |
| 朴素贝叶斯 | "独立假设" | 假设特征条件独立的贝叶斯分类器 |
| 共轭先验 | "数学便利" | 后验与先验具有相同分布的先验 |
| 拉普拉斯平滑 | "避免零概率" | 通过加1防止零概率的平滑技术 |