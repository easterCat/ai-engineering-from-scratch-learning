# 机器学习统计

> 统计是你知道模型是否真正有效还是只是运气好的方式。

**类型：** Build
**语言：** Python
**前置要求：** 阶段1，课程06（概率与分布）、07（贝叶斯定理）
**时间：** ~120分钟

## 学习目标

- 从零开始计算描述性统计、皮尔逊/斯皮尔曼相关性和协方差矩阵
- 执行假设检验（t检验、卡方检验）并正确解释p值和置信区间
- 使用自助法重采样为任何指标构建置信区间，无需分布假设
- 使用效应量度量区分统计显著性和实际显著性

## 问题

你训练了两个模型。模型A在测试集上得分0.87。模型B得分0.89。你部署了模型B。三周后，生产指标比之前更差。发生了什么？

模型B实际上并没有优于模型A。0.02的差异是噪声。你的测试集太小，或方差太大，或两者兼有。你发布了伪装成改进的随机性。

这种情况经常发生。Kaggle排行榜震动。无法复现的论文。基于几百个样本宣布获胜者的A/B测试。根本原因总是一样的：有人跳过了统计。

统计为你提供了区分信号和噪声的工具。它告诉你何时差异是真实的，你应该有多大的信心，以及在信任结果之前需要多少数据。每个机器学习管道、每个模型比较、每个实验都需要统计。没有它，你就是在猜测。

## 概念

### 描述性统计：总结你的数据

在建模之前，你需要知道数据是什么样子。描述性统计将数据集压缩为几个数字，捕获其形状。

**集中趋势度量**回答"中间在哪里？"

```
均值：  所有值的总和 / 计数
        mu = (1/n) * sum(x_i)

中位数：排序后的中间值
        对异常值稳健。如果你有[1, 2, 3, 4, 1000]，均值是202
        但中位数是3。

众数：  最频繁的值
        对分类数据有用。对于连续数据，很少提供信息。
```

均值是平衡点。中位数是中点。当它们发散时，你的分布是偏斜的。收入分布的均值 >> 中位数（来自亿万富翁的右偏）。训练期间的损失分布通常均值 << 中位数（来自简单样本的左偏）。

**离散度度量**回答"数据有多分散？"

```
方差：   与均值的平均平方偏差
            sigma^2 = (1/n) * sum((x_i - mu)^2)

标准差：  方差的平方根
                      sigma = sqrt(sigma^2)
                      与数据单位相同，因此更具可解释性。

范围：      max - min
            对异常值敏感。单独几乎从不有用。

IQR：        Q3 - Q1（四分位距）
            中间50%数据的范围。
            对异常值稳健。用于箱线图和异常值检测。
```

**百分位数**将排序数据分成100个相等的部分。第25百分位数（Q1）意味着25%的值低于此点。第50百分位数是中位数。第75百分位数是Q3。

```
对于延迟监控：
  P50 = 中位数延迟        （典型用户体验）
  P95 = 第95百分位数       （糟糕但不是最坏情况）
  P99 = 第99百分位数       （尾部延迟，通常是中位数的10倍）
```

在机器学习中，你关心推理延迟、预测置信度分布和理解误差分布的百分位数。具有低平均误差但糟糕P99误差的模型对于安全关键应用可能没用。

**样本与总体统计。** 从样本计算方差时，除以(n-1)而不是n。这是贝塞尔校正。它补偿了你的样本均值不是真实总体均值的事实。分母为n时，你系统地低估了真实方差。分母为(n-1)时，估计是无偏的。

```
总体方差：sigma^2 = (1/N) * sum((x_i - mu)^2)
样本方差：s^2 = (1/(n-1)) * sum((x_i - x_bar)^2)
```

在实践中：如果n很大（几千个样本），差异可以忽略不计。如果n很小（几十个样本），这很重要。

### 相关性：变量如何一起移动

相关性衡量两个变量之间线性关系的强度和方向。

**皮尔逊相关系数**衡量线性关联：

```
r = sum((x_i - x_bar)(y_i - y_bar)) / (n * s_x * s_y)

r = +1:  完美正线性关系
r = -1:  完美负线性关系
r =  0:  没有线性关系（但可能有非线性关系！）

范围：[-1, 1]
```

**斯皮尔曼相关系数**衡量单调关系（基于秩）：

```
r_s = 1 - (6 * sum(d_i^2)) / (n * (n^2 - 1))

其中 d_i 是秩差。

对异常值更稳健。捕获非线性单调关系。
```

### 协方差矩阵

协方差矩阵捕获多个变量之间的关系。

```
Cov(X, Y) = E[(X - mu_X)(Y - mu_Y)]

协方差矩阵：
| Var(X)    Cov(X,Y) |
| Cov(Y,X)  Var(Y)   |

对角线：方差
非对角线：协方差
```

**标准化（相关矩阵）：**

```
Corr(X, Y) = Cov(X, Y) / (std(X) * std(Y))

相关矩阵：对角线为1的协方差矩阵
```

### 假设检验

假设检验评估数据是否支持关于总体的声明。

**零假设（H0）：** 默认假设（例如，"没有差异"）
**备择假设（H1）：** 你想要证明的假设（例如，"有差异"）

**p值：** 在零假设为真的情况下，观察到至少与样本一样极端的概率。

```
p值小（< 0.05）：拒绝零假设（结果显著）
p值大（>= 0.05）：无法拒绝零假设（结果不显著）
```

**常见错误：** p值不是零假设为真的概率。它是数据在零假设下的概率。

### t检验

比较两个组的均值。

```
独立样本t检验：
t = (x_bar_1 - x_bar_2) / sqrt(s_1^2/n_1 + s_2^2/n_2)

自由度：df = n_1 + n_2 - 2

配对t检验：
d = x_1 - x_2
t = d_bar / (s_d / sqrt(n))
```

**解释：**
- t大（绝对值）：组间差异大
- p小（< 0.05）：差异显著

### 卡方检验

检验分类变量之间的独立性。

```
卡方 = sum((观察 - 期望)^2 / 期望)

自由度：df = (行数 - 1) * (列数 - 1)
```

### 置信区间

置信区间给出参数的可能范围。

```
均值的95%置信区间：
x_bar ± t_(α/2, df) * s / sqrt(n)

其中 t_(α/2, df) 是t分布的临界值
```

**解释：** 如果你重复实验许多次，95%的置信区间将包含真实均值。

### 效应量

效应量衡量差异的大小，而不只是是否显著。

**Cohen's d：**

```
d = (x_bar_1 - x_bar_2) / s_pooled

小效应：d ≈ 0.2
中效应：d ≈ 0.5
大效应：d ≈ 0.8
```

**相关系数r：**

```
小效应：r ≈ 0.1
中效应：r ≈ 0.3
大效应：r ≈ 0.5
```

### 自助法

自助法通过重采样构建置信区间，无需分布假设。

```
算法：
1. 从原始数据中有放回地采样n个点
2. 计算统计量
3. 重复B次（例如，B=1000）
4. 使用统计量的B个值的百分位数构建置信区间
```

## 构建它

### 步骤1：从零开始的描述性统计

```python
import math

def mean(x):
    """计算均值"""
    return sum(x) / len(x)

def median(x):
    """计算中位数"""
    sorted_x = sorted(x)
    n = len(sorted_x)
    if n % 2 == 0:
        return (sorted_x[n//2 - 1] + sorted_x[n//2]) / 2
    else:
        return sorted_x[n//2]

def variance(x, ddof=1):
    """计算方差"""
    mu = mean(x)
    return sum((xi - mu) ** 2 for xi in x) / (len(x) - ddof)

def std(x, ddof=1):
    """计算标准差"""
    return math.sqrt(variance(x, ddof))

def percentile(x, p):
    """计算百分位数"""
    sorted_x = sorted(x)
    n = len(sorted_x)
    k = (p / 100) * (n - 1)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_x[int(k)]
    return sorted_x[f] * (c - k) + sorted_x[c] * (k - f)

# 测试
data = [1, 2, 3, 4, 5, 1000]
print(f"均值: {mean(data)}")
print(f"中位数: {median(data)}")
print(f"方差: {variance(data):.2f}")
print(f"标准差: {std(data):.2f}")
print(f"P50: {percentile(data, 50)}")
print(f"P95: {percentile(data, 95)}")
```

### 步骤2：相关性

```python
import math

def pearson_correlation(x, y):
    """计算皮尔逊相关系数"""
    n = len(x)
    mean_x = mean(x)
    mean_y = mean(y)

    cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y)) / n
    std_x = std(x, ddof=0)
    std_y = std(y, ddof=0)

    return cov / (std_x * std_y) if std_x * std_y != 0 else 0

def spearman_correlation(x, y):
    """计算斯皮尔曼相关系数"""
    def rank(data):
        sorted_indices = sorted(range(len(data)), key=lambda i: data[i])
        ranks = [0] * len(data)
        for rank, idx in enumerate(sorted_indices, 1):
            ranks[idx] = rank
        return ranks

    rank_x = rank(x)
    rank_y = rank(y)

    n = len(x)
    d_sq = sum((rx - ry) ** 2 for rx, ry in zip(rank_x, rank_y))
    return 1 - (6 * d_sq) / (n * (n ** 2 - 1))

# 测试
x = [1, 2, 3, 4, 5]
y = [2, 4, 5, 4, 5]
print(f"皮尔逊相关: {pearson_correlation(x, y):.4f}")
print(f"斯皮尔曼相关: {spearman_correlation(x, y):.4f}")
```

### 步骤3：假设检验

```python
import math

def t_test_independent(x, y):
    """独立样本t检验"""
    n1, n2 = len(x), len(y)
    mean1, mean2 = mean(x), mean(y)
    var1, var2 = variance(x), variance(y)

    # 合并标准差
    pooled_std = math.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    # t统计量
    t_stat = (mean1 - mean2) / (pooled_std * math.sqrt(1/n1 + 1/n2))

    # 自由度
    df = n1 + n2 - 2

    # 近似p值（双尾）
    # 使用t分布的近似
    p_value = 2 * (1 - t_cdf(abs(t_stat), df))

    return t_stat, p_value, df

def t_cdf(t, df):
    """t分布CDF的近似"""
    # 简单的近似，实际中使用scipy
    x = df / (df + t ** 2)
    # 使用Beta不完全函数的近似
    return 1 - 0.5 * x ** (df / 2)

# 测试
import random
random.seed(42)
x = [random.gauss(0, 1) for _ in range(30)]
y = [random.gauss(0.5, 1) for _ in range(30)]

t_stat, p_value, df = t_test_independent(x, y)
print(f"t统计量: {t_stat:.4f}")
print(f"p值: {p_value:.4f}")
print(f"自由度: {df}")
print(f"显著性 (α=0.05): {'是' if p_value < 0.05 else '否'}")
```

### 步骤4：自助法置信区间

```python
import random

def bootstrap_confidence_interval(data, stat_func, n_bootstrap=1000, ci=0.95):
    """自助法置信区间"""
    n = len(data)
    stats = []

    for _ in range(n_bootstrap):
        # 重采样
        sample = [random.choice(data) for _ in range(n)]
        stats.append(stat_func(sample))

    # 排序并取百分位数
    stats.sort()
    lower_idx = int((1 - ci) / 2 * n_bootstrap)
    upper_idx = int((1 + ci) / 2 * n_bootstrap)

    return stats[lower_idx], stats[upper_idx]

# 测试
data = [random.gauss(10, 2) for _ in range(100)]
mean_ci = bootstrap_confidence_interval(data, mean)
print(f"均值的95%置信区间: ({mean_ci[0]:.4f}, {mean_ci[1]:.4f})")
print(f"样本均值: {mean(data):.4f}")
```

## 使用它

```python
import numpy as np
from scipy import stats

# 描述性统计
data = np.random.normal(0, 1, 1000)
print(f"均值: {np.mean(data):.4f}")
print(f"标准差: {np.std(data, ddof=1):.4f}")
print(f"中位数: {np.median(data):.4f}")

# 相关性
x = np.random.randn(100)
y = 0.5 * x + np.random.randn(100) * 0.5
print(f"皮尔逊相关: {np.corrcoef(x, y)[0, 1]:.4f}")

# t检验
x = np.random.normal(0, 1, 50)
y = np.random.normal(0.5, 1, 50)
t_stat, p_val = stats.ttest_ind(x, y)
print(f"t检验: t={t_stat:.4f}, p={p_val:.4f}")

# 置信区间
mean_ci = stats.t.interval(0.95, len(data)-1, loc=np.mean(data), scale=stats.sem(data))
print(f"均值的95%置信区间: ({mean_ci[0]:.4f}, {mean_ci[1]:.4f})")
```

## 练习

1. 实现卡方独立性检验
2. 使用自助法为中位数构建置信区间
3. 实现Bonferroni校正进行多重比较
4. 计算并解释Cohen's d效应量

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 均值 | "平均值" | 所有值的总和除以计数 |
| 中位数 | "中间值" | 排序数据的中间值 |
| 标准差 | "离散度" | 值偏离均值的平均量 |
| 相关性 | "关系强度" | 两个变量如何一起移动 |
| p值 | "显著性" | 在零假设下观察到数据的概率 |
| 置信区间 | "不确定性范围" | 参数的可能范围 |
| 效应量 | "差异大小" | 差异的实际大小，而不只是是否显著 |
| 自助法 | "重采样" | 通过重采样估计统计量的分布 |
| 假设检验 | "统计检验" | 评估数据是否支持关于总体的声明 |
| 显著性水平 | "阈值" | 拒绝零假设的p值阈值（通常0.05） |