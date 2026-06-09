# 范数与距离

> 你的距离函数定义了"相似"意味着什么。选择错误，下游的一切都会破坏。

**类型：** Build
**语言：** Python
**前置要求：** 阶段1，课程01（线性代数直觉）、02（向量、矩阵与操作）
**时间：** ~90分钟

## 学习目标

- 从零开始实现L1、L2、余弦、马氏、Jaccard和编辑距离函数
- 为给定ML任务选择适当的距离度量，并解释为什么替代方案失败
- 将L1和L2范数与LASSO和Ridge正则化及其几何约束区域联系起来
- 演示相同数据集在不同度量下如何产生不同的最近邻

## 问题

你有两个向量。可能是词嵌入。可能是用户配置文件。可能是像素数组。你需要知道：它们有多接近？

答案完全取决于你选择哪个距离函数。两个数据点在一个度量下可能是最近邻，在另一个度量下可能相距甚远。你的KNN分类器、推荐引擎、向量数据库、聚类算法、损失函数——都依赖于这个选择。选择错误，你的模型就会为错误的事情优化。

没有普遍最佳的距离。L2适用于空间数据。余弦相似度在NLP中占主导地位。Jaccard处理集合。编辑距离处理字符串。马氏考虑相关性。Wasserstein移动概率质量。每一个都对"相似"意味着什么编码了不同的假设。

本课程从零开始构建每个主要距离函数，告诉你何时每个是正确的工具，并演示相同数据如何根据你使用的度量产生完全不同的最近邻。

## 概念

### 范数：衡量向量大小

范数衡量向量的"大小"。两个向量之间的每个距离函数都可以写成它们差的范数：d(a, b) = ||a - b||。所以理解范数就是理解距离。

### L1范数（曼哈顿距离）

L1范数对所有分量的绝对值求和。

```
||x||_1 = |x_1| + |x_2| + ... + |x_n|
```

它被称为曼哈顿距离，因为它衡量你在城市网格上走多远，你只能沿轴移动。没有对角线。

```
点 A = (1, 1)
点 B = (4, 5)

L1距离 = |4-1| + |5-1| = 3 + 4 = 7

在网格上，你向东走3个街区，向北走4个街区。
```

何时使用L1：
- 高维稀疏数据（文本特征、one-hot编码）
- 当你想要对异常值稳健时（单个巨大差异不会占主导）
- 特征选择问题（L1正则化促进稀疏性）

与L1正则化（Lasso）的联系：将||w||_1添加到损失函数会惩罚绝对权重值的总和。这将小权重推到正好零，执行自动特征选择。L1惩罚在权重空间中创建菱形约束区域，菱形的角位于某些权重为零的轴上。

与损失函数的联系：平均绝对误差（MAE）是预测和目标之间的平均L1距离。它对所有误差线性惩罚，使其比MSE对异常值更稳健。

### L2范数（欧几里得距离）

L2范数是直线距离。分量平方和的平方根。

```
||x||_2 = sqrt(x_1^2 + x_2^2 + ... + x_n^2)
```

这是你在几何课上学到的距离。n维中的勾股定理。

```
点 A = (1, 1)
点 B = (4, 5)

L2距离 = sqrt((4-1)^2 + (5-1)^2) = sqrt(9 + 16) = sqrt(25) = 5.0

直线，对角穿过网格。
```

何时使用L2：
- 低到中维连续数据
- 当特征尺度可比时
- 物理距离（空间数据、传感器读数）
- 像素级别的图像相似性

与L2正则化（Ridge）的联系：将||w||_2^2添加到损失函数会惩罚大权重。与L1不同，它不会将权重推到零。它按比例将所有权重向零收缩。L2惩罚创建圆形约束区域，所以轴上没有角。权重变小但很少正好为零。

与损失函数的联系：均方误差（MSE）是L2距离平方的平均值。平方比小误差更重地惩罚大误差。

```
MAE（L1损失）：  |y - y_hat|         线性惩罚。对异常值稳健。
MSE（L2损失）：  (y - y_hat)^2       二次惩罚。对异常值敏感。
```

### Lp范数：一般族

L1和L2是Lp范数的特例：

```
||x||_p = (|x_1|^p + |x_2|^p + ... + |x_n|^p)^(1/p)

p=1: L1范数（曼哈顿距离）
p=2: L2范数（欧几里得距离）
p→∞: L∞范数（切比雪夫距离）
```

### 余弦相似度

余弦相似度衡量向量之间的角度，而不是大小。

```
cosine_similarity(a, b) = (a · b) / (||a|| * ||b||)

范围: [-1, 1]
1: 相同方向（最相似）
0: 正交（不相关）
-1: 相反方向（最不相似）
```

何时使用余弦相似度：
- 文本相似性（词嵌入、文档嵌入）
- 当大小不重要时（你关心方向）
- 高维稀疏数据

**为什么在NLP中占主导地位：** 词嵌入的大小可能因文档长度而异，但方向捕获语义。"国王"和"王后"具有相似的方向，无论它们的嵌入大小如何。

### 马氏距离

马氏距离考虑特征之间的相关性。

```
马氏距离(a, b) = sqrt((a - b)^T * S^(-1) * (a - b))

其中 S 是协方差矩阵。
```

何时使用马氏距离：
- 特征相关时（例如，身高和体重）
- 需要考虑数据分布时
- 异常值检测

**与欧几里得的区别：** 欧几里得假设特征独立且方差相同。马氏通过协方差矩阵的逆进行归一化。

### Jaccard距离

Jaccard距离衡量集合之间的差异。

```
Jaccard距离 = 1 - |A ∩ B| / |A ∪ B|

范围: [0, 1]
0: 相同集合
1: 不相交集合
```

何时使用Jaccard距离：
- 二元特征（存在/不存在）
- 集合相似性（标签、类别）
- 文档相似性（词袋）

### 编辑距离（Levenshtein距离）

编辑距离衡量将一个字符串转换为另一个所需的最少编辑操作数。

```
操作：插入、删除、替换

示例：
"kitten" → "sitting"
k→s (替换)
e→i (替换)
添加g (插入)
距离 = 3
```

何时使用编辑距离：
- 字符串相似性（拼写纠正、DNA序列）
- 当操作有不同成本时（加权编辑距离）

### Wasserstein距离（推土机距离）

Wasserstein距离衡量将一个分布转换为另一个所需的最小"工作量"。

```
Wasserstein距离 = 移动概率质量的最小成本

对于1D分布：
W(P, Q) = ∫|F_P(x) - F_Q(x)| dx

其中 F 是累积分布函数。
```

何时使用Wasserstein距离：
- 比较概率分布
- 图像生成（WGAN）
- 当分布不重叠时（KL散度发散）

## 构建它

### 步骤1：从零开始的距离函数

```python
import numpy as np
import math

def l1_distance(a, b):
    """L1距离（曼哈顿距离）"""
    return sum(abs(x - y) for x, y in zip(a, b))

def l2_distance(a, b):
    """L2距离（欧几里得距离）"""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def cosine_similarity(a, b):
    """余弦相似度"""
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x ** 2 for x in a))
    norm_b = math.sqrt(sum(x ** 2 for x in b))
    return dot_product / (norm_a * norm_b)

def cosine_distance(a, b):
    """余弦距离"""
    return 1 - cosine_similarity(a, b)

# 测试
a = [1, 2, 3]
b = [4, 5, 6]

print(f"L1距离: {l1_distance(a, b)}")
print(f"L2距离: {l2_distance(a, b):.4f}")
print(f"余弦相似度: {cosine_similarity(a, b):.4f}")
print(f"余弦距离: {cosine_distance(a, b):.4f}")
```

### 步骤2：Jaccard和编辑距离

```python
def jaccard_distance(set1, set2):
    """Jaccard距离"""
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return 1 - intersection / union if union > 0 else 1

def edit_distance(s1, s2):
    """编辑距离（Levenshtein距离）"""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i-1] == s2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = min(dp[i-1][j],      # 删除
                              dp[i][j-1],      # 插入
                              dp[i-1][j-1]) + 1  # 替换

    return dp[m][n]

# 测试
set1 = {1, 2, 3, 4}
set2 = {3, 4, 5, 6}
print(f"Jaccard距离: {jaccard_distance(set1, set2):.4f}")

s1 = "kitten"
s2 = "sitting"
print(f"编辑距离: {edit_distance(s1, s2)}")
```

### 步骤3：马氏距离

```python
import numpy as np

def mahalanobis_distance(a, b, cov_inv):
    """马氏距离"""
    a = np.array(a)
    b = np.array(b)
    diff = a - b
    return math.sqrt(diff.T @ cov_inv @ diff)

def compute_mahalanobis(X):
    """计算马氏距离（假设均值为0）"""
    cov = np.cov(X.T)
    cov_inv = np.linalg.pinv(cov)  # 伪逆处理奇异协方差
    return cov_inv

# 测试
np.random.seed(42)
# 创建相关数据
X = np.random.randn(100, 2)
X[:, 1] = X[:, 0] * 0.5 + X[:, 1] * 0.8  # 添加相关性

# 计算协方差逆
cov_inv = compute_mahalanobis(X)

# 计算距离
a = X[0]
b = X[1]
print(f"马氏距离: {mahalanobis_distance(a, b, cov_inv):.4f}")

# 与欧几里得比较
print(f"欧几里得距离: {np.linalg.norm(a - b):.4f}")
```

### 步骤4：Wasserstein距离（1D）

```python
import numpy as np

def wasserstein_distance_1d(P, Q):
    """1D Wasserstein距离"""
    # 排序
    P_sorted = np.sort(P)
    Q_sorted = np.sort(Q)

    # 确保相同长度
    if len(P_sorted) != len(Q_sorted):
        # 插值到相同长度
        n = max(len(P_sorted), len(Q_sorted))
        P_sorted = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(P_sorted)), P_sorted)
        Q_sorted = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(Q_sorted)), Q_sorted)

    return np.mean(np.abs(P_sorted - Q_sorted))

# 测试
P = np.array([1, 2, 3, 4, 5])
Q = np.array([2, 3, 4, 5, 6])
print(f"Wasserstein距离: {wasserstein_distance_1d(P, Q):.4f}")

# 正态分布
P_normal = np.random.normal(0, 1, 1000)
Q_normal = np.random.normal(0.5, 1, 1000)
print(f"正态分布Wasserstein距离: {wasserstein_distance_1d(P_normal, Q_normal):.4f}")
```

### 步骤5：距离函数比较

```python
import numpy as np

def compare_distances():
    """比较不同距离函数"""
    np.random.seed(42)

    # 创建数据点
    a = np.array([1, 2, 3])
    b = np.array([4, 5, 6])
    c = np.array([1, 2, 4])  # 与a相似

    print("比较距离函数:")
    print(f"  a = {a}")
    print(f"  b = {b}")
    print(f"  c = {c}")

    # L1距离
    print(f"\nL1距离:")
    print(f"  d(a,b) = {l1_distance(a, b)}")
    print(f"  d(a,c) = {l1_distance(a, c)}")

    # L2距离
    print(f"\nL2距离:")
    print(f"  d(a,b) = {l2_distance(a, b):.4f}")
    print(f"  d(a,c) = {l2_distance(a, c):.4f}")

    # 余弦距离
    print(f"\n余弦距离:")
    print(f"  d(a,b) = {cosine_distance(a, b):.4f}")
    print(f"  d(a,c) = {cosine_distance(a, c):.4f}")

    # 对于高维数据
    print("\n高维数据示例:")
    np.random.seed(0)
    dim = 100
    x = np.random.randn(dim)
    y = np.random.randn(dim)
    z = x + 0.1 * np.random.randn(dim)  # 与x相似

    print(f"  d(x,y) L2 = {np.linalg.norm(x - y):.4f}")
    print(f"  d(x,z) L2 = {np.linalg.norm(x - z):.4f}")
    print(f"  cos(x,y) = {cosine_similarity(x, y):.4f}")
    print(f"  cos(x,z) = {cosine_similarity(x, z):.4f}")

compare_distances()
```

## 使用它

```python
from scipy.spatial.distance import euclidean, cosine, mahalanobis
from scipy.spatial.distance import jaccard, edit_distance
import numpy as np

# 基本距离
a = [1, 2, 3]
b = [4, 5, 6]

print(f"欧几里得: {euclidean(a, b):.4f}")
print(f"余弦: {cosine(a, b):.4f}")

# 马氏距离
np.random.seed(42)
X = np.random.randn(100, 2)
cov_inv = np.linalg.inv(np.cov(X.T))
print(f"马氏: {mahalanobis(X[0], X[1], cov_inv):.4f}")

# Jaccard
set1 = [1, 2, 3, 4]
set2 = [3, 4, 5, 6]
print(f"Jaccard: {jaccard(set1, set2):.4f}")

# 编辑距离
s1 = "kitten"
s2 = "sitting"
print(f"编辑距离: {edit_distance(s1, s2)}")
```

## 练习

1. 实现加权编辑距离，其中替换成本不同于插入/删除
2. 比较不同距离度量在MNIST分类上的性能
3. 实现自适应距离度量，根据数据分布学习权重
4. 实现汉明距离用于二元向量

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| L1范数 | "曼哈顿距离" | 绝对差值的总和，沿轴的距离 |
| L2范数 | "欧几里得距离" | 平方差值总和的平方根，直线距离 |
| 余弦相似度 | "角度相似性" | 衡量向量之间角度的相似度 |
| 马氏距离 | "相关距离" | 考虑特征相关性的距离 |
| Jaccard距离 | "集合距离" | 衡量集合之间差异的距离 |
| 编辑距离 | "字符串距离" | 将一个字符串转换为另一个所需的最少编辑操作数 |
| Wasserstein距离 | "推土机距离" | 将一个分布转换为另一个所需的最小工作量 |
| 范数 | "向量大小" | 衡量向量大小的函数 |
| 距离度量 | "相似性度量" | 衡量两个点之间距离的函数 |
| 度量空间 | "距离空间" | 具有距离函数的集合 |