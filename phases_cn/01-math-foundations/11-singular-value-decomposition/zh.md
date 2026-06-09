# 奇异值分解

> SVD是线性代数的瑞士军刀。每个矩阵都有一个。每个数据科学家都需要一个。

**类型：** Build
**语言：** Python, Julia
**前置要求：** 阶段1，课程01（线性代数直觉）、02（向量与矩阵操作）、03（矩阵变换）
**时间：** ~120分钟

## 学习目标

- 通过幂迭代实现SVD，并解释U、Sigma和V^T的几何意义
- 应用截断SVD进行图像压缩，并测量压缩比与重建误差
- 通过SVD计算Moore-Penrose伪逆来求解超定最小二乘系统
- 将SVD与PCA、推荐系统（潜在因子）和NLP中的潜在语义分析联系起来

## 问题

你有一个1000x2000矩阵。可能是用户-电影评分。可能是文档-词频表。可能是图像的像素值。你需要压缩它、去噪、在其中找到隐藏结构，或用它求解最小二乘系统。特征分解只适用于方阵。即使如此，它也要求矩阵具有一组完整的线性无关特征向量。

SVD适用于任何矩阵。任何形状。任何秩。无条件。它将矩阵分解为三个因子，揭示矩阵对空间的作用几何。它是所有线性代数中最通用、最有用的分解。

## 概念

### SVD在几何上做什么

每个矩阵，无论形状如何，都按顺序执行三个操作：旋转、缩放、旋转。SVD使这种分解明确。

```
A = U * Sigma * V^T

      m x n     m x m    m x n    n x n
     (任何)    (旋转)  (缩放)  (旋转)
```

给定任何矩阵A，SVD将其分解为：
- V^T旋转输入空间中的向量（n维）
- Sigma沿每个轴缩放（拉伸或压缩）
- U将结果旋转到输出空间（m维）

```mermaid
graph LR
    A["输入空间（n维）\n数据云\n（任意方向）"] -->|"V^T\n(旋转)"| B["缩放空间\n与轴对齐\n然后由Sigma缩放"]
    B -->|"U\n(旋转)"| C["输出空间（m维）\n旋转到输出\n方向"]
```

这样想。你给SVD一个矩阵。它告诉你："这个矩阵取一个输入球体，首先用V^T旋转它，然后用Sigma将其拉伸成椭球体，然后用U旋转椭球体。"奇异值是椭球体轴的长度。

### 完整分解

对于形状为m x n的矩阵A：

```
A = U * Sigma * V^T

其中：
  U     是m x m，正交（U^T U = I）
  Sigma 是m x n，对角（奇异值在对角线上）
  V     是n x n，正交（V^T V = I）

奇异值 sigma_1 >= sigma_2 >= ... >= sigma_r > 0
其中 r = rank(A)
```

U的列称为左奇异向量。V的列称为右奇异向量。Sigma的对角线条目称为奇异值。它们总是非负的，按惯例按降序排序。

### 左奇异向量、奇异值、右奇异向量

SVD的每个组件都有不同的几何意义。

**右奇异向量（V的列）：** 这些构成输入空间（R^n）的正交归一基。它们是输入空间中矩阵映射到输出空间中正交方向的方向。将它们视为域的自然坐标系。

**奇异值（Sigma的对角线）：** 这些是缩放因子。第i个奇异值告诉你矩阵沿第i个右奇异向量拉伸向量多少。零奇异值意味着矩阵完全压碎该方向。

**左奇异向量（U的列）：** 这些构成输出空间（R^m）的正交归一基。第i个左奇异向量是第i个右奇异向量（缩放后）落在输出空间中的方向。

它们之间的关系：

```
A * v_i = sigma_i * u_i

矩阵A取第i个右奇异向量v_i，
用sigma_i缩放它，并将其映射到第i个左奇异向量u_i。
```

这为你提供了任何矩阵的逐坐标图景。

### 外积形式

SVD可以写成秩1矩阵的和：

```
A = sigma_1 * u_1 * v_1^T + sigma_2 * u_2 * v_2^T + ... + sigma_r * u_r * v_r^T

每一项 sigma_i * u_i * v_i^T 是一个秩1矩阵（一个外积）。
完整矩阵是r个这样的矩阵的和，其中r是秩。
```

这种形式是低秩近似的基础。每一项增加一层结构。第一项捕获最重要的模式。第二项捕获次重要的。依此类推。截断这个和给你在任何给定秩下最好的近似。

### 截断SVD（低秩近似）

保留前k个奇异值，丢弃其余。

```
A_k = sigma_1 * u_1 * v_1^T + ... + sigma_k * u_k * v_k^T

压缩比: (m*k + k + n*k) / (m*n)
对于m=n=1000, k=10: (10000 + 10 + 10000) / 1000000 ≈ 2%
```

截断SVD在Frobenius范数意义下是最优的k秩近似。

### Moore-Penrose伪逆

对于非方阵或秩亏矩阵，伪逆提供最小二乘解。

```
A^+ = V * Sigma^+ * U^T

其中 Sigma^+ 是将Sigma的非零奇异值取倒数得到的。
```

对于超定系统（方程多于未知数）：
```
最小二乘解: x = A^+ * b
```

### SVD与PCA的联系

PCA是协方差矩阵的特征分解。SVD提供了一种更数值稳定的方式来计算PCA。

```
数据矩阵X (n x p, 已中心化)
协方差矩阵: C = X^T * X / (n-1)

SVD: X = U * Sigma * V^T
因此: C = V * Sigma^2 * V^T / (n-1)

主成分 = V的列
解释方差 = Sigma^2 / (n-1)
```

### 推荐系统中的SVD

协同过滤使用SVD发现用户-物品交互中的潜在因子。

```
用户-物品矩阵R (用户数 x 物品数)
SVD: R ≈ U * Sigma * V^T

U的行: 用户潜在因子
V的行: 物品潜在因子
Sigma: 因子重要性

预测评分: r_ui ≈ u_i^T * v_u
```

### 潜在语义分析（LSA）

文档-词矩阵的SVD揭示语义主题。

```
文档-词矩阵X (文档数 x 词数)
SVD: X = U * Sigma * V^T

U的行: 文档潜在主题
V的列: 词潜在主题
Sigma: 主题重要性

截断到k个主题: X_k = U_k * Sigma_k * V_k^T
```

## 构建它

### 步骤1：幂迭代求主奇异向量

```python
import numpy as np

def power_iteration(A, num_iterations=100, tol=1e-10):
    """幂迭代求主奇异向量"""
    n, m = A.shape
    # 随机初始化
    v = np.random.randn(m)
    v = v / np.linalg.norm(v)

    for _ in range(num_iterations):
        # Av
        Av = A @ v
        # 归一化
        u = Av / np.linalg.norm(Av)
        # A^T u
        ATu = A.T @ u
        # 归一化
        v_new = ATu / np.linalg.norm(ATu)

        # 检查收敛
        if np.linalg.norm(v_new - v) < tol:
            break
        v = v_new

    # 计算奇异值
    sigma = np.linalg.norm(A @ v)

    return sigma, u, v

# 测试
np.random.seed(42)
A = np.random.randn(5, 4)

sigma, u, v = power_iteration(A)
print(f"主奇异值: {sigma:.4f}")
print(f"左奇异向量形状: {u.shape}")
print(f"右奇异向量形状: {v.shape}")

# 验证
print(f"Av ≈ sigma*u: {np.allclose(A @ v, sigma * u, atol=1e-6)}")
```

### 步骤2：完整的SVD实现

```python
import numpy as np

def svd_power_iteration(A, k=None, num_iterations=100):
    """使用幂迭代的SVD"""
    if k is None:
        k = min(A.shape)

    U = np.zeros((A.shape[0], k))
    Sigma = np.zeros(k)
    V = np.zeros((A.shape[1], k))

    A_copy = A.copy().astype(float)

    for i in range(k):
        sigma, u, v = power_iteration(A_copy, num_iterations)
        Sigma[i] = sigma
        U[:, i] = u
        V[:, i] = v

        # 移除已找到的成分
        A_copy -= sigma * np.outer(u, v)

    return U, Sigma, V

# 测试
np.random.seed(42)
A = np.random.randn(5, 4)

U, Sigma, V = svd_power_iteration(A, k=4)
print(f"U形状: {U.shape}")
print(f"Sigma: {Sigma}")
print(f"V形状: {V.shape}")

# 重建
A_reconstructed = U @ np.diag(Sigma) @ V.T
print(f"重建误差: {np.linalg.norm(A - A_reconstructed):.6f}")
```

### 步骤3：截断SVD用于图像压缩

```python
import numpy as np

def truncated_svd_image_compression(image, k):
    """截断SVD图像压缩"""
    # 对每个通道应用SVD
    if len(image.shape) == 3:
        # 彩色图像
        compressed = np.zeros_like(image)
        for channel in range(image.shape[2]):
            U, Sigma, Vt = np.linalg.svd(image[:, :, channel], full_matrices=False)
            # 截断
            U_k = U[:, :k]
            Sigma_k = Sigma[:k]
            Vt_k = Vt[:k, :]
            # 重建
            compressed[:, :, channel] = U_k @ np.diag(Sigma_k) @ Vt_k
    else:
        # 灰度图像
        U, Sigma, Vt = np.linalg.svd(image, full_matrices=False)
        U_k = U[:, :k]
        Sigma_k = Sigma[:k]
        Vt_k = Vt[:k, :]
        compressed = U_k @ np.diag(Sigma_k) @ Vt_k

    return compressed

# 创建测试图像
np.random.seed(42)
image = np.random.randint(0, 256, (64, 64), dtype=np.uint8)

# 压缩
k_values = [5, 10, 20, 40]
for k in k_values:
    compressed = truncated_svd_image_compression(image.astype(float), k)
    error = np.linalg.norm(image - compressed) / np.linalg.norm(image)
    compression_ratio = k * (64 + 1 + 64) / (64 * 64)
    print(f"k={k:2d}: 误差={error:.4f}, 压缩比={compression_ratio:.4f}")
```

### 步骤4：伪逆求解最小二乘

```python
import numpy as np

def pseudoinverse_svd(A):
    """使用SVD计算伪逆"""
    U, Sigma, Vt = np.linalg.svd(A, full_matrices=False)
    # 伪逆
    Sigma_plus = np.diag(1 / Sigma)
    return Vt.T @ Sigma_plus @ U.T

def solve_least_squares(A, b):
    """使用伪逆求解最小二乘"""
    x_pseudo = pseudoinverse_svd(A) @ b
    # 与numpy比较
    x_numpy = np.linalg.lstsq(A, b, rcond=None)[0]
    return x_pseudo, x_numpy

# 测试
np.random.seed(42)
A = np.random.randn(10, 3)  # 超定系统
x_true = np.array([1, 2, 3])
b = A @ x_true + 0.1 * np.random.randn(10)  # 添加噪声

x_pseudo, x_numpy = solve_least_squares(A, b)
print(f"真实解: {x_true}")
print(f"伪逆解: {x_pseudo}")
print(f"NumPy解: {x_numpy}")
print(f"伪逆误差: {np.linalg.norm(x_true - x_pseudo):.4f}")
print(f"NumPy误差: {np.linalg.norm(x_true - x_numpy):.4f}")
```

### 步骤5：SVD用于推荐系统

```python
import numpy as np

def svd_recommendation(R, k=2, num_iterations=100):
    """SVD推荐系统"""
    n_users, n_items = R.shape

    # 初始化
    U = np.random.randn(n_users, k) * 0.1
    V = np.random.randn(n_items, k) * 0.1

    # 只训练非零项
    lr = 0.01
    reg = 0.02

    for _ in range(num_iterations):
        for i in range(n_users):
            for j in range(n_items):
                if R[i, j] > 0:
                    # 预测
                    pred = U[i, :] @ V[j, :]
                    error = R[i, j] - pred

                    # 更新
                    U[i, :] += lr * (error * V[j, :] - reg * U[i, :])
                    V[j, :] += lr * (error * U[i, :] - reg * V[j, :])

    return U, V

# 测试
np.random.seed(42)
# 用户-电影评分矩阵（0表示未评分）
R = np.array([
    [5, 3, 0, 1],
    [4, 0, 0, 1],
    [1, 1, 0, 5],
    [0, 0, 5, 4],
    [0, 0, 4, 0],
])

U, V = svd_recommendation(R, k=2)

# 预测评分
R_pred = U @ V.T
print("预测评分:")
print(R_pred.round(2))
```

## 使用它

```python
import numpy as np
from numpy.linalg import svd

# 创建测试矩阵
np.random.seed(42)
A = np.random.randn(5, 4)

# NumPy SVD
U, Sigma, Vt = svd(A)
print(f"U形状: {U.shape}")
print(f"Sigma: {Sigma}")
print(f"Vt形状: {Vt.shape}")

# 重建
A_reconstructed = U @ np.diag(Sigma) @ Vt
print(f"重建误差: {np.linalg.norm(A - A_reconstructed):.10f}")

# 截断SVD
k = 2
U_k = U[:, :k]
Sigma_k = Sigma[:k]
Vt_k = Vt[:k, :]
A_k = U_k @ np.diag(Sigma_k) @ Vt_k
print(f"截断SVD (k={k}) 误差: {np.linalg.norm(A - A_k):.4f}")
```

## 练习

1. 实现随机SVD，处理大型稀疏矩阵
2. 使用SVD实现图像去噪，比较不同截断秩的效果
3. 实现增量SVD，处理流式数据
4. 比较SVD和PCA在基因表达数据上的性能

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| SVD | "矩阵分解" | A = U * Sigma * V^T，将任何矩阵分解为旋转-缩放-旋转 |
| 左奇异向量 | "输出方向" | 输出空间的正交归一基 |
| 右奇异向量 | "输入方向" | 输入空间的正交归一基 |
| 奇异值 | "缩放因子" | 每个方向的缩放量，按降序排序 |
| 截断SVD | "低秩近似" | 保留前k个奇异值的最佳k秩近似 |
| 伪逆 | "广义逆" | 非方阵的最小二乘解 |
| 低秩近似 | "压缩" | 用少量因子捕获矩阵的主要结构 |
| 协方差矩阵 | "方差-协方差" | 特征之间关系的矩阵 |
| 幂迭代 | "求主成分" | 迭代方法求主奇异向量 |
| Frobenius范数 | "矩阵范数" | 矩阵元素平方和的平方根 |