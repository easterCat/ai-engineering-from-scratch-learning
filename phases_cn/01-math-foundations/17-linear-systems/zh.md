# 线性系统

> 求解Ax = b是数学中最古老的问题，仍然运行你的神经网络。

**类型：** Build
**语言：** Python
**前置要求：** 阶段1，课程01（线性代数直觉）、02（向量与矩阵）、03（矩阵变换）
**时间：** ~120分钟

## 学习目标

- 使用带部分主元的高斯消元法和回代求解Ax = b
- 使用LU、QR和Cholesky分解分解矩阵，并解释何时每种是合适的
- 推导最小二乘的正规方程，并将它们与线性和岭回归联系起来
- 使用条件数诊断病态系统，并应用正则化来稳定它们

## 问题

每次你训练线性回归，你都在求解一个线性系统。每次你计算最小二乘拟合，你都在求解一个线性系统。每次神经网络层计算`y = Wx + b`，它都在评估线性系统的一侧。当你添加正则化时，你修改了系统。当你使用高斯过程时，你分解一个矩阵。当你为马氏距离求逆协方差矩阵时，你在求解一个线性系统。

方程Ax = b无处不在。A是已知系数的矩阵。b是已知输出的向量。x是你想要找到的未知向量。在线性回归中，A是你的数据矩阵，b是你的目标向量，x是权重向量。整个模型简化为：找到x使得Ax尽可能接近b。

本课程从零开始构建求解该方程的每个主要方法。你将理解为什么某些方法快而其他方法稳定，为什么某些只适用于方阵而其他处理超定系统，以及为什么矩阵的条件数决定你的答案是否有意义。

## 概念

### Ax = b在几何上意味着什么

线性方程组具有几何解释。每个方程定义一个超平面。解是所有超平面相交的点（或点集）。

```
2x + y = 5          二维中的两条直线。
x - y  = 1          它们在x=2, y=1处相交。
```

```mermaid
graph LR
    A["2x + y = 5"] --- S["解: (2, 1)"]
    B["x - y = 1"] --- S
```

可能发生三件事：

```mermaid
graph TD
    subgraph "一个解"
        A1["直线在单个点相交"]
    end
    subgraph "无解"
        A2["直线平行——无交点"]
    end
    subgraph "无限解"
        A3["直线相同——每个点都是解"]
    end
```

用矩阵形式表示，"一个解"意味着A可逆。"无解"意味着系统不一致。"无限解"意味着A有零空间。大多数机器学习问题属于"无精确解"类别，因为你有更多方程（数据点）而不是未知数（参数）。这就是最小二乘的用武之地。

### 列图与行图

有两种阅读Ax = b的方式。

**行图。** A的每一行定义一个方程。每个方程是一个超平面。解是它们都相交的地方。

**列图。** A的每一列是一个向量。问题变成：A的列的什么线性组合产生b？

```
A = | 2  1 |    b = | 5 |
    | 1 -1 |        | 1 |

行图：同时求解2x + y = 5和x - y = 1。

列图：找到x1, x2使得：
  x1 * [2, 1] + x2 * [1, -1] = [5, 1]
  2 * [2, 1] + 1 * [1, -1] = [4+1, 2-1] = [5, 1]   检查。
```

列图更基本。如果b在A的列空间中，系统有解。如果b不在，你在列空间中找到最近点。那个最近点就是最小二乘解。

### 高斯消元法

高斯消元法将Ax = b转换为上三角系统Ux = c，你可以通过回代求解。这是最直接的方法。

算法：

```
1. 对于每列k（主元列）：
   a. 在列k中k行或以下找到最大条目（部分主元）。
   b. 将该行与k行交换。
   c. 对于k以下的每行i：
      - 计算乘数 m = A[i][k] / A[k][k]
      - 从i行减去m乘以k行。
2. 回代：从最后一个方程向上求解。
```

示例：

```
原始：
| 2  1  1 | 8 |       R2 = R2 - (2)R1     | 2  1   1 |  8 |
| 4  3  3 | 20|  -->  R3 = R3 - (2)R1  --> | 0  1   1 |  4 |
| 8  7  9 | 22|       R3 = R3 - (4)R2      | 0  0   5 | -6 |

回代：
5z = -6  --> z = -6/5
y + z = 4 --> y = 4 - (-6/5) = 26/5
2x + y + z = 8 --> x = (8 - 26/5 + 6/5)/2 = 8/5

解：x = 8/5, y = 26/5, z = -6/5
```

### LU分解

LU分解将A分解为下三角L和上三角U的乘积。

```
A = L * U

L是下三角（主对角线为1）
U是上三角

求解Ax = b：
1. 求解 Ly = b（前向代入）
2. 求解 Ux = y（回代）
```

**优势：** 一旦分解，你可以用不同的b快速求解多个系统。

### QR分解

QR分解将A分解为正交Q和上三角R。

```
A = Q * R

Q是正交的（Q^T Q = I）
R是上三角

求解Ax = b：
1. 计算 Q^T b
2. 求解 Rx = Q^T b（回代）
```

**优势：** 数值稳定，适用于任何矩阵（方阵或矩形）。

### Cholesky分解

对于对称正定矩阵，Cholesky分解将其分解为下三角及其转置。

```
A = L * L^T

L是下三角

比LU快两倍，存储少一半。
```

### 最小二乘

对于超定系统（方程多于未知数），最小二乘找到最小化||Ax - b||²的x。

```
正规方程：A^T A x = A^T b

解：x = (A^T A)^(-1) A^T b

或者使用QR：x = R^(-1) Q^T b
```

**与回归的联系：**
- 线性回归：x = (X^T X)^(-1) X^T y
- 岭回归：x = (X^T X + λI)^(-1) X^T y

### 条件数

条件数衡量矩阵对输入扰动的敏感度。

```
条件数 = ||A|| * ||A^(-1)||

对于对称矩阵：条件数 = |λ_max / λ_min|

小条件数（~1）：良态
大条件数（>1e6）：病态
```

**含义：** 条件数为1e6意味着输入中1位的误差可能导致输出中6位的误差。

### 正则化

正则化稳定病态系统。

```
岭回归：(A^T A + λI) x = A^T b
  λ > 0 使系统良态

LASSO：最小化 ||Ax - b||² + λ||x||_1
  促进稀疏性
```

## 构建它

### 步骤1：高斯消元法

```python
import numpy as np

def gaussian_elimination(A, b):
    """带部分主元的高斯消元法"""
    n = len(b)
    # 增广矩阵
    Ab = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])

    # 前向消元
    for col in range(n):
        # 部分主元
        max_row = col
        for row in range(col + 1, n):
            if abs(Ab[row, col]) > abs(Ab[max_row, col]):
                max_row = row
        Ab[[col, max_row]] = Ab[[max_row, col]]

        # 消元
        for row in range(col + 1, n):
            if abs(Ab[col, col]) > 1e-10:
                factor = Ab[row, col] / Ab[col, col]
                Ab[row, col:] -= factor * Ab[col, col:]

    # 回代
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Ab[i, -1] - np.dot(Ab[i, i+1:n], x[i+1:])) / Ab[i, i]

    return x

# 测试
A = np.array([[2, 1, 1],
              [4, 3, 3],
              [8, 7, 9]], dtype=float)
b = np.array([8, 20, 22], dtype=float)

x = gaussian_elimination(A, b)
print(f"解: {x}")
print(f"验证 Ax=b: {np.allclose(A @ x, b)}")
```

### 步骤2：LU分解

```python
import numpy as np

def lu_decomposition(A):
    """LU分解（Doolittle算法）"""
    n = A.shape[0]
    L = np.eye(n)
    U = A.copy().astype(float)

    for i in range(n):
        for j in range(i + 1, n):
            if abs(U[i, i]) > 1e-10:
                L[j, i] = U[j, i] / U[i, i]
                U[j, i:] -= L[j, i] * U[i, i:]

    return L, U

def solve_lu(L, U, b):
    """使用LU分解求解"""
    # 前向代入 Ly = b
    y = np.zeros_like(b, dtype=float)
    for i in range(len(b)):
        y[i] = b[i] - np.dot(L[i, :i], y[:i])

    # 回代 Ux = y
    x = np.zeros_like(b, dtype=float)
    for i in range(len(b) - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]

    return x

# 测试
A = np.array([[2, 1, 1],
              [4, 3, 3],
              [8, 7, 9]], dtype=float)
b = np.array([8, 20, 22], dtype=float)

L, U = lu_decomposition(A)
x = solve_lu(L, U, b)
print(f"LU分解解: {x}")
print(f"验证: {np.allclose(A @ x, b)}")
```

### 步骤3：QR分解

```python
import numpy as np

def qr_decomposition(A):
    """Gram-Schmidt QR分解"""
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))

    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = np.dot(Q[:, i], A[:, j])
            v -= R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        if R[j, j] > 1e-10:
            Q[:, j] = v / R[j, j]

    return Q, R

def solve_qr(Q, R, b):
    """使用QR分解求解"""
    # Q^T b
    Qtb = np.dot(Q.T, b)
    # 回代 Rx = Q^T b
    n = len(Qtb)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Qtb[i] - np.dot(R[i, i+1:], x[i+1:])) / R[i, i]
    return x

# 测试
A = np.array([[2, 1, 1],
              [4, 3, 3],
              [8, 7, 9]], dtype=float)
b = np.array([8, 20, 22], dtype=float)

Q, R = qr_decomposition(A)
x = solve_qr(Q, R, b)
print(f"QR分解解: {x}")
print(f"验证: {np.allclose(A @ x, b)}")
```

### 步骤4：最小二乘

```python
import numpy as np

def least_squares_normal(A, b):
    """使用正规方程的最小二乘"""
    return np.linalg.solve(A.T @ A, A.T @ b)

def least_squares_qr(A, b):
    """使用QR分解的最小二乘"""
    Q, R = np.linalg.qr(A)
    return np.linalg.solve(R, Q.T @ b)

def ridge_regression(A, b, lambda_reg):
    """岭回归"""
    n = A.shape[1]
    return np.linalg.solve(A.T @ A + lambda_reg * np.eye(n), A.T @ b)

# 测试
np.random.seed(42)
m, n = 100, 5
A = np.random.randn(m, n)
x_true = np.array([1, 2, 3, 4, 5])
b = A @ x_true + 0.1 * np.random.randn(m)

x_normal = least_squares_normal(A, b)
x_qr = least_squares_qr(A, b)
x_ridge = ridge_regression(A, b, 0.1)

print(f"真实解: {x_true}")
print(f"正规方程解: {x_normal}")
print(f"QR解: {x_qr}")
print(f"岭回归解: {x_ridge}")
```

### 步骤5：条件数

```python
import numpy as np

def condition_number(A):
    """计算条件数"""
    return np.linalg.cond(A)

def demonstrate_conditioning():
    """演示条件数"""
    # 良态矩阵
    A_good = np.eye(3)
    print(f"单位矩阵条件数: {condition_number(A_good):.2f}")

    # 病态矩阵
    A_bad = np.array([[1, 1],
                      [1, 1.0001]])
    print(f"病态矩阵条件数: {condition_number(A_bad):.2f}")

    # 求解病态系统
    b = np.array([2, 2.0001])
    x = np.linalg.solve(A_bad, b)
    print(f"解: {x}")

    # 扰动输入
    b_perturbed = np.array([2, 2.0002])
    x_perturbed = np.linalg.solve(A_bad, b_perturbed)
    print(f"扰动解: {x_perturbed}")
    print(f"输入变化: {np.linalg.norm(b - b_perturbed):.6f}")
    print(f"输出变化: {np.linalg.norm(x - x_perturbed):.6f}")

demonstrate_conditioning()
```

## 使用它

```python
import numpy as np

# 基本求解
A = np.array([[2, 1, 1],
              [4, 3, 3],
              [8, 7, 9]], dtype=float)
b = np.array([8, 20, 22], dtype=float)

x = np.linalg.solve(A, b)
print(f"NumPy解: {x}")

# 最小二乘
m, n = 100, 5
A = np.random.randn(m, n)
b = np.random.randn(m)
x, residuals, rank, sv = np.linalg.lstsq(A, b, rcond=None)
print(f"最小二乘解: {x}")

# 条件数
print(f"条件数: {np.linalg.cond(A):.2f}")
```

## 练习

1. 实现带列主元的高斯消元法
2. 使用Cholesky分解求解对称正定系统
3. 实现迭代精化提高精度
4. 比较不同分解方法的性能

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 线性系统 | "矩阵方程" | Ax = b形式的方程组 |
| 高斯消元 | "消元法" | 通过行操作将系统转换为上三角 |
| LU分解 | "三角分解" | A = L * U，L下三角，U上三角 |
| QR分解 | "正交分解" | A = Q * R，Q正交，R上三角 |
| 最小二乘 | "最佳拟合" | 最小化||Ax - b||²的解 |
| 条件数 | "稳定性" | 矩阵对输入扰动的敏感度 |
| 正则化 | "稳定性修复" | 通过添加项稳定病态系统 |
| 回代 | "上三角求解" | 从最后一个方程向上求解 |
| 前向代入 | "下三角求解" | 从第一个方程向下求解 |
| 主元 | "行交换" | 选择最大元素以提高稳定性 |