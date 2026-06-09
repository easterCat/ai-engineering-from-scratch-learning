# 向量、矩阵与操作

> 每个神经网络都只是矩阵乘法加上额外步骤。

**类型：** Build
**语言：** Python, Julia
**前置要求：** Phase 1, Lesson 01 (线性代数直觉)
**时间：** ~60分钟

## 学习目标

- 构建一个Matrix类，包含元素级操作、矩阵乘法、转置、行列式和逆矩阵
- 区分元素级乘法和矩阵乘法，并解释何时使用每种操作
- 仅使用从零开始实现的Matrix类实现一个全连接神经网络层（`relu(W @ x + b)`）
- 解释广播规则以及神经网络框架中偏置加法的工作原理

## 问题

你想构建一个神经网络。你读代码时看到这个：

```
output = activation(weights @ input + bias)
```

那个 `@` 是矩阵乘法。`weights` 是一个矩阵。`input` 是一个向量。如果你不知道这些操作的作用，这一行就是魔法。如果你知道，这就是一个层的整个前向传播，只用了三个操作。

你的模型处理的每张图像都是一个像素值矩阵。每个词嵌入都是一个向量。每个神经网络的每一层都是一个矩阵变换。你无法构建AI系统而不精通矩阵操作，就像你无法理解变量就编写代码一样。

本课程从零开始构建这种熟练度。

## 概念

### 向量：数字的有序列表

向量是一个具有方向和大小的数字列表。在AI中，向量代表数据点、特征或参数。

```
v = [3, 4]        -- 一个2D向量
w = [1, 0, -2]    -- 一个3D向量
```

一个2D向量 `[3, 4]` 指向平面上的坐标 (3, 4)。它的长度（大小）是5（3-4-5三角形）。

### 矩阵：数字网格

矩阵是一个2D网格。有行和列。一个m x n矩阵有m行n列。

```
A = | 1  2  3 |     -- 2x3矩阵（2行，3列）
    | 4  5  6 |
```

在神经网络中，权重矩阵将输入向量变换为输出向量。一个有784个输入和128个输出的层使用一个128x784的权重矩阵。

### 为什么形状很重要

矩阵乘法有一个严格的规则：`(m x n) @ (n x p) = (m x p)`。内部维度必须匹配。

```
(128 x 784) @ (784 x 1) = (128 x 1)
  权重          输入        输出

内部维度：784 = 784  -- 有效
```

如果你在PyTorch中遇到形状不匹配错误，这就是原因。

### 操作映射

| 操作 | 作用 | 神经网络用途 |
|------|------|--------------|
| 加法 | 逐元素组合 | 将偏置加到输出上 |
| 标量乘法 | 缩放每个元素 | 学习率 * 梯度 |
| 矩阵乘法 | 变换向量 | 层前向传播 |
| 转置 | 翻转行和列 | 反向传播 |
| 行列式 | 单个数字摘要 | 检查可逆性 |
| 逆矩阵 | 撤销变换 | 求解线性方程组 |
| 单位矩阵 | 无操作矩阵 | 初始化，残差连接 |

### 元素级乘法与矩阵乘法

这个区别经常困扰初学者。

元素级乘法：乘以匹配位置。两个矩阵必须具有相同的形状。

```
| 1  2 |   | 5  6 |   | 5  12 |
| 3  4 | * | 7  8 | = | 21 32 |
```

矩阵乘法：行和列的点积。内部维度必须匹配。

```
| 1  2 |   | 5  6 |   | 1*5+2*7  1*6+2*8 |   | 19  22 |
| 3  4 | @ | 7  8 | = | 3*5+4*7  3*6+4*8 | = | 43  50 |
```

不同的操作，不同的结果，不同的规则。

### 广播

当你将偏置向量加到输出矩阵时，形状不匹配。广播会扩展较小的数组以适应。

```
| 1  2  3 |   +   [10, 20, 30]
| 4  5  6 |

广播将向量沿行扩展：

| 1  2  3 |   | 10  20  30 |   | 11  22  33 |
| 4  5  6 | + | 10  20  30 | = | 14  25  36 |
```

每个现代框架都会自动完成这个。理解它可以在形状似乎不对但代码运行时防止混淆。

## 构建它

### 步骤1：向量类

```python
class Vector:
    def __init__(self, data):
        self.data = list(data)
        self.size = len(self.data)

    def __repr__(self):
        return f"Vector({self.data})"

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.data, other.data)])

    def __sub__(self, other):
        return Vector([a - b for a, b in zip(self.data, other.data)])

    def __mul__(self, scalar):
        return Vector([x * scalar for x in self.data])

    def dot(self, other):
        return sum(a * b for a, b in zip(self.data, other.data))

    def magnitude(self):
        return sum(x ** 2 for x in self.data) ** 0.5
```

### 步骤2：带有核心操作的矩阵类

```python
class Matrix:
    def __init__(self, data):
        self.data = [list(row) for row in data]
        self.rows = len(self.data)
        self.cols = len(self.data[0])
        self.shape = (self.rows, self.cols)

    def __repr__(self):
        rows_str = "\n  ".join(str(row) for row in self.data)
        return f"Matrix({self.shape}):\n  {rows_str}"

    def __add__(self, other):
        return Matrix([
            [self.data[i][j] + other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def __sub__(self, other):
        return Matrix([
            [self.data[i][j] - other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def scalar_multiply(self, scalar):
        return Matrix([
            [self.data[i][j] * scalar for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def element_wise_multiply(self, other):
        return Matrix([
            [self.data[i][j] * other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def matmul(self, other):
        return Matrix([
            [
                sum(self.data[i][k] * other.data[k][j] for k in range(self.cols))
                for j in range(other.cols)
            ]
            for i in range(self.rows)
        ])

    def transpose(self):
        return Matrix([
            [self.data[j][i] for j in range(self.rows)]
            for i in range(self.cols)
        ])

    def determinant(self):
        if self.shape == (1, 1):
            return self.data[0][0]
        if self.shape == (2, 2):
            return self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0]
        det = 0
        for j in range(self.cols):
            minor = Matrix([
                [self.data[i][k] for k in range(self.cols) if k != j]
                for i in range(1, self.rows)
            ])
            det += ((-1) ** j) * self.data[0][j] * minor.determinant()
        return det

    def inverse_2x2(self):
        det = self.determinant()
        if det == 0:
            raise ValueError("Matrix is singular, no inverse exists")
        return Matrix([
            [self.data[1][1] / det, -self.data[0][1] / det],
            [-self.data[1][0] / det, self.data[0][0] / det]
        ])

    @staticmethod
    def identity(n):
        return Matrix([
            [1 if i == j else 0 for j in range(n)]
            for i in range(n)
        ])
```

### 步骤3：看看它如何工作

```python
A = Matrix([[1, 2], [3, 4]])
B = Matrix([[5, 6], [7, 8]])

print("A + B =", (A + B).data)
print("A @ B =", A.matmul(B).data)
print("A^T =", A.transpose().data)
print("det(A) =", A.determinant())
print("A^-1 =", A.inverse_2x2().data)

I = Matrix.identity(2)
print("A @ A^-1 =", A.matmul(A.inverse_2x2()).data)
```

### 步骤4：连接到神经网络

```python
import random

inputs = Matrix([[0.5], [0.8], [0.2]])
weights = Matrix([
    [random.uniform(-1, 1) for _ in range(3)]
    for _ in range(2)
])
bias = Matrix([[0.1], [0.1]])

def relu_matrix(m):
    return Matrix([[max(0, val) for val in row] for row in m.data])

pre_activation = weights.matmul(inputs) + bias
output = relu_matrix(pre_activation)

print(f"Input shape: {inputs.shape}")
print(f"Weight shape: {weights.shape}")
print(f"Output shape: {output.shape}")
print(f"Output: {output.data}")
```

这是一个全连接层：`output = relu(W @ x + b)`。每个神经网络中的每个全连接层都在做这个。

## 使用它

NumPy用更少的行数和几个数量级的速度完成上述所有操作。

```python
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print("A + B =\n", A + B)
print("A * B (element-wise) =\n", A * B)
print("A @ B (matrix multiply) =\n", A @ B)
print("A^T =\n", A.T)
print("det(A) =", np.linalg.det(A))
print("A^-1 =\n", np.linalg.inv(A))
print("I =\n", np.eye(2))

inputs = np.random.randn(3, 1)
weights = np.random.randn(2, 3)
bias = np.array([[0.1], [0.1]])
output = np.maximum(0, weights @ inputs + bias)

print(f"\nNeural network layer: {weights.shape} @ {inputs.shape} = {output.shape}")
print(f"Output:\n{output}")
```

Python中的 `@` 运算符调用 `__matmul__`。NumPy使用用C和Fortran编写的优化BLAS例程来实现它。相同的数学运算，速度快100倍。

NumPy中的广播：

```python
matrix = np.array([[1, 2, 3], [4, 5, 6]])
bias = np.array([10, 20, 30])
print(matrix + bias)
```

NumPy自动将1D偏置广播到两行。这就是每个神经网络框架中偏置加法的工作原理。

## 发布它

本课程产出一个用于通过几何直觉教授矩阵操作的提示词。参见 `outputs/prompt-matrix-operations.md`。

这里构建的Matrix类是我们在Phase 3, Lesson 10中构建的迷你神经网络框架的基础。

## 练习

1. **验证逆矩阵。** 将 `A @ A.inverse_2x2()` 相乘，确认你得到单位矩阵。尝试三个不同的2x2矩阵。当行列式为零时会发生什么？

2. **实现3x3逆矩阵。** 扩展Matrix类，使用伴随矩阵法计算3x3矩阵的逆矩阵。用NumPy的 `np.linalg.inv` 进行测试。

3. **构建一个两层网络。** 仅使用你的Matrix类（不使用NumPy），创建一个两层神经网络：输入(3) -> 隐藏层(4) -> 输出(2)。初始化随机权重，运行前向传播，并验证所有形状是否正确。

## 关键术语

| 术语 | 人们常说的 | 实际含义 |
|------|------------|----------|
| 向量 | "一个箭头" | 一个数字的有序列表。在AI中：高维空间中的一个点。 |
| 矩阵 | "一个数字表格" | 一个线性变换。它将向量从一个空间映射到另一个空间。 |
| 矩阵乘法 | "只是数字相乘" | 第一个矩阵的每一行与第二个矩阵的每一列之间的点积。顺序很重要。 |
| 转置 | "翻转它" | 交换行和列。将m x n矩阵变为n x m。在反向传播中至关重要。 |
| 行列式 | "矩阵中的某个数字" | 衡量矩阵缩放面积（2D）或体积（3D）的程度。零表示变换压缩了一个维度。 |
| 逆矩阵 | "撤销矩阵" | 撤销变换的矩阵。仅当行列式不为零时存在。 |
| 单位矩阵 | "无聊的矩阵" | 相当于乘以1的矩阵。用于残差连接（ResNets）。 |
| 广播 | "神奇的形状修复" | 通过沿缺失维度重复，将较小的数组扩展以匹配较大的数组。 |
| 元素级 | "常规乘法" | 乘以匹配位置。两个数组必须具有相同的形状（或可广播）。 |

## 延伸阅读

- [3Blue1Brown: 线性代数的本质](https://www.3blue1brown.com/topics/linear-algebra) - 本课程涵盖的每个操作的视觉直觉
- [NumPy广播文档](https://numpy.org/doc/stable/user/basics.broadcasting.html) - NumPy遵循的确切规则
- [斯坦福CS229线性代数复习](http://cs229.stanford.edu/section/cs229-linalg.pdf) - 机器学习特定线性代数的简洁参考