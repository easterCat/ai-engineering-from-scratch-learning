# AI复数

> -1的平方根不是虚数。它是旋转、频率和一半信号处理的关键。

**类型：** Learn
**语言：** Python
**前置要求：** 阶段1，课程01-04（线性代数、微积分）
**时间：** ~60分钟

## 学习目标

- 在直角坐标和极坐标形式中执行复数算术（加、乘、除、共轭）
- 应用欧拉公式在复指数和三角函数之间转换
- 使用单位复根实现离散傅里叶变换
- 解释复旋转如何支持transformer中的RoPE和正弦位置编码

## 问题

你打开一篇关于傅里叶变换的论文，到处都是`i`。你看transformer位置编码，看到不同频率的`sin`和`cos`——复指数的实部和虚部。你读到量子计算，发现一切都用复向量空间表示。

复数似乎很抽象。一个基于-1平方根的数系统感觉像是一个数学技巧。但它不是技巧。它是旋转和振荡的自然语言。每次某物旋转、振动或振荡，复数都是正确的工具。

不理解复数，你就无法理解离散傅里叶变换。你无法理解FFT。你无法理解RoPE（旋转位置嵌入）在现代语言模型中如何工作。你无法理解为什么原始Transformer论文中的正弦位置编码使用它们使用的频率。

本课程从零开始构建复数算术，将其与几何联系起来，并向你展示复数在机器学习中的确切位置。

## 概念

### 什么是复数？

复数有两部分：实部和虚部。

```
z = a + bi

其中：
  a 是实部
  b 是虚部
  i 是虚数单位，由 i^2 = -1 定义
```

就是这样。你将数线扩展为一个平面。实数在一个轴上。虚数在另一个轴上。每个复数都是这个平面中的一个点。

### 复数算术

**加法。** 实部相加，虚部相加。

```
(a + bi) + (c + di) = (a + c) + (b + d)i

示例: (3 + 2i) + (1 + 4i) = 4 + 6i
```

**乘法。** 使用分配律并记住 i^2 = -1。

```
(a + bi)(c + di) = ac + adi + bci + bdi^2
                 = ac + adi + bci - bd
                 = (ac - bd) + (ad + bc)i

示例: (3 + 2i)(1 + 4i) = 3 + 12i + 2i + 8i^2
                        = 3 + 14i - 8
                        = -5 + 14i
```

**共轭。** 翻转虚部的符号。

```
(a + bi) 的共轭 = a - bi
```

复数与其共轭的乘积总是实数：

```
(a + bi)(a - bi) = a^2 + b^2
```

**除法。** 分子和分母乘以分母的共轭。

```
(a + bi) / (c + di) = (a + bi)(c - di) / (c^2 + d^2)
```

这消除了分母中的虚部，给你一个干净的复数。

### 复平面

复平面将每个复数映射到2D点。水平轴是实轴，垂直轴是虚轴。

```
z = 3 + 2i  对应点 (3, 2)
z = -1 + 0i 对应实轴上的点 (-1, 0)
z = 0 + 4i  对应虚轴上的点 (0, 4)
```

复数同时是一个点和一个从原点出发的向量。这种双重解释使复数对几何有用。

### 极坐标形式

平面中的任何点都可以用其到原点的距离和与正实轴的角度来描述。

```
z = r * (cos θ + i sin θ) = r * e^(iθ)

其中：
  r = |z| = sqrt(a^2 + b^2)  （模/幅度）
  θ = arg(z) = atan2(b, a)    （辐角）
```

**乘法在极坐标中更简单：** 幅度相乘，角度相加。

```
z1 * z2 = r1 * r2 * e^(i(θ1 + θ2))

|z1 * z2| = |z1| * |z2|
arg(z1 * z2) = arg(z1) + arg(z2)
```

### 欧拉公式

欧拉公式连接复指数和三角函数：

```
e^(iθ) = cos θ + i sin θ

特殊情况：
  e^(iπ) = -1  （欧拉恒等式）
  e^(iπ/2) = i
  e^(i2π) = 1
```

**为什么有用：** 它将旋转表示为复指数。

```
将点 (x, y) 旋转角度 θ：
z' = z * e^(iθ)

在矩阵形式中（2D旋转矩阵）：
[cos θ  -sin θ] [x]
[sin θ   cos θ] [y]
```

### 单位复根

n次单位根是满足 z^n = 1 的复数。

```
ω_n = e^(i2π/n)

根：1, ω_n, ω_n^2, ..., ω_n^(n-1)

性质：
  Σ ω_n^k = 0  对于 k = 0 到 n-1
  ω_n^n = 1
  ω_n^(n/2) = -1  对于偶数 n
```

### 离散傅里叶变换（DFT）

DFT将时域信号转换为频域表示。

```
X_k = Σ x_n * e^(-i2πkn/N)  对于 n = 0 到 N-1

逆DFT：
x_n = (1/N) Σ X_k * e^(i2πkn/N)  对于 k = 0 到 N-1
```

**解释：** X_k是信号中频率k的幅度和相位。

### 复数在机器学习中的应用

**傅里叶变换：** 将信号分解为频率分量。

**RoPE（旋转位置嵌入）：** 使用复旋转编码位置。

```
对于位置m的token：
q_m = q * e^(imθ)

注意力分数：
<q_m, k_n> = Re[q * k̄ * e^(i(m-n)θ)]

相对位置自然出现为相位差。
```

**正弦位置编码：** 原始Transformer使用正弦和余弦。

```
PE(pos, 2i) = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))

这些是复指数的实部和虚部。
```

**量子计算：** 量子比特是复向量空间中的向量。

## 构建它

### 步骤1：复数类

```python
import math

class Complex:
    def __init__(self, real, imag=0):
        self.real = real
        self.imag = imag

    def __add__(self, other):
        return Complex(self.real + other.real, self.imag + other.imag)

    def __sub__(self, other):
        return Complex(self.real - other.real, self.imag - other.imag)

    def __mul__(self, other):
        return Complex(
            self.real * other.real - self.imag * other.imag,
            self.real * other.imag + self.imag * other.real
        )

    def __truediv__(self, other):
        denom = other.real**2 + other.imag**2
        return Complex(
            (self.real * other.real + self.imag * other.imag) / denom,
            (self.imag * other.real - self.real * other.imag) / denom
        )

    def conjugate(self):
        return Complex(self.real, -self.imag)

    def magnitude(self):
        return math.sqrt(self.real**2 + self.imag**2)

    def angle(self):
        return math.atan2(self.imag, self.real)

    def __repr__(self):
        if self.imag >= 0:
            return f"{self.real} + {self.imag}i"
        else:
            return f"{self.real} - {-self.imag}i"

# 测试
z1 = Complex(3, 2)
z2 = Complex(1, 4)

print(f"z1 = {z1}")
print(f"z2 = {z2}")
print(f"z1 + z2 = {z1 + z2}")
print(f"z1 * z2 = {z1 * z2}")
print(f"z1 / z2 = {z1 / z2}")
print(f"z1的共轭 = {z1.conjugate()}")
print(f"|z1| = {z1.magnitude():.4f}")
print(f"arg(z1) = {z1.angle():.4f} 弧度")
```

### 步骤2：极坐标形式

```python
import math

def to_polar(z):
    """转换为极坐标形式"""
    r = abs(z)
    theta = math.atan2(z.imag, z.real)
    return r, theta

def from_polar(r, theta):
    """从极坐标形式转换"""
    return Complex(r * math.cos(theta), r * math.sin(theta))

def multiply_polar(z1, z2):
    """使用极坐标形式乘法"""
    r1, theta1 = to_polar(z1)
    r2, theta2 = to_polar(z2)
    return from_polar(r1 * r2, theta1 + theta2)

# 测试
z1 = Complex(1, 0)  # 1
z2 = Complex(0, 1)  # i

print(f"z1 = {z1} (极坐标: r={abs(z1):.4f}, θ={math.degrees(z1.angle()):.4f}°)")
print(f"z2 = {z2} (极坐标: r={abs(z2):.4f}, θ={math.degrees(z2.angle()):.4f}°)")

z3 = multiply_polar(z1, z2)
print(f"z1 * z2 = {z3} (应该是 i)")
```

### 步骤3：欧拉公式

```python
import math

def euler_formula(theta):
    """欧拉公式 e^(iθ) = cos θ + i sin θ"""
    return Complex(math.cos(theta), math.sin(theta))

# 测试
print("欧拉公式测试:")
for theta in [0, math.pi/2, math.pi, 3*math.pi/2, 2*math.pi]:
    z = euler_formula(theta)
    print(f"e^(i{theta:.2f}) = {z}")

print(f"\ne^(iπ) = {euler_formula(math.pi)} (应该是 -1)")
print(f"e^(iπ/2) = {euler_formula(math.pi/2)} (应该是 i)")
```

### 步骤4：DFT实现

```python
import math
import cmath

def dft(x):
    """离散傅里叶变换"""
    N = len(x)
    X = []
    for k in range(N):
        X_k = Complex(0, 0)
        for n in range(N):
            theta = -2 * math.pi * k * n / N
            W_nk = euler_formula(theta)
            X_k = X_k + Complex(x[n], 0) * W_nk
        X.append(X_k)
    return X

def idft(X):
    """逆离散傅里叶变换"""
    N = len(X)
    x = []
    for n in range(N):
        x_n = Complex(0, 0)
        for k in range(N):
            theta = 2 * math.pi * k * n / N
            W_nk = euler_formula(theta)
            x_n = x_n + X[k] * W_nk
        x.append(x_n.real / N)
    return x

# 测试
signal = [1, 0, 0, 0]  # 脉冲信号
print(f"原始信号: {signal}")

X = dft(signal)
print(f"DFT结果: {[f'{x.magnitude():.4f}' for x in X]}")

x_reconstructed = idft(X)
print(f"重建信号: {[f'{xi:.4f}' for xi in x_reconstructed]}")
```

### 步骤5：RoPE简化版

```python
import math

def rope_embedding(seq_len, dim):
    """生成RoPE嵌入"""
    embeddings = []
    for pos in range(seq_len):
        embedding = []
        for i in range(0, dim, 2):
            theta = pos / (10000 ** (i / dim))
            embedding.append(math.cos(theta))
            embedding.append(math.sin(theta))
        embeddings.append(embedding)
    return embeddings

def apply_rope(q, k, pos):
    """应用RoPE到query和key"""
    dim = len(q)
    q_rotated = []
    k_rotated = []

    for i in range(0, dim, 2):
        theta = pos / (10000 ** (i / dim))
        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)

        # 旋转query
        q_rotated.append(q[i] * cos_theta - q[i+1] * sin_theta)
        q_rotated.append(q[i] * sin_theta + q[i+1] * cos_theta)

        # 旋转key
        k_rotated.append(k[i] * cos_theta - k[i+1] * sin_theta)
        k_rotated.append(k[i] * sin_theta + k[i+1] * cos_theta)

    return q_rotated, k_rotated

# 测试
seq_len = 4
dim = 8

embeddings = rope_embedding(seq_len, dim)
print(f"RoPE嵌入形状: {len(embeddings)} x {len(embeddings[0])}")

# 模拟attention
q = [1.0] * dim
k = [0.5] * dim
pos_q = 0
pos_k = 2

q_rotated, k_rotated = apply_rope(q, k, pos_q - pos_k)
print(f"旋转后query: {[f'{x:.4f}' for x in q_rotated[:4]]}")
print(f"旋转后key: {[f'{x:.4f}' for x in k_rotated[:4]]}")
```

## 使用它

```python
import numpy as np

# NumPy复数
z = 3 + 2j
print(f"复数: {z}")
print(f"实部: {z.real}")
print(f"虚部: {z.imag}")
print(f"共轭: {z.conjugate()}")
print(f"模: {abs(z):.4f}")
print(f"辐角: {np.angle(z):.4f} 弧度")

# DFT
signal = np.array([1, 0, 0, 0])
X = np.fft.fft(signal)
print(f"DFT: {X}")

# 逆DFT
x = np.fft.ifft(X)
print(f"逆DFT: {x.real}")
```

## 练习

1. 实现快速傅里叶变换（FFT）
2. 使用复数实现2D旋转
3. 实现正弦位置编码并比较RoPE
4. 使用FFT计算信号的功率谱

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 复数 | "实部+虚部" | 形式为a+bi的数，其中i²=-1 |
| 复平面 | "实-虚平面" | 水平实轴、垂直虚轴的2D平面 |
| 极坐标形式 | "幅度-角度" | z = r * e^(iθ)的表示 |
| 模 | "大小" | 复数到原点的距离 |
| 辐角 | "角度" | 与正实轴的角度 |
| 共轭 | "虚部翻转" | a+bi的共轭是a-bi |
| 欧拉公式 | "指数旋转" | e^(iθ) = cos θ + i sin θ |
| 单位根 | "1的根" | 满足z^n=1的复数 |
| DFT | "频率分解" | 将信号从时域转换到频域 |
| RoPE | "旋转编码" | 使用复旋转的位置编码 |