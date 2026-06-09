# 傅里叶变换

> 每个信号都是正弦波的和。傅里叶变换告诉你哪些正弦波。

**类型：** Build
**语言：** Python
**前置要求：** 阶段1，课程01-04、19（复数）
**时间：** ~90分钟

## 学习目标

- 从零开始实现DFT并与O(N log N) Cooley-Tukey FFT验证
- 解释频率系数：从信号中提取幅度、相位和功率谱
- 应用卷积定理通过FFT乘法执行卷积
- 将傅里叶频率分解与transformer位置编码和CNN卷积层联系起来

## 问题

音频录制是随时间变化的压力测量序列。股价是随天数变化的值序列。图像是空间上像素强度的网格。所有这些都是时域（或空域）中的数据。你看到值随某个索引变化。

但许多模式在时域中不可见。这个音频信号是纯音还是和弦？这个股价有周周期吗？这张图像有重复纹理吗？这些问题都是关于频率内容的，时域隐藏了它。

傅里叶变换将数据从时域转换到频域。它接受一个信号并将其分解为不同频率的正弦波。每个正弦波有一个幅度（它有多强）和一个相位（它从哪里开始）。傅里叶变换两者都告诉你。

这对机器学习很重要，因为频域思维无处不在。卷积神经网络执行卷积，这是频域中的乘法。Transformer位置编码使用频率分解来表示位置。音频模型（语音识别、音乐生成）处理频谱图——声音的频率表示。时间序列模型寻找周期性模式。理解傅里叶变换为你提供了处理所有这些的词汇。

## 概念

### DFT定义

给定N个样本x[0], x[1], ..., x[N-1]，离散傅里叶变换产生N个频率系数X[0], X[1], ..., X[N-1]：

```
X[k] = sum_{n=0}^{N-1} x[n] * e^(-2*pi*i*k*n/N)

对于 k = 0, 1, ..., N-1
```

每个X[k]是一个复数。其幅度|X[k]|告诉你频率k的幅度。其相位角arg(X[k])告诉你该频率的相位偏移。

关键洞察：`e^(-2*pi*i*k*n/N)`是频率k的旋转相量。DFT计算信号与N个等间距频率中每个的相关性。如果信号在频率k处包含能量，相关性很大。如果不，它接近零。

### 每个系数意味着什么

**X[0]：直流分量。** 这是所有样本的和——与均值成比例。它表示信号的常数（零频率）偏移。

```
X[0] = sum_{n=0}^{N-1} x[n] * e^0 = 所有样本的和
```

**X[k] 对于 1 <= k <= N/2：正频率。** X[k]表示每N个样本k个周期的频率。更高的k意味着更高的频率（更快的振荡）。

**X[N/2]：奈奎斯特频率。** 用N个样本可以表示的最高频率。高于此，你会得到混叠——高频伪装成低频。

**X[k] 对于 N/2 < k < N：负频率。** 对于实值信号，X[N-k] = conj(X[k])。负频率是正频率的镜像。这就是为什么有用信息在前N/2 + 1个系数中。

### 逆DFT

逆DFT从频率系数重建原始信号：

```
x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * e^(2*pi*i*k*n/N)

对于 n = 0, 1, ..., N-1
```

与正向DFT的唯一区别：指数中的符号是正的（不是负的），并且有1/N归一化因子。

逆DFT是完美重建。没有信息丢失。你可以从时域到频域再回来没有任何错误。DFT是基的改变——它在不同的坐标系中重新表达相同的信息。

### FFT：使其快速

如上定义的DFT是O(N^2)：对于N个输出系数中的每一个，你对N个输入样本求和。对于N = 100万，这是10^12次操作。

快速傅里叶变换（FFT）在O(N log N)内计算相同结果。对于N = 100万，大约是2000万次操作而不是一万亿次。这就是使频率分析实用的原因。

Cooley-Tukey算法（最常见的FFT）通过分治工作：

1. 将信号分成偶数索引和奇数索引样本。
2. 递归计算每半部分的DFT。
3. 使用"旋转因子" e^(-2*pi*i*k/N) 组合两个半大小DFT。

```
X[k] = E[k] + e^(-2*pi*i*k/N) * O[k]          对于 k = 0, ..., N/2 - 1
X[k + N/2] = E[k] - e^(-2*pi*i*k/N) * O[k]    对于 k = 0, ..., N/2 - 1

其中 E = 偶数索引样本的DFT
      O = 奇数索引样本的DFT
```

对称性意味着递归的每一级做O(N)工作，并且有log2(N)级。总计：O(N log N)。

```mermaid
graph TD
    subgraph "8点FFT（Cooley-Tukey）"
        X["x[0..7]<br/>8个样本"] -->|"分割偶/奇"| E["偶数: x[0,2,4,6]"]
        X -->|"分割偶/奇"| O["奇数: x[1,3,5,7]"]
        E -->|"4点FFT"| EK["E[0..3]"]
        O -->|"4点FFT"| OK["O[0..3]"]
        EK -->|"用旋转因子组合"| XK["X[0..7]"]
        OK -->|"用旋转因子组合"| XK
    end
```

### 频谱图

频谱图是随时间变化的频率内容的可视化。

```
时间 →
频率  [功率热图]
  ↑
  |

对于语音：水平条是共振峰（元音）
对于音乐：垂直线是节拍
```

### 卷积定理

时域卷积等于频域乘法。

```
时域：y[n] = (x * h)[n] = Σ x[k] * h[n-k]
频域：Y[k] = X[k] * H[k]

算法：
1. FFT(x)
2. FFT(h)
3. 逐点相乘
4. 逆FFT
```

**复杂度：** O(N log N) vs O(N^2) 直接卷积。

### 帕塞瓦尔定理

时域中的总能量等于频域中的总能量。

```
Σ |x[n]|² = (1/N) Σ |X[k]|²
```

这意味着傅里叶变换是能量保持的。

## 构建它

### 步骤1：从零开始的DFT

```python
import math
import cmath

def dft(x):
    """离散傅里叶变换"""
    N = len(x)
    X = []
    for k in range(N):
        X_k = 0
        for n in range(N):
            angle = -2 * math.pi * k * n / N
            X_k += x[n] * cmath.exp(1j * angle)
        X.append(X_k)
    return X

def idft(X):
    """逆离散傅里叶变换"""
    N = len(X)
    x = []
    for n in range(N):
        x_n = 0
        for k in range(N):
            angle = 2 * math.pi * k * n / N
            x_n += X[k] * cmath.exp(1j * angle)
        x.append(x_n.real / N)
    return x

# 测试
signal = [1, 0, 0, 0, 0, 0, 0, 0]
X = dft(signal)
print(f"DFT幅度: {[f'{abs(x):.4f}' for x in X]}")

x_reconstructed = idft(X)
print(f"重建信号: {[f'{xi:.4f}' for xi in x_reconstructed]}")
```

### 步骤2：FFT实现

```python
import math
import cmath

def fft(x):
    """快速傅里叶变换（Cooley-Tukey）"""
    N = len(x)
    if N <= 1:
        return x

    # 分割偶数和奇数
    even = x[0::2]
    odd = x[1::2]

    # 递归FFT
    E = fft(even)
    O = fft(odd)

    # 组合
    X = [0] * N
    for k in range(N // 2):
        twiddle = cmath.exp(-2j * math.pi * k / N)
        X[k] = E[k] + twiddle * O[k]
        X[k + N // 2] = E[k] - twiddle * O[k]

    return X

# 测试
signal = [1, 0, 0, 0, 0, 0, 0, 0]
X_fft = fft(signal)
print(f"FFT幅度: {[f'{abs(x):.4f}' for x in X_fft]}")

# 与DFT比较
X_dft = dft(signal)
print(f"DFT幅度: {[f'{abs(x):.4f}' for x in X_dft]}")
print(f"差异: {max(abs(a - b) for a, b in zip(X_fft, X_dft)):.2e}")
```

### 步骤3：频谱分析

```python
import math
import cmath

def generate_signal(duration, sample_rate, frequencies):
    """生成正弦波信号"""
    t = [i / sample_rate for i in range(int(duration * sample_rate))]
    signal = [0] * len(t)
    for freq, amplitude in frequencies:
        for i, ti in enumerate(t):
            signal[i] += amplitude * math.sin(2 * math.pi * freq * ti)
    return signal

def analyze_spectrum(signal, sample_rate):
    """分析信号频谱"""
    N = len(signal)
    X = fft(signal)

    # 计算频率轴
    freqs = [k * sample_rate / N for k in range(N)]

    # 幅度谱
    amplitudes = [2 * abs(x) / N for x in X[:N//2 + 1]]

    # 相位谱
    phases = [cmath.phase(x) for x in X[:N//2 + 1]]

    return freqs[:N//2 + 1], amplitudes, phases

# 生成测试信号
sample_rate = 1000
duration = 1.0
frequencies = [(50, 1.0), (120, 0.5)]  # 50Hz和120Hz正弦波

signal = generate_signal(duration, sample_rate, frequencies)
freqs, amplitudes, phases = analyze_spectrum(signal, sample_rate)

# 找到峰值
print("检测到的频率:")
for i, (freq, amp) in enumerate(zip(freqs, amplitudes)):
    if amp > 0.1:  # 阈值
        print(f"  {freq:.1f} Hz: 幅度 = {amp:.4f}")
```

### 步骤4：卷积定理

```python
import math
import cmath

def convolve_direct(x, h):
    """直接卷积"""
    N = len(x)
    M = len(h)
    y = [0] * (N + M - 1)
    for n in range(N + M - 1):
        for k in range(M):
            if 0 <= n - k < N:
                y[n] += x[n - k] * h[k]
    return y

def convolve_fft(x, h):
    """使用FFT的卷积"""
    N = len(x)
    M = len(h)
    L = N + M - 1

    # 填充到2的幂
    L_padded = 1
    while L_padded < L:
        L_padded *= 2

    x_padded = x + [0] * (L_padded - N)
    h_padded = h + [0] * (L_padded - M)

    # FFT
    X = fft(x_padded)
    H = fft(h_padded)

    # 逐点相乘
    Y = [X[i] * H[i] for i in range(L_padded)]

    # 逆FFT
    y = idft(Y)

    return y[:L]

# 测试
x = [1, 2, 3, 4]
h = [1, 1, 1]

y_direct = convolve_direct(x, h)
y_fft = convolve_fft(x, h)

print(f"直接卷积: {[f'{yi:.4f}' for yi in y_direct]}")
print(f"FFT卷积: {[f'{yi:.4f}' for yi in y_fft]}")
```

## 使用它

```python
import numpy as np

# NumPy FFT
signal = np.array([1, 0, 0, 0, 0, 0, 0, 0])
X = np.fft.fft(signal)
print(f"FFT: {X}")

# 幅度谱
amplitude = np.abs(X)
print(f"幅度: {amplitude}")

# 频率轴
freqs = np.fft.fftfreq(len(signal))
print(f"频率: {freqs}")

# 卷积
x = np.array([1, 2, 3, 4])
h = np.array([1, 1, 1])
y = np.convolve(x, h, mode='full')
print(f"卷积: {y}")
```

## 练习

1. 实现窗函数（汉宁、汉明）减少频谱泄漏
2. 实现短时傅里叶变换（STFT）分析非平稳信号
3. 使用FFT实现快速多项式乘法
4. 实现Goertzel算法检测特定频率

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 傅里叶变换 | "频率分解" | 将信号从时域转换到频域 |
| DFT | "离散频率分析" | 有限样本的傅里叶变换 |
| FFT | "快速DFT" | O(N log N)的DFT算法 |
| 频率系数 | "频谱" | 每个频率的幅度和相位 |
| 幅度谱 | "频率强度" | 每个频率的能量 |
| 相位谱 | "频率偏移" | 每个频率的起始点 |
| 卷积定理 | "时域=频域" | 时域卷积等于频域乘法 |
| 奈奎斯特频率 | "最大频率" | 可表示的最高频率 |
| 频谱图 | "时频图" | 随时间变化的频率内容可视化 |
| 旋转因子 | "复指数" | FFT中的复指数权重 |