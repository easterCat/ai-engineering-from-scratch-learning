# 数值稳定性

> 浮点数是一个有漏洞的抽象。它会在训练时咬你，而你不会看到它来临。

**类型：** Build
**语言：** Python
**前置要求：** 阶段1，课程01-04
**时间：** ~120分钟

## 学习目标

- 使用最大减法技巧实现数值稳定的softmax和log-sum-exp
- 在浮点计算中识别溢出、下溢和灾难性抵消
- 使用中心有限差分验证解析梯度与数值梯度
- 解释为什么bfloat16比float16更适合训练，以及损失缩放如何防止梯度下溢

## 问题

你的模型训练三小时，然后损失变成NaN。你添加一个print语句。在步骤9,000时logits正常。在步骤9,001时它们是`inf`。到步骤9,002时，每个梯度都是`nan`，训练死亡。

或者：你的模型训练完成但准确性比论文声称的低2%。你检查一切。架构匹配。超参数匹配。数据匹配。问题是论文使用float32而你使用float16没有正确的缩放。32位的累积舍入误差悄悄吞噬了你的准确性。

或者：你从零开始实现交叉熵损失。它在小logits上有效。当logits超过100时，它返回`inf`。softmax溢出因为`exp(100)`大于float32能表示的。每个ML框架都用两行技巧处理这个。你不知道这个技巧存在。

数值稳定性不是理论问题。它是成功训练运行和静默失败训练运行之间的区别。你最终调试的每个严重ML错误都归结为浮点数。

## 概念

### IEEE 754：计算机如何存储实数

计算机遵循IEEE 754标准将实数存储为浮点值。浮点数有三部分：符号位、指数和尾数（有效数字）。

```
Float32布局（总共32位）：
[1位符号] [8位指数] [23位尾数]

值 = (-1)^符号 * 2^(指数 - 127) * 1.尾数
```

尾数决定精度（多少有效数字）。指数决定范围（数字可以多大或多小）。

```
格式     位数   指数  尾数  十进制数字  范围（约）
float64    64     11        52        ~15-16          +/- 1.8e308
float32    32     8         23        ~7-8            +/- 3.4e38
float16    16     5         10        ~3-4            +/- 65,504
bfloat16   16     8         7         ~2-3            +/- 3.4e38
```

float32给你大约7位十进制数字的精度。这意味着它可以区分1.0000001和1.0000002，但不能区分1.00000001和1.00000002。7位之后，一切都是舍入噪声。

float16给你大约3位数字。它能表示的最大数字是65,504。对于ML来说这太小了，因为logits、梯度和激活通常超过这个。

bfloat16是Google对float16范围问题的回答。它具有与float32相同的8位指数（相同范围，最高3.4e38）但只有7位尾数位（比float16精度低）。对于训练神经网络，范围比精度更重要，所以bfloat16通常胜出。

### 为什么0.1 + 0.2 != 0.3

数字0.1不能在二进制浮点数中精确表示。在二进制中，它是循环小数：

```
0.1的二进制 = 0.0001100110011001100110011...（永远循环）
```

Float32将其截断为23位尾数。存储的值大约是0.100000001490116。类似地，0.2存储为大约0.200000002980232。它们的和是0.300000004470348，而不是0.3。

```
在Python中：
>>> 0.1 + 0.2
0.30000000000000004

>>> 0.1 + 0.2 == 0.3
False
```

这对ML很重要，因为：

1. 损失比较如`if loss < threshold`可能给出错误答案
2. 累积许多小值（数千步的梯度更新）偏离真实和
3. 如果你用`==`比较浮点数，校验和和可重复性测试会失败

修复：永远不要用`==`比较浮点数。使用`abs(a - b) < epsilon`或`math.isclose()`。

### 灾难性抵消

当你减去两个几乎相等的浮点数时，有效数字抵消，你剩下舍入噪声提升为前导数字。

```
a = 1.0000001    （存储为float32的1.00000011920929）
b = 1.0000000    （存储为float32的1.00000000000000）

真实差值：  0.0000001
计算值：         0.00000011920929

相对误差：19.2%
```

单次减法产生19%的相对误差。在ML中，这发生在：

- 计算具有大均值的数据方差：当E[x]大时`E[x^2] - E[x]^2`
- 减去几乎相等的对数概率
- 计算小概率之间的差异

### 溢出和下溢

**溢出：** 数字太大无法表示。结果：`inf`或`NaN`。

```
float32最大值: 3.4e38
exp(100) ≈ 2.688e43 → inf
exp(710) ≈ inf （实际溢出）
```

**下溢：** 数字太小无法表示。结果：0。

```
float32最小正规数: 1.2e-38
exp(-1000) ≈ 0 （下溢到0）
1e-38 * 1e-38 = 0 （下溢）
```

**在ML中的后果：**
- Softmax溢出：`exp(large_logit)` → inf → NaN
- 梯度下溢：小梯度乘以学习率 → 0 → 学习停止
- 损失计算：`log(0)` → -inf → NaN

### 数值稳定的Softmax

标准softmax在大logit上溢出。技巧：减去最大logit。

```python
import numpy as np

def softmax_unstable(logits):
    """不稳定的softmax（可能溢出）"""
    exps = np.exp(logits)
    return exps / np.sum(exps)

def softmax_stable(logits):
    """数值稳定的softmax"""
    shifted = logits - np.max(logits)  # 减去最大值
    exps = np.exp(shifted)
    return exps / np.sum(exps)

# 测试
logits = np.array([1000, 1001, 1002])
print("不稳定softmax:", softmax_unstable(logits))  # [nan, nan, nan]
print("稳定softmax:", softmax_stable(logits))  # [0.09003057, 0.24472847, 0.66524096]
```

### Log-Sum-Exp技巧

计算`log(sum(exp(x)))`而不溢出。

```python
import numpy as np

def log_sum_exp_naive(x):
    """朴素实现（可能溢出）"""
    return np.log(np.sum(np.exp(x)))

def log_sum_exp_stable(x):
    """数值稳定实现"""
    max_x = np.max(x)
    return max_x + np.log(np.sum(np.exp(x - max_x)))

# 测试
x = np.array([1000, 1001, 1002])
print("朴素:", log_sum_exp_naive(x))  # inf
print("稳定:", log_sum_exp_stable(x))  # 1002.405...
```

### 梯度下溢和损失缩放

小梯度在混合精度训练中下溢到零。损失缩放通过放大损失来防止这个。

```python
import numpy as np

def demonstrate_gradient_underflow():
    """演示梯度下溢"""
    # 小梯度
    grad = np.array([1e-8, 2e-8, 3e-8])
    learning_rate = 1e-5

    # 标准更新
    update = learning_rate * grad
    print(f"标准更新: {update}")  # 可能下溢到0

    # 损失缩放
    loss_scale = 1024.0
    scaled_loss = np.sum(grad) * loss_scale
    scaled_grad = grad * loss_scale
    update_scaled = learning_rate * scaled_grad
    print(f"缩放后更新: {update_scaled}")  # 更可能保持非零

demonstrate_gradient_underflow()
```

### 验证梯度：解析 vs 数值

使用有限差分验证自动微分。

```python
import numpy as np

def numerical_gradient(f, x, h=1e-5):
    """计算数值梯度"""
    grad = np.zeros_like(x)
    for i in range(len(x)):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[i] += h
        x_minus[i] -= h
        grad[i] = (f(x_plus) - f(x_minus)) / (2 * h)
    return grad

def gradient_check(f, grad_f, x, h=1e-5, tol=1e-5):
    """梯度检查"""
    numerical = numerical_gradient(f, x, h)
    analytical = grad_f(x)

    # 计算相对误差
    diff = np.abs(numerical - analytical)
    norm_diff = np.linalg.norm(diff)
    norm_analytical = np.linalg.norm(analytical)

    if norm_analytical > 0:
        relative_error = norm_diff / norm_analytical
    else:
        relative_error = norm_diff

    print(f"数值梯度: {numerical}")
    print(f"解析梯度: {analytical}")
    print(f"相对误差: {relative_error}")

    if relative_error < tol:
        print("✓ 梯度检查通过")
    else:
        print("✗ 梯度检查失败")

    return relative_error < tol

# 测试
f = lambda x: x[0]**2 + 2*x[0]*x[1] + x[1]**2
grad_f = lambda x: np.array([2*x[0] + 2*x[1], 2*x[0] + 2*x[1]])

x = np.array([1.0, 2.0])
gradient_check(f, grad_f, x)
```

### bfloat16 vs float16

```python
import numpy as np

def compare_formats():
    """比较float16和bfloat16"""
    # float16范围
    print("float16:")
    print(f"  最大值: {np.finfo(np.float16).max}")
    print(f"  最小正规数: {np.finfo(np.float16).tiny}")
    print(f"  精度: ~{np.finfo(np.float16).precision}位")

    # bfloat16需要特殊支持
    # 这里我们模拟比较
    print("\nbfloat16（模拟）:")
    print(f"  最大值: ~3.4e38（与float32相同）")
    print(f"  最小正规数: ~1.2e-38（与float32相同）")
    print(f"  精度: ~2-3位（比float16低）")

    # 训练中的含义
    print("\n训练含义:")
    print("  - bfloat16: 更好范围，防止logits/梯度溢出")
    print("  - float16: 更好精度，但范围小，需要损失缩放")

compare_formats()
```

## 构建它

### 步骤1：从零开始的数值稳定softmax

```python
import numpy as np

def stable_softmax(logits):
    """数值稳定的softmax"""
    # 减去最大值防止溢出
    shifted_logits = logits - np.max(logits)
    exp_shifted = np.exp(shifted_logits)
    return exp_shifted / np.sum(exp_shifted)

def stable_log_softmax(logits):
    """数值稳定的log-softmax"""
    shifted_logits = logits - np.max(logits)
    log_sum_exp = np.log(np.sum(np.exp(shifted_logits)))
    return shifted_logits - log_sum_exp

def stable_cross_entropy(logits, target):
    """数值稳定的交叉熵"""
    log_probs = stable_log_softmax(logits)
    return -log_probs[target]

# 测试
logits = np.array([1000.0, 1001.0, 1002.0])
probs = stable_softmax(logits)
print(f"概率: {probs}")
print(f"概率和: {np.sum(probs)}")

# 交叉熵
target = 2
loss = stable_cross_entropy(logits, target)
print(f"交叉熵损失: {loss}")
```

### 步骤2：log-sum-exp实现

```python
import numpy as np

def log_sum_exp(x):
    """数值稳定的log-sum-exp"""
    max_x = np.max(x)
    return max_x + np.log(np.sum(np.exp(x - max_x)))

# 测试
x = np.array([1000, 1001, 1002])
result = log_sum_exp(x)
print(f"log-sum-exp: {result}")

# 验证
print(f"log(sum(exp(x))): {np.log(np.sum(np.exp(x)))}")  # 应该溢出
```

### 步骤3：梯度检查实现

```python
import numpy as np

def numerical_gradient(f, x, h=1e-5):
    """计算数值梯度（中心差分）"""
    grad = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        x_plus = x.astype(float)
        x_minus = x.astype(float)
        x_plus[i] += h
        x_minus[i] -= h
        grad[i] = (f(x_plus) - f(x_minus)) / (2 * h)
    return grad

def gradient_check_example():
    """梯度检查示例"""
    # 函数: f(x, y) = x^2 + 2xy + y^2
    def f(x):
        return x[0]**2 + 2*x[0]*x[1] + x[1]**2

    # 解析梯度: [2x + 2y, 2x + 2y]
    def grad_f(x):
        return np.array([2*x[0] + 2*x[1], 2*x[0] + 2*x[1]])

    # 测试点
    x = np.array([1.0, 2.0])

    # 计算梯度
    numerical = numerical_gradient(f, x)
    analytical = grad_f(x)

    print(f"点: {x}")
    print(f"数值梯度: {numerical}")
    print(f"解析梯度: {analytical}")
    print(f"绝对误差: {np.abs(numerical - analytical)}")
    print(f"相对误差: {np.linalg.norm(numerical - analytical) / np.linalg.norm(analytical)}")

gradient_check_example()
```

### 步骤4：数值稳定性技巧演示

```python
import numpy as np

def demonstrate_tricks():
    """演示数值稳定性技巧"""
    print("1. Softmax稳定性:")
    logits = np.array([1000, 1001, 1002])
    print(f"   标准: {np.exp(logits) / np.sum(np.exp(logits))}")  # NaN
    print(f"   稳定: {stable_softmax(logits)}")

    print("\n2. 对数概率:")
    logits = np.array([1000, 1001, 1002])
    print(f"   标准: {np.log(np.exp(logits) / np.sum(np.exp(logits)))}")  # NaN
    print(f"   稳定: {stable_log_softmax(logits)}")

    print("\n3. 交叉熵:")
    logits = np.array([1000, 1001, 1002])
    target = 2
    print(f"   标准: {-np.log(np.exp(logits[target]) / np.sum(np.exp(logits)))}")  # NaN
    print(f"   稳定: {stable_cross_entropy(logits, target)}")

demonstrate_tricks()
```

## 使用它

```python
import torch
import torch.nn.functional as F

# PyTorch数值稳定函数
logits = torch.tensor([1000.0, 1001.0, 1002.0])

# 稳定softmax
probs = F.softmax(logits, dim=0)
print(f"Softmax: {probs}")

# 稳定log-softmax
log_probs = F.log_softmax(logits, dim=0)
print(f"Log-softmax: {log_probs}")

# 稳定交叉熵
target = torch.tensor(2)
loss = F.cross_entropy(logits.unsqueeze(0), target)
print(f"交叉熵损失: {loss}")

# 混合精度训练
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():
    output = model(input)
    loss = criterion(output, target)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

## 练习

1. 实现数值稳定的Kullback-Leibler散度
2. 实现带梯度裁剪的训练循环，观察对稳定性的影响
3. 比较float32和float16训练在相同任务上的收敛性
4. 实现一个简单的损失缩放调度器

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 数值稳定性 | "浮点陷阱" | 计算中避免溢出、下溢和抵消 |
| 溢出 | "太大" | 数字超过可表示范围，变成inf |
| 下溢 | "太小" | 数字低于可表示范围，变成0 |
| 灾难性抵消 | "精度丢失" | 减去几乎相等数字导致精度丢失 |
| Softmax稳定性 | "max减法" | 减去最大logit防止溢出 |
| Log-sum-exp | "稳定对数" | 计算log(sum(exp))而不溢出 |
| 梯度下溢 | "梯度消失" | 小梯度下溢到零，阻止学习 |
| 损失缩放 | "梯度放大" | 放大损失以防止梯度下溢 |
| bfloat16 | "范围优先" | 与float32相同范围但精度更低的格式 |
| 梯度检查 | "验证梯度" | 比较解析梯度和数值梯度以验证正确性 |