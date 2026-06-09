# 优化

> 训练神经网络不过是找到山谷的底部。

**类型：** Build
**语言：** Python
**前置要求：** 阶段1，课程04-05（导数、梯度）
**时间：** ~75分钟

## 学习目标

- 从零开始实现vanilla梯度下降、带动量的SGD和Adam
- 在Rosenbrock函数上比较优化器收敛性，并解释为什么Adam自适应每权重学习率
- 区分凸和非凸损失景观，并解释鞍点在高维中的作用
- 配置学习率调度（步进衰减、余弦退火、预热）以实现训练稳定性

## 问题

你有一个损失函数。它告诉你模型有多错误。你有梯度。它们告诉你哪个方向使损失更糟。现在你需要一个下山的策略。

简单的方法很简单：沿梯度反方向移动。用某个称为学习率的数字缩放步长。重复。这就是梯度下降，它有效。但"有效"有注意事项。学习率太大会完全错过山谷，在墙壁之间反弹。太小会在数千个不必要的步骤中爬向答案。遇到鞍点你会停止移动，即使你没有找到最小值。

深度学习中的每个优化器都是对同一个问题的回答：你如何更快更可靠地到达山谷底部？

## 概念

### 优化意味着什么

优化是找到最小化（或最大化）函数的输入值。在机器学习中，函数是损失。输入是模型的权重。训练就是优化。

```
最小化 L(w) 其中：
  L = 损失函数
  w = 模型权重（可能是数百万参数）
```

### 梯度下降（vanilla）

最简单的优化器。计算损失相对于每个权重的梯度。沿每个权重的梯度反方向移动。用学习率缩放步长。

```
w = w - lr * gradient
```

这就是整个算法。一行。

```mermaid
graph TD
    A["* 起点（高损失）"] --> B["沿梯度下坡"]
    B --> C["接近最小值"]
    C --> D["o 最小值（低损失）"]
```

### 学习率：最重要的超参数

学习率控制步长。它决定收敛的一切。

```mermaid
graph LR
    subgraph TooLarge["太大（lr = 1.0）"]
        A1["步骤1"] -->|超调| A2["步骤2"]
        A2 -->|超调| A3["步骤3"]
        A3 -->|发散| A4["..."]
    end
    subgraph TooSmall["太小（lr = 0.0001）"]
        B1["步骤1"] -->|微小步长| B2["步骤2"]
        B2 -->|微小步长| B3["步骤3"]
        B3 -->|10,000步后| B4["最小值"]
    end
    subgraph JustRight["恰到好处（lr = 0.01）"]
        C1["开始"] --> C2["..."] --> C3["~100步内收敛"]
    end
```

没有正确学习率的公式。你通过实验找到它。常见起点：Adam用0.001，带动量的SGD用0.01。

### SGD vs 批量 vs 小批量

Vanilla梯度下降在采取一步之前计算整个数据集上的梯度。这称为批量梯度下降。它稳定但慢。

随机梯度下降（SGD）在单个随机样本上计算梯度并立即步进。它嘈杂但快。

小批量梯度下降折中。计算小批量（32、64、128、256个样本）上的梯度，然后步进。这是每个人实际使用的。

| 变体 | 批量大小 | 梯度质量 | 每步速度 | 噪声 |
|---------|-----------|-----------------|---------------|-------|
| 批量GD | 整个数据集 | 精确 | 慢 | 无 |
| SGD | 1个样本 | 非常嘈杂 | 快 | 高 |
| 小批量 | 32-256 | 良好估计 | 平衡 | 中等 |

SGD和小批量中的噪声不是错误。它有助于逃离浅局部最小值和鞍点。

### 动量：滚动下山的球

Vanilla梯度下降只看当前梯度。如果梯度锯齿形（在狭窄山谷中常见），进展缓慢。动量通过将过去梯度累积到速度项中来解决这个问题。

```
v = beta * v + gradient
w = w - lr * v
```

beta通常为0.9。动量有助于在一致方向上加速，在振荡方向上减速。

### Adam：自适应学习率

Adam结合了动量和RMSProp（自适应学习率）。它为每个参数维护两个运行平均值：

```
m = β1 * m + (1-β1) * gradient          # 一阶矩（均值）
v = β2 * v + (1-β2) * gradient²         # 二阶矩（未中心化方差）

m_hat = m / (1-β1^t)                     # 偏差校正
v_hat = v / (1-β2^t)                     # 偏差校正

w = w - lr * m_hat / (√v_hat + ε)
```

默认值：β1=0.9, β2=0.999, ε=1e-8。

**为什么有效：** 大梯度的参数得到较小的学习率（通过√v_hat缩放），小梯度的参数得到较大的学习率。

### 凸优化 vs 非凸优化

**凸函数：** 任何局部最小值都是全局最小值。像碗一样。

```
凸：f(λx + (1-λ)y) <= λf(x) + (1-λ)f(y)

示例：线性回归，逻辑回归（无正则化）
保证收敛到全局最优。
```

**非凸函数：** 可能有多个局部最小值。像有多个坑的景观。

```
非凸：神经网络损失函数

局部最小值：比附近低但不是整体最低
鞍点：在一个方向上是最小值，在另一个方向上是最大值
平坦区域：梯度接近零，学习缓慢
```

**高维中的鞍点：** 在高维空间中，鞍点比局部最小值更常见。鞍点在所有维度上都是极值的概率随维度指数衰减。这就是为什么SGD的噪声有帮助：它有助于逃离鞍点。

### 学习率调度

固定学习率不是最优的。调度在训练期间调整学习率。

**步进衰减：** 每N步将学习率乘以因子。

```
lr = lr0 * gamma^(floor(epoch / step_size))

示例：每30个epoch将学习率减半
```

**余弦退火：** 余弦曲线从初始学习率退火到零。

```
lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(π * epoch / total_epochs))

平滑退火，避免突然变化。
```

**预热：** 从低学习率开始，逐渐增加到目标学习率。

```
lr = lr_target * min(1, epoch / warmup_epochs)

前几个epoch的预热可稳定训练，特别是对于大批量和Adam。
```

**循环余弦退火：** 重复退火周期。

```
lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(π * (epoch % cycle_length) / cycle_length))

有助于逃离局部最小值。
```

## 构建它

### 步骤1：Vanilla梯度下降

```python
def gradient_descent(f, grad_f, x0, lr=0.01, n_steps=100):
    """Vanilla梯度下降"""
    x = x0
    history = [x]

    for _ in range(n_steps):
        gradient = grad_f(x)
        x = x - lr * gradient
        history.append(x)

    return x, history

# 测试函数
def f(x):
    return x ** 2

def grad_f(x):
    return 2 * x

x_min, history = gradient_descent(f, grad_f, x0=5.0, lr=0.1, n_steps=20)
print(f"最小值在 x = {x_min:.4f} (期望: 0)")
```

### 步骤2：带动量的SGD

```python
def sgd_momentum(grad_func, x0, lr=0.01, momentum=0.9, n_steps=100):
    """带动量的SGD"""
    x = x0
    v = 0
    history = [x]

    for _ in range(n_steps):
        gradient = grad_func(x)
        v = momentum * v + gradient
        x = x - lr * v
        history.append(x)

    return x, history

x_min, history = sgd_momentum(grad_f, x0=5.0, lr=0.1, momentum=0.9, n_steps=20)
print(f"最小值在 x = {x_min:.4f} (期望: 0)")
```

### 步骤3：Adam优化器

```python
def adam(grad_func, x0, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, n_steps=100):
    """Adam优化器"""
    x = x0
    m = 0
    v = 0
    history = [x]

    for t in range(1, n_steps + 1):
        gradient = grad_func(x)

        # 更新一阶矩和二阶矩
        m = beta1 * m + (1 - beta1) * gradient
        v = beta2 * v + (1 - beta2) * gradient ** 2

        # 偏差校正
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)

        # 更新参数
        x = x - lr * m_hat / (v_hat ** 0.5 + eps)
        history.append(x)

    return x, history

x_min, history = adam(grad_f, x0=5.0, lr=0.1, n_steps=20)
print(f"最小值在 x = {x_min:.4f} (期望: 0)")
```

### 步骤4：在Rosenbrock函数上比较

```python
import math

def rosenbrock(x, y):
    """Rosenbrock函数"""
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def grad_rosenbrock(x, y):
    """Rosenbrock函数的梯度"""
    dx = -2 * (1 - x) + 200 * (y - x ** 2) * (-2 * x)
    dy = 200 * (y - x ** 2)
    return dx, dy

def optimize_rosenbrock(optimizer_func, x0, y0, lr, n_steps):
    """在Rosenbrock函数上优化"""
    x, y = x0, y0
    history = [(x, y)]

    for _ in range(n_steps):
        dx, dy = grad_rosenbrock(x, y)
        x, y = optimizer_func(x, y, dx, dy, lr)
        history.append((x, y))

    return x, y, history

# 定义优化器
def vanilla_step(x, y, dx, dy, lr):
    return x - lr * dx, y - lr * dy

def momentum_step(x, y, dx, dy, lr, vx=0, vy=0, beta=0.9):
    vx = beta * vx + dx
    vy = beta * vy + dy
    return x - lr * vx, y - lr * vy

# 比较
n_steps = 1000
x0, y0 = -1, 1

# Vanilla
x_v, y_v, _ = optimize_rosenbrock(vanilla_step, x0, y0, lr=0.001, n_steps=n_steps)
print(f"Vanilla: ({x_v:.4f}, {y_v:.4f}), 损失: {rosenbrock(x_v, y_v):.6f}")

# Adam（简化版）
x_a, y_a = x0, y0
mx, my = 0, 0
vx, vy = 0, 0
for t in range(1, n_steps + 1):
    dx, dy = grad_rosenbrock(x_a, y_a)
    mx = 0.9 * mx + 0.1 * dx
    my = 0.9 * my + 0.1 * dy
    vx = 0.999 * vx + 0.001 * dx ** 2
    vy = 0.999 * vy + 0.001 * dy ** 2
    mx_hat = mx / (1 - 0.9 ** t)
    my_hat = my / (1 - 0.9 ** t)
    vx_hat = vx / (1 - 0.999 ** t)
    vy_hat = vy / (1 - 0.999 ** t)
    x_a = x_a - 0.001 * mx_hat / (vx_hat ** 0.5 + 1e-8)
    y_a = y_a - 0.001 * my_hat / (vy_hat ** 0.5 + 1e-8)

print(f"Adam: ({x_a:.4f}, {y_a:.4f}), 损失: {rosenbrock(x_a, y_a):.6f}")
```

### 步骤5：学习率调度

```python
def step_decay(epoch, initial_lr, drop_rate=0.5, step_size=30):
    """步进衰减"""
    return initial_lr * (drop_rate ** (epoch // step_size))

def cosine_annealing(epoch, total_epochs, lr_min=0, lr_max=0.01):
    """余弦退火"""
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * epoch / total_epochs))

def warmup(epoch, warmup_epochs, target_lr):
    """预热"""
    return target_lr * min(1.0, epoch / warmup_epochs)

# 演示
epochs = 100
initial_lr = 0.01

print("学习率调度示例:")
for epoch in range(0, epochs, 10):
    lr_step = step_decay(epoch, initial_lr)
    lr_cosine = cosine_annealing(epoch, epochs, lr_max=initial_lr)
    lr_warmup = warmup(epoch, 10, initial_lr)
    print(f"Epoch {epoch:3d}: step={lr_step:.4f}, cosine={lr_cosine:.4f}, warmup={lr_warmup:.4f}")
```

### 步骤6：二维损失景观可视化

```python
import numpy as np

def create_loss_landscape():
    """创建2D损失景观"""
    x = np.linspace(-2, 2, 100)
    y = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(x, y)

    # 损失函数：有多个最小值的非凸函数
    Z = np.sin(X) * np.sin(Y) + 0.1 * (X ** 2 + Y ** 2)

    return X, Y, Z

X, Y, Z = create_loss_landscape()
print(f"损失景观形状: {Z.shape}")
print(f"损失范围: [{Z.min():.4f}, {Z.max():.4f}]")
```

## 使用它

```python
import torch
import torch.optim as optim

# 定义简单模型
model = torch.nn.Linear(10, 1)
criterion = torch.nn.MSELoss()

# 不同优化器
optimizers = {
    'SGD': optim.SGD(model.parameters(), lr=0.01),
    'SGD+Momentum': optim.SGD(model.parameters(), lr=0.01, momentum=0.9),
    'Adam': optim.Adam(model.parameters(), lr=0.001),
    'AdamW': optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01),
}

# 学习率调度器
schedulers = {
    'StepLR': optim.lr_scheduler.StepLR(optimizers['SGD'], step_size=30, gamma=0.1),
    'CosineAnnealingLR': optim.lr_scheduler.CosineAnnealingLR(
        optimizers['Adam'], T_max=100, eta_min=1e-5
    ),
}

print("优化器配置:")
for name, opt in optimizers.items():
    print(f"  {name}: {opt}")
```

## 练习

1. 实现Nesterov加速梯度（NAG），与标准动量比较
2. 实现学习率预热，观察对训练稳定性的影响
3. 在非凸函数上比较Adam和SGD，可视化优化路径
4. 实现梯度裁剪，观察对训练梯度爆炸的影响

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 梯度下降 | "下坡" | 沿梯度反方向移动以最小化函数 |
| 学习率 | "步长" | 控制每一步大小的标量 |
| 动量 | "惯性" | 累积过去梯度以加速一致方向 |
| Adam | "自适应学习率" | 结合动量和RMSProp的优化器 |
| 批量大小 | "样本数" | 每步使用的样本数 |
| 学习率调度 | "调整学习率" | 在训练期间改变学习率 |
| 凸优化 | "碗形" | 任何局部最小值都是全局最小值 |
| 非凸优化 | "多坑" | 可能有多个局部最小值 |
| 鞍点 | "最小-最大点" | 在一个方向上是最小值，在另一个方向上是最大值 |
| 收敛 | "稳定" | 参数停止显著变化 |