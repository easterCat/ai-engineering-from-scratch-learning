# 链式法则与自动微分

> 链式法则是每个学习神经网络背后的引擎。

**类型：** Build
**语言：** Python
**前置要求：** 阶段1，课程04（导数与梯度）
**时间：** ~90分钟

## 学习目标

- 构建一个最小的自动微分引擎（Value类），记录操作并通过反向模式自动微分计算梯度
- 使用拓扑排序实现计算图中的前向和后向传递
- 仅使用从零开始的自动微分引擎在XOR上构建和训练多层感知器
- 通过梯度检查与数值有限差分验证自动微分正确性

## 问题

你可以计算简单函数的导数。但神经网络不是简单函数。它是数百个函数组合在一起：矩阵乘法、添加偏置、应用激活、再次矩阵乘法、softmax、交叉熵损失。输出是函数的函数的函数。

要训练网络，你需要损失相对于每个权重的梯度。对于数百万参数，手动完成这是不可能的。数值计算（有限差分）太慢。

链式法则给你数学。自动微分给你算法。它们一起让你在与单次前向传递成比例的时间内通过任意函数组合计算精确梯度。

这就是PyTorch、TensorFlow和JAX的工作方式。你将从零开始构建一个微型版本。

## 概念

### 链式法则

如果 `y = f(g(x))`，那么 `y` 相对于 `x` 的导数是：

```
dy/dx = dy/dg * dg/dx = f'(g(x)) * g'(x)
```

沿着链乘以导数。每个链接贡献其局部导数。

示例：`y = sin(x^2)`

```
g(x) = x^2       g'(x) = 2x
f(g) = sin(g)     f'(g) = cos(g)

dy/dx = cos(x^2) * 2x
```

对于更深的组合，链延伸：

```
y = f(g(h(x)))

dy/dx = f'(g(h(x))) * g'(h(x)) * h'(x)
```

神经网络中的每一层都是这个链中的一个链接。

### 计算图

计算图使链式法则可视化。每个操作变成一个节点。数据通过图向前流动。梯度向后流动。

**前向传递（计算值）：**

```mermaid
graph TD
    x1["x1 = 2"] --> mul["* (乘法)"]
    x2["x2 = 3"] --> mul
    mul -->|"a = 6"| add["+ (加法)"]
    b["b = 1"] --> add
    add -->|"c = 7"| relu["relu"]
    relu -->|"y = 7"| y["输出 y"]
```

**后向传递（计算梯度）：**

```mermaid
graph TD
    dy["dy/dy = 1"] -->|"relu'(c)=1 因为 c>0"| dc["dy/dc = 1"]
    dc -->|"dc/da = 1"| da["dy/da = 1"]
    dc -->|"dc/db = 1"| db["dy/db = 1"]
    da -->|"da/dx1 = x2 = 3"| dx1["dy/dx1 = 3"]
    da -->|"da/dx2 = x1 = 2"| dx2["dy/dx2 = 2"]
```

后向传递在每个节点应用链式法则，将梯度从输出传播到输入。

### 前向模式与反向模式

有两种方法通过图应用链式法则。

**前向模式**从输入开始，将导数向前推送。它计算 `dx/dx = 1` 并通过每个操作传播。当输入少而输出多时效果好。

```
前向模式：种子 dx/dx = 1，向前传播

  x = 2       (dx/dx = 1)
  a = x^2     (da/dx = 2x = 4)
  y = sin(a)  (dy/dx = cos(a) * da/dx = cos(4) * 4 = -2.615)
```

**反向模式**从输出开始，将梯度向后推送。它计算 `dy/dy = 1` 并向后传播。当输出少而输入多时效果好（这正是神经网络的情况：一个损失，数百万参数）。

```
反向模式：种子 dy/dy = 1，向后传播

  y = sin(x^2)
  dy/dy = 1
  dy/da = cos(a) = cos(4) = -0.654
  dy/dx = dy/da * da/dx = -0.654 * 4 = -2.615
```

反向模式自动微分（反向传播）是神经网络的标准，因为损失是标量（一个数字），但参数是数百万。一次反向传递为所有参数计算梯度。

### 自动微分引擎

自动微分引擎跟踪操作图，然后反向传播梯度。每个操作只需知道两件事：

1. 如何计算输出（前向）
2. 如何计算局部梯度（后向）

```mermaid
graph LR
    subgraph Operation["操作"]
        Input["输入"] --> Forward["前向: 计算输出"]
        Forward --> Output["输出"]
        Output --> Backward["后向: 计算局部梯度"]
    end
```

### 反向传播算法

反向传播就是：

1. **前向传递：** 通过图计算输出
2. **损失：** 计算损失
3. **后向传递：** 从损失开始，向后遍历图，在每个节点应用链式法则
4. **更新：** 使用计算出的梯度更新参数

```mermaid
graph LR
    Forward["1. 前向传递"] --> Loss["2. 计算损失"]
    Loss --> Backward["3. 后向传递"]
    Backward --> Update["4. 更新参数"]
    Update --> Forward
```

### 梯度检查

如何知道自动微分是否正确？与数值导数比较。

```
数值梯度：[f(x+h) - f(x-h)] / (2h)
自动微分梯度：反向传播的结果

如果它们匹配到小数点后几位（通常 ~1e-7），就是正确的。
```

这是调试自动微分实现的黄金标准。

## 构建它

### 步骤1：Value类 - 自动微分的核心

```python
class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float))
        out = Value(self.data ** other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * self.data ** (other - 1)) * out.grad
        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        return self * other ** -1

    def tanh(self):
        t = (math.exp(2 * self.data) - 1) / (math.exp(2 * self.data) + 1)
        out = Value(t, (self,), 'tanh')

        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        x = self.data
        out = Value(math.exp(x), (self,), 'exp')

        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1
        for v in reversed(topo):
            v._backward()

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"
```

### 步骤2：前向传递和后向传递

```python
# 构建计算图
x1 = Value(2.0)
x2 = Value(0.0)
w1 = Value(-3.0)
w2 = Value(1.0)
b = Value(6.8817)

# 前向传递
x1w1 = x1 * w1
x2w2 = x2 * w2
s = x1w1 + x2w2
n = s + b
o = n.tanh()

# 后向传递
o.backward()

print(f"x1.grad = {x1.grad}")  # 应该是 -1.5 * 2 * 0.7071 ≈ -2.1213
print(f"w1.grad = {x1w1.grad}")  # 应该是 -1.5 * 2 ≈ -3.0
```

### 步骤3：用从零开始的自动微分训练XOR

```python
import random

random.seed(42)

# XOR数据
xs = [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
]
ys = [0.0, 1.0, 1.0, 0.0]

# 简单的2层MLP
class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0)

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]

class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

# 创建网络
model = MLP(2, [4, 1])

# 训练
for k in range(200):
    # 前向传递
    ypred = [model(x) for x in xs]
    loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))

    # 后向传递
    for p in model.parameters():
        p.grad = 0
    loss.backward()

    # 更新
    learning_rate = 0.05
    for p in model.parameters():
        p.data -= learning_rate * p.grad

    if k % 50 == 0:
        print(f"step {k} loss {loss.data:.4f}")

# 预测
print("\nPredictions:")
for x, y in zip(xs, ys):
    pred = model(x)
    print(f"  {x} -> {pred.data:.4f} (expected {y})")
```

### 步骤4：梯度检查

```python
def gradient_check():
    h = 1e-5

    # 测试点
    x = Value(2.0)
    y = Value(-3.0)
    w = Value(4.0)

    # 前向传递
    n = x * y + w
    out = n.tanh()

    # 反向传递
    out.backward()

    # 数值梯度
    x_num = Value(2.0)
    y_num = Value(-3.0)
    w_num = Value(4.0)
    n_num = x_num * y_num + w_num
    out_num = n_num.tanh()
    analytic_grad_x = x.grad

    x_plus = Value(2.0 + h)
    y_val = Value(-3.0)
    w_val = Value(4.0)
    n_plus = x_plus * y_val + w_val
    out_plus = n_plus.tanh()

    x_minus = Value(2.0 - h)
    n_minus = x_minus * y_val + w_val
    out_minus = n_minus.tanh()

    numerical_grad_x = (out_plus.data - out_minus.data) / (2 * h)

    print(f"Analytical gradient: {analytic_grad_x:.6f}")
    print(f"Numerical gradient:  {numerical_grad_x:.6f}")
    print(f"Difference:          {abs(analytic_grad_x - numerical_grad_x):.2e}")

gradient_check()
```

## 使用它

在PyTorch中，自动微分是自动的：

```python
import torch

x1 = torch.tensor([2.0], requires_grad=True)
x2 = torch.tensor([0.0], requires_grad=True)
w1 = torch.tensor([-3.0], requires_grad=True)
w2 = torch.tensor([1.0], requires_grad=True)
b = torch.tensor([6.8817])

# 前向传递
n = x1 * w1 + x2 * w2 + b
o = torch.tanh(n)

# 后向传递
o.backward()

print(f"x1.grad = {x1.grad.item()}")
print(f"w1.grad = {w1.grad.item()}")
```

PyTorch构建计算图，自动计算梯度。你刚刚从零开始构建了那个引擎。

## 练习

1. 实现 `Value.__radd__` 和 `Value.__rmul__` 以支持 `2 + Value(3)` 之类的操作
2. 添加 `Value.log()` 和 `Value.softmax()` 操作
3. 在MNIST上训练一个更大的网络（784输入，128隐藏，10输出）
4. 实现一个 `SGD` 优化器类，封装参数更新逻辑

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 链式法则 | "乘以导数" | 微分复合函数：df/dx = df/dg * dg/dx |
| 计算图 | "操作图" | 操作的有向无环图，数据向前流动，梯度向后流动 |
| 反向传播 | "反向模式自动微分" | 从输出到输入通过计算图应用链式法则 |
| 自动微分 | "自动求导" | 机械地精确计算导数，无需数值近似 |
| 前向模式 | "向前传播导数" | 从输入开始，将导数向前推送 |
| 反向模式 | "向后传播梯度" | 从输出开始，将梯度向后推送 |
| 梯度检查 | "数值验证" | 与数值导数比较以验证自动微分正确性 |
| 局部导数 | "节点导数" | 单个操作对其直接输入的导数 |