# 张量操作

> 张量是数据和深度学习之间的通用语言。每张图像、每个句子、每个梯度都流经它们。

**类型：** Build
**语言：** Python
**前置要求：** 阶段1，课程01（线性代数直觉）、02（向量、矩阵与操作）
**时间：** ~90分钟

## 学习目标

- 从零开始实现一个张量类，包含形状、步幅、重塑、转置和逐元素操作
- 应用广播规则对不同形状的张量进行操作而不复制数据
- 编写点积、矩阵乘法、外积和批量操作的einsum表达式
- 追踪多头注意力中每一步的确切张量形状

## 问题

你构建一个transformer。前向传递看起来很干净。你运行它得到：`RuntimeError: mat1 and mat2 shapes cannot be multiplied (32x768 and 512x768)`。你盯着形状。你尝试转置。现在它说`Expected 4D input (got 3D input)`。你添加一个unsqueeze。其他东西坏了。

形状错误是深度学习代码中最常见的错误。它们在概念上并不难——每个操作都有一个形状契约——但它们增长很快。一个transformer有数十个重塑、转置和广播链接在一起。一个错误的轴，错误就会级联。更糟的是，有些形状错误根本不抛出错误。它们通过沿错误维度广播或沿错误轴求和来静默地产生垃圾数据。

矩阵处理两组事物之间的成对关系。真实数据不适合两个维度。一批32个224x224的RGB图像是一个4D张量：`(32, 3, 224, 224)`。具有12个头的自注意力也是4D：`(batch, heads, seq_len, head_dim)`。你需要一个推广到任意维度数的数据结构，其操作在所有维度上干净地组合。这个结构就是张量。掌握它的操作，形状错误就变得容易调试。

## 概念

### 什么是张量

张量是具有统一数据类型的多维数字数组。维度数是**秩**（或**阶**）。每个维度是一个**轴**。**形状**是列出每个轴大小的元组。

```mermaid
graph LR
    S["标量<br/>秩0<br/>形状: ()"] --> V["向量<br/>秩1<br/>形状: (3,)"]
    V --> M["矩阵<br/>秩2<br/>形状: (2,3)"]
    M --> T3["3D张量<br/>秩3<br/>形状: (2,2,2)"]
    T3 --> T4["4D张量<br/>秩4<br/>形状: (B,C,H,W)"]
```

总元素 = 所有大小的乘积。形状`(2, 3, 4)`包含`2 * 3 * 4 = 24`个元素。

### 深度学习中的张量形状

不同的数据类型按惯例映射到特定的张量形状。

```mermaid
graph TD
    subgraph Vision
        V1["(B, C, H, W)<br/>32, 3, 224, 224"]
    end
    subgraph NLP
        N1["(B, T, D)<br/>16, 128, 768"]
    end
    subgraph Attention
        A1["(B, H, T, D)<br/>16, 12, 128, 64"]
    end
    subgraph Weights
        W1["Linear: (out, in)<br/>Conv2D: (out_c, in_c, kH, kW)<br/>Embedding: (vocab, dim)"]
    end
```

PyTorch使用NCHW（通道优先）。TensorFlow默认为NHWC（通道最后）。不匹配的布局会导致静默减速或错误。

### 内存布局如何工作

内存中的2D数组是字节的1D序列。**步幅**告诉你沿每个轴移动一步需要跳过多少元素。

```mermaid
graph LR
    subgraph "行优先（C顺序）"
        R["a b c d e f<br/>步幅: (3, 1)"]
    end
    subgraph "列优先（F顺序）"
        C["a d b e c f<br/>步幅: (1, 2)"]
    end
```

转置不移动数据。它交换步幅，使张量**非连续**——一行的元素在内存中不再相邻。

### 广播规则

广播允许你对不同形状的张量进行操作而不复制数据。从右对齐形状。当两个维度相等或一个为1时，它们是兼容的。较少维度在左侧用1填充。

```
张量 A:     (8, 1, 6, 1)
张量 B:        (7, 1, 5)
填充后的 B:     (1, 7, 1, 5)
结果:       (8, 7, 6, 5)
```

### Einsum：通用张量操作

爱因斯坦求和用字母标记每个轴。输入中但不在输出中的轴被求和。两者中的轴被保留。

```mermaid
graph LR
    subgraph "matmul: ik,kj -> ij"
        A["A(I,K)"] --> |"对k求和"| C["C(I,J)"]
        B["B(K,J)"] --> |"对k求和"| C
    end
```

常用模式：
```
矩阵乘法:   ij,jk -> ik
点积:       i,i -> ()  
外积:       i,j -> ij
转置:       ij -> ji
迹:         ii -> ()
```

### 步幅和非连续张量

步幅告诉你内存中元素之间的距离。转置交换步幅，使张量非连续。

```python
import numpy as np

# 创建连续张量
x = np.array([[1, 2, 3], [4, 5, 6]])
print(f"形状: {x.shape}, 步幅: {x.strides}")  # (2, 3), (12, 4) 对于int64

# 转置使它非连续
y = x.T
print(f"形状: {y.shape}, 步幅: {y.strides}")  # (3, 2), (4, 12)
print(f"连续: {y.flags['C_CONTIGUOUS']}")  # False
```

### 视图 vs 副本

**视图：** 共享内存，不同解释。更快，节省内存。
**副本：** 独立内存，相同数据。更安全，但更慢。

```python
# 视图
x = np.array([1, 2, 3, 4, 5, 6])
y = x.reshape(2, 3)  # 视图
y[0, 0] = 99
print(x[0])  # 99 - x也改变了

# 副本
z = x.copy()  # 副本
z[0] = 0
print(x[0])  # 99 - x没有改变
```

### 批量操作

批量维度通常放在前面。矩阵乘法可以批量进行。

```
批量矩阵乘法: (B, M, K) @ (B, K, N) -> (B, M, N)
每个批次独立处理。
```

### 转置和排列

转置交换两个轴。排列可以任意重排轴。

```python
# 转置
x = np.random.randn(2, 3, 4)
y = x.transpose(2, 0, 1)  # 轴0,1,2 -> 2,0,1
print(f"原始形状: {x.shape}")  # (2, 3, 4)
print(f"转置后形状: {y.shape}")  # (4, 2, 3)

# PyTorch等价
# y = x.permute(2, 0, 1)
```

## 构建它

### 步骤1：从零开始的张量类

```python
class Tensor:
    def __init__(self, data):
        if isinstance(data, list):
            self.data = data
            self.shape = self._compute_shape(data)
        else:
            self.data = data
            self.shape = data.shape

    def _compute_shape(self, data):
        shape = []
        current = data
        while isinstance(current, list):
            shape.append(len(current))
            current = current[0] if current else []
        return tuple(shape)

    def __repr__(self):
        return f"Tensor(shape={self.shape}, data={self.data})"

    def reshape(self, new_shape):
        """重塑张量"""
        # 简单实现：展平然后重塑
        flat = self._flatten()
        return self._reshape_flat(flat, new_shape)

    def _flatten(self):
        """展平张量"""
        result = []
        self._flatten_recursive(self.data, result)
        return result

    def _flatten_recursive(self, data, result):
        if isinstance(data[0], list):
            for item in data:
                self._flatten_recursive(item, result)
        else:
            result.extend(data)

    def _reshape_flat(self, flat_data, shape):
        """从展平数据重塑"""
        if len(shape) == 1:
            return Tensor(flat_data[:shape[0]])

        size = shape[0]
        inner_size = 1
        for s in shape[1:]:
            inner_size *= s

        result = []
        for i in range(size):
            start = i * inner_size
            end = start + inner_size
            inner = flat_data[start:end]
            result.append(self._reshape_flat(inner, shape[1:]).data)

        return Tensor(result)

    def transpose(self, axes=None):
        """转置张量"""
        if axes is None:
            axes = list(range(len(self.shape)))[::-1]

        # 简化实现
        return self._transpose_recursive(self.data, axes)

    def _transpose_recursive(self, data, axes):
        # 这是一个简化的实现
        # 实际实现更复杂
        return data

# 测试
t = Tensor([[1, 2, 3], [4, 5, 6]])
print(f"张量: {t}")
print(f"形状: {t.shape}")

# 展平
flat = t._flatten()
print(f"展平: {flat}")

# 重塑
reshaped = t.reshape((3, 2))
print(f"重塑后: {reshaped}")
```

### 步骤2：广播实现

```python
def broadcast_tensors(a, b):
    """广播两个张量"""
    # 假设a和b是numpy数组
    return np.broadcast_arrays(a, b)

def add_broadcast(a, b):
    """广播加法"""
    a_broadcast, b_broadcast = broadcast_tensors(a, b)
    return a_broadcast + b_broadcast

# 测试
a = np.array([[1, 2, 3], [4, 5, 6]])  # (2, 3)
b = np.array([10, 20, 30])  # (3,)

result = add_broadcast(a, b)
print(f"a形状: {a.shape}")
print(f"b形状: {b.shape}")
print(f"结果形状: {result.shape}")
print(f"结果:\n{result}")
```

### 步骤3：Einsum实现

```python
def einsum_simple(equation, *tensors):
    """简化的einsum实现"""
    # 解析方程
    inputs, output = equation.split('->')
    input_indices = [list(idx.strip()) for idx in inputs.split(',')]

    # 这是一个非常简化的版本
    # 实际实现需要处理广播、求和等
    print(f"Einsum: {equation}")
    print(f"输入索引: {input_indices}")
    print(f"输出索引: {list(output)}")

    # 对于简单的矩阵乘法
    if equation == 'ij,jk->ik':
        return np.dot(tensors[0], tensors[1])

    return None

# 测试
A = np.random.randn(3, 4)
B = np.random.randn(4, 5)

result = einsum_simple('ij,jk->ik', A, B)
if result is not None:
    print(f"结果形状: {result.shape}")
```

### 步骤4：多头注意力形状追踪

```python
import numpy as np

def multi_head_attention_shapes(batch_size, seq_len, d_model, num_heads):
    """追踪多头注意力中的形状"""
    head_dim = d_model // num_heads

    print("多头注意力形状追踪:")
    print(f"输入: (batch={batch_size}, seq_len={seq_len}, d_model={d_model})")

    # Q, K, V投影
    print(f"\n1. Q, K, V投影:")
    print(f"   权重: (d_model={d_model}, 3*d_model={3*d_model})")
    print(f"   QKV: (batch={batch_size}, seq_len={seq_len}, 3*d_model={3*d_model})")

    # 重塑为多头
    print(f"\n2. 重塑为多头:")
    print(f"   Q: (batch={batch_size}, num_heads={num_heads}, seq_len={seq_len}, head_dim={head_dim})")
    print(f"   K: (batch={batch_size}, num_heads={num_heads}, seq_len={seq_len}, head_dim={head_dim})")
    print(f"   V: (batch={batch_size}, num_heads={num_heads}, seq_len={seq_len}, head_dim={head_dim})")

    # 注意力分数
    print(f"\n3. 注意力分数 Q @ K^T:")
    print(f"   Q @ K^T: (batch={batch_size}, num_heads={num_heads}, seq_len={seq_len}, seq_len={seq_len})")

    # Softmax
    print(f"\n4. Softmax:")
    print(f"   注意力权重: (batch={batch_size}, num_heads={num_heads}, seq_len={seq_len}, seq_len={seq_len})")

    # 注意力输出
    print(f"\n5. 注意力 @ V:")
    print(f"   输出: (batch={batch_size}, num_heads={num_heads}, seq_len={seq_len}, head_dim={head_dim})")

    # 重塑回
    print(f"\n6. 重塑回:")
    print(f"   输出: (batch={batch_size}, seq_len={seq_len}, d_model={d_model})")

    # 输出投影
    print(f"\n7. 输出投影:")
    print(f"   权重: (d_model={d_model}, d_model={d_model})")
    print(f"   输出: (batch={batch_size}, seq_len={seq_len}, d_model={d_model})")

# 测试
multi_head_attention_shapes(batch_size=32, seq_len=128, d_model=768, num_heads=12)
```

## 使用它

```python
import torch
import torch.nn as nn

# PyTorch张量操作
x = torch.randn(2, 3, 4)
print(f"形状: {x.shape}")

# 重塑
y = x.reshape(2, 12)
print(f"重塑后: {y.shape}")

# 转置
z = x.transpose(0, 1)
print(f"转置后: {z.shape}")

# 广播
a = torch.randn(2, 3)
b = torch.randn(3,)
c = a + b
print(f"广播后: {c.shape}")

# Einsum
A = torch.randn(3, 4)
B = torch.randn(4, 5)
C = torch.einsum('ij,jk->ik', A, B)
print(f"Einsum结果: {C.shape}")
```

## 练习

1. 实现一个支持广播的张量加法
2. 实现批量矩阵乘法
3. 追踪Transformer编码器块中每一步的形状
4. 实现一个简单的自动微分张量

## 关键术语

| 术语 | 人们怎么说 | 它实际意味着什么 |
|------|----------------|----------------------|
| 张量 | "多维数组" | 具有统一数据类型的多维数字数组 |
| 形状 | "维度大小" | 列出每个轴大小的元组 |
| 步幅 | "内存步长" | 沿每个轴移动一步需要跳过的元素数 |
| 广播 | "自动扩展" | 对不同形状的张量进行操作而不复制数据 |
| 转置 | "轴交换" | 交换张量的轴 |
| 重塑 | "形状改变" | 改变张量形状而不改变数据 |
| 视图 | "共享内存" | 共享底层内存的张量表示 |
| 副本 | "独立内存" | 具有独立内存的张量表示 |
| Einsum | "爱因斯坦求和" | 使用索引符号表示张量操作 |
| 批量维度 | "批次大小" | 通常为张量的第一个维度 |