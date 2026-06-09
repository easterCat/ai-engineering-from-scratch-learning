# 扩展：分布式训练、FSDP、DeepSpeed

> 你的124M模型在单个GPU上训练。现在试试70亿参数。模型放不进内存。数据在单台机器上需要几周时间。在大规模下，分布式训练不是可选的。它是唯一的前进道路。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段10，第04课（预训练Mini GPT）
**时间：** ~120分钟

## 学习目标

- 解释三种类型的并行性（数据、张量、流水线）以及根据模型和集群规模何时需要每种
- 使用PyTorch DDP实现数据并行训练，在多个GPU之间进行梯度同步
- 计算给定模型大小的内存预算（权重 + 优化器状态 + 梯度 + 激活值）以确定最小硬件
- 配置FSDP或DeepSpeed ZeRO阶段，在GPU之间分片模型状态，以容纳超过单GPU内存的模型

## 问题描述

一个70亿参数的模型仅权重就需要14GB（FP16）。Adam优化器为每个参数存储两个额外的副本（一阶和二阶矩估计）。这又是28GB。反向传播期间的梯度再增加14GB。在存储任何激活值之前，你已经使用了56GB。

NVIDIA A100有80GB内存。

80GB中使用了56GB。剩下24GB用于激活值——前向传播期间计算的中间值，必须保持以进行反向传播。对于2048个令牌序列和4096维模型，单层激活值使用约64MB。32层需要每样本2GB。批大小为8需要16GB。你有24GB。批大小为12就会爆炸。

现在试试700亿参数。仅权重：FP16中140GB。放不进一个GPU。你至少需要2个A100（2 x 80GB = 160GB）才能容纳权重。加上优化器状态和梯度，你需要更多：至少3个GPU，实际上根据分片策略需要8-16个。

Llama 3 405B在16,384个NVIDIA H100 GPU上训练。训练运行估计花费了1亿美元的计算成本。DeepSeek V3通过巧妙的架构设计（混合专家意味着每个令牌只有部分参数激活）和训练效率，以大约560万美元训练了一个可比的模型。

本课涵盖使大规模训练成为可能的四种策略：数据并行、张量并行、流水线并行和全分片数据并行。你将在纯Python中模拟每一种，以在接触分布式训练框架之前理解其机制。

## 核心概念

### 为什么需要分布式

这是真实模型的内存数学。每个数字都是计算的，不是估算的。

| 模型 | 参数 | 权重(FP16) | Adam状态 | 梯度(FP16) | 总计(不含激活) |
|------|------|------------|----------|------------|----------------|
| GPT-2 Small | 124M | 248 MB | 992 MB | 248 MB | 1.5 GB |
| Llama 3 8B | 8B | 16 GB | 64 GB | 16 GB | 96 GB |
| Llama 3 70B | 70B | 140 GB | 560 GB | 140 GB | 840 GB |
| Llama 3 405B | 405B | 810 GB | 3,240 GB | 810 GB | 4,860 GB |

"Adam状态"列是关键。Adam为每个参数存储运行平均值(m)和运行方差(v)，都是FP32格式。对于70B模型，这是70B x 4字节 x 2 = 560GB。仅优化器就需要7个A100。

单个H100有80GB。Llama 3 405B至少需要61个H100来容纳权重、优化器和梯度。加上激活值，数量会进一步增长。Meta使用了16,384个GPU不是因为他们想要——而是因为他们必须。

### 数据并行

最简单的分布式策略。将整个模型复制到N个GPU。将每个训练批次分成N个相等的部分。每个GPU在其数据分片上运行前向和反向传播。反向传播后，在所有GPU之间平均梯度。每个GPU使用相同的平均梯度更新其权重副本，保持所有副本同步。

**优点：** 线性吞吐量扩展。N个GPU每步处理N倍的数据。通信仅限于梯度平均，与计算重叠。

**缺点：** 每个GPU持有模型、优化器状态和梯度的完整副本。对于70B模型，每个GPU需要840GB。数据并行不减少每个GPU的内存。它只减少训练时间。

**数学：** 有效批大小 = 每GPU批大小 x N。对于N=64个GPU，每GPU批大小为16，有效批大小为1,024。Llama 3每步使用1600万个令牌的有效批大小。

```mermaid
graph TD
    subgraph DataParallel["数据并行 (N=4 GPU)"]
        B["完整批次\n(1024样本)"] --> S["分割"]
        S --> G1["GPU 1\n完整模型副本\n256样本"]
        S --> G2["GPU 2\n完整模型副本\n256样本"]
        S --> G3["GPU 3\n完整模型副本\n256样本"]
        S --> G4["GPU 4\n完整模型副本\n256样本"]
        G1 --> AR["AllReduce\n平均梯度"]
        G2 --> AR
        G3 --> AR
        G4 --> AR
        AR --> U["更新\n(所有GPU相同)"]
    end

    style B fill:#1a1a2e,stroke:#e94560,color:#fff
    style G1 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style G2 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style G3 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style G4 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style AR fill:#1a1a2e,stroke:#51cf66,color:#fff
    style U fill:#1a1a2e,stroke:#51cf66,color:#fff
```

### 张量并行

将单个层拆分到多个GPU。单个矩阵乘法被分配给多个GPU，每个GPU计算结果的一部分。

考虑前馈层中形状为(8192, 8192)的权重矩阵。使用4路张量并行，每个GPU持有(8192, 2048)的分片。每个GPU将其输入乘以其分片，产生部分结果。部分结果被组合（通过all-reduce或all-gather）以产生完整输出。

**优点：** 减少每个GPU的模型权重内存。70B模型拆分到8个GPU意味着每个GPU持有约87.5亿参数的权重。

**缺点：** 需要每个层之后的快速GPU间通信。每个矩阵乘法后的all-reduce增加了延迟。这在NVLink（同一节点上GPU之间900 GB/s）下效果很好，但在通过InfiniBand连接的节点之间效果较差（400 Gb/s，约50 GB/s）。张量并行几乎总是限制在单个节点内（8个GPU）。

**实际使用：** Megatron-LM开创了张量并行。Llama 3 405B在每个节点内使用8路张量并行。

### 流水线并行

按层拆分模型。GPU 1运行第1-8层。GPU 2运行第9-16层。GPU 3运行第17-24层。GPU 4运行第25-32层。数据流经流水线：GPU 1计算其层并将激活值发送给GPU 2，GPU 2计算其层并发送给GPU 3，依此类推。

**优点：** GPU之间通信最少——只有层边界的激活值，与梯度或权重相比很小。因为带宽要求低，可以跨节点工作。

**缺点：** 流水线气泡。当GPU 4在微批次1上计算前向传播时，GPU 1、2和3空闲（它们已经转发了它们的部分）。在反向传播期间，模式反转。使用简单的流水线，GPU利用率只有1/N（N个流水线阶段）。

## Build It

### Step 1: 数据并行模拟

```python
import numpy as np

def simulate_data_parallel(model_weights, data, num_gpus):
    """模拟数据并行训练。"""
    # 将数据分割到GPU
    chunks = np.array_split(data, num_gpus)
    
    gradients = []
    for i in range(num_gpus):
        # 每个GPU前向传播其分片
        grad = forward_backward(model_weights, chunks[i])
        gradients.append(grad)
    
    # 平均梯度
    avg_gradient = np.mean(gradients, axis=0)
    
    # 所有GPU使用相同梯度更新
    updated_weights = model_weights - 0.01 * avg_gradient
    return updated_weights
```

### Step 2: 内存计算

```python
def calculate_memory_budget(model_params, seq_len, batch_size):
    """计算训练内存预算。"""
    # 权重 (FP16)
    weights_bytes = model_params * 2
    
    # Adam状态 (FP32)
    adam_bytes = model_params * 4 * 2  # 一阶和二阶矩
    
    # 梯度 (FP16)
    gradients_bytes = model_params * 2
    
    # 激活值 (近似)
    activations_bytes = batch_size * seq_len * 4096 * 4 * 32  # 假设值
    
    total_bytes = weights_bytes + adam_bytes + gradients_bytes + activations_bytes
    return {
        'weights_gb': weights_bytes / (1024**3),
        'adam_gb': adam_bytes / (1024**3),
        'gradients_gb': gradients_bytes / (1024**3),
        'activations_gb': activations_bytes / (1024**3),
        'total_gb': total_bytes / (1024**3)
    }
```

## Use It

运行内存计算：

```python
# 7B模型
budget = calculate_memory_budget(
    model_params=7e9,
    seq_len=2048,
    batch_size=8
)
print(f"7B模型内存预算:")
print(f"  权重: {budget['weights_gb']:.1f} GB")
print(f"  Adam状态: {budget['adam_gb']:.1f} GB")
print(f"  梯度: {budget['gradients_gb']:.1f} GB")
print(f"  激活值: {budget['activations_gb']:.1f} GB")
print(f"  总计: {budget['total_gb']:.1f} GB")
```

## Ship It

本课创建了分布式训练策略的模拟器。查看`outputs/skill-distributed-training.md`获取可重复使用的技能。

## Exercises

1. **简单：** 实现张量并行模拟，将矩阵乘法拆分到多个"GPU"
2. **中等：** 实现流水线并行模拟，计算流水线气泡率
3. **困难：** 实现FSDP模拟，展示内存如何随GPU数量减少

## Further Reading

- [PyTorch DDP](https://pytorch.org/docs/stable/nn.html#torch.nn.parallel.DistributedDataParallel)
- [FSDP](https://pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel/)
- [DeepSpeed ZeRO](https://www.deepspeed.ai/tutorials/zero/)
- [Megatron-LM](https://arxiv.org/abs/1909.08053)