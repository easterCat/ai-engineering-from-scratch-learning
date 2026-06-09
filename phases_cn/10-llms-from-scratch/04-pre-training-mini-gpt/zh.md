# 预训练Mini GPT（124M参数）

> GPT-2 Small有1.24亿参数。那是12个transformer层，12个注意力头，768维嵌入。你可以在单个GPU上用几个小时从零开始训练它。大多数人从未这样做过。他们使用预训练检查点。但如果你不自己训练一个，你实际上并不理解你正在构建产品所基于的模型内部发生了什么。

**类型：** 构建
**语言：** Python（带numpy）
**前置课程：** 阶段10，第01-03课（分词器，构建分词器，数据管道）
**时间：** ~120分钟

## 学习目标

- 从零开始实现完整的GPT-2架构（124M参数）：令牌嵌入、位置嵌入、transformer块和语言模型头
- 使用带交叉熵损失的下一个令牌预测在文本语料库上训练GPT模型
- 实现带温度采样和top-k/top-p过滤的自回归文本生成
- 监控训练损失曲线并验证模型学习连贯的语言模式

## 问题描述

你知道transformer是什么。你看过图表。你能背诵"attention is all you need"并在白板上画出标有"Multi-Head Attention"的方框。

这些都不意味着你理解当模型生成文本时发生了什么。

GPT-2 Small有124,438,272个参数（带权重绑定）。每一个都是通过运行训练循环设置的：前向传播，计算损失，反向传播，更新权重。12个transformer块。每个块12个注意力头。768维嵌入空间。50,257个令牌的词汇表。每次模型生成一个令牌，所有1.24亿参数都参与单个矩阵乘法链，该链接受令牌ID序列并产生下一个令牌的概率分布。

如果你从未自己构建过这个，你就是在使用黑盒。你可以使用API。你可以微调。但当出现问题时——当模型产生幻觉时，当它重复自己时，当它拒绝遵循指令时——你没有*为什么*的心理模型。

本课从零开始构建GPT-2 Small。不是在PyTorch中。是在numpy中。每个矩阵乘法都是可见的。每个梯度都是由你的代码计算的。你将确切地看到1.24亿个数字如何密谋预测下一个词。

## 核心概念

### GPT架构

GPT是一个自回归语言模型。"自回归"意味着它一次生成一个令牌，每个令牌都以所有先前的令牌为条件。架构是transformer解码器块的堆叠。

这是从令牌ID到下一个令牌概率的完整计算图：

1. 令牌ID输入。形状：(batch_size, seq_len)
2. 令牌嵌入查找。每个ID映射到一个768维向量。形状：(batch_size, seq_len, 768)
3. 位置嵌入查找。每个位置（0, 1, 2, ...）映射到一个768维向量。相同形状
4. 添加令牌嵌入 + 位置嵌入
5. 通过12个transformer块
6. 最终层归一化
7. 线性投影到词汇表大小。形状：(batch_size, seq_len, vocab_size)
8. Softmax获取概率

这就是整个模型。没有卷积。没有循环。只有嵌入、注意力、前馈网络和层归一化堆叠12次。

```mermaid
graph TD
    A["令牌ID\n(batch, seq_len)"] --> B["令牌嵌入\n(batch, seq_len, 768)"]
    B --> C["位置嵌入\n(batch, seq_len, 768)"]
    C --> D["嵌入相加\n(batch, seq_len, 768)"]
    D --> E["Transformer块 x12\n(batch, seq_len, 768)"]
    E --> F["层归一化\n(batch, seq_len, 768)"]
    F --> G["线性投影\n(batch, seq_len, vocab_size)"]
    G --> H["Softmax概率\n(batch, seq_len, vocab_size)"]

    style A fill:#1a1a2e,stroke:#e94560,color:#fff
    style B fill:#1a1a2e,stroke:#e94560,color:#fff
    style C fill:#1a1a2e,stroke:#e94560,color:#fff
    style D fill:#1a1a2e,stroke:#e94560,color:#fff
    style E fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#1a1a2e,stroke:#e94560,color:#fff
    style G fill:#1a1a2e,stroke:#e94560,color:#fff
    style H fill:#1a1a2e,stroke:#e94560,color:#fff
```

## Build It

### Step 1: 令牌嵌入

将令牌ID转换为密集向量。

```python
import numpy as np

class TokenEmbedding:
    def __init__(self, vocab_size, d_model):
        self.vocab_size = vocab_size
        self.d_model = d_model
        # Xavier初始化
        self.W = np.random.randn(vocab_size, d_model) * np.sqrt(2.0 / (vocab_size + d_model))
    
    def forward(self, token_ids):
        # token_ids: (batch_size, seq_len)
        return self.W[token_ids]  # (batch_size, seq_len, d_model)
```

### Step 2: 位置嵌入

学习位置表示。

```python
class PositionalEmbedding:
    def __init__(self, max_len, d_model):
        self.max_len = max_len
        self.d_model = d_model
        self.W = np.random.randn(max_len, d_model) * np.sqrt(2.0 / (max_len + d_model))
    
    def forward(self, seq_len):
        # 返回前seq_len个位置嵌入
        return self.W[:seq_len]  # (seq_len, d_model)
```

### Step 3: 多头注意力

Transformer的核心。

```python
def softmax(x, axis=-1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / e_x.sum(axis=axis, keepdims=True)

def scaled_dot_product_attention(Q, K, V, mask=None):
    # Q, K, V: (batch, heads, seq_len, d_k)
    d_k = Q.shape[-1]
    scores = np.matmul(Q, K.transpose(-2, -1)) / np.sqrt(d_k)
    
    if mask is not None:
        scores = np.where(mask == 0, -1e9, scores)
    
    weights = softmax(scores, axis=-1)
    return np.matmul(weights, V)

class MultiHeadAttention:
    def __init__(self, d_model, num_heads):
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # 初始化Q, K, V投影矩阵
        scale = np.sqrt(2.0 / (d_model + self.d_k))
        self.W_Q = np.random.randn(d_model, d_model) * scale
        self.W_K = np.random.randn(d_model, d_model) * scale
        self.W_V = np.random.randn(d_model, d_model) * scale
        self.W_O = np.random.randn(d_model, d_model) * scale
    
    def forward(self, x, mask=None):
        batch, seq_len, _ = x.shape
        
        # 线性投影
        Q = np.matmul(x, self.W_Q).reshape(batch, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        K = np.matmul(x, self.W_K).reshape(batch, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        V = np.matmul(x, self.W_V).reshape(batch, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        
        # 注意力
        attn_output = scaled_dot_product_attention(Q, K, V, mask)
        
        # 重塑并投影
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(batch, seq_len, self.d_model)
        return np.matmul(attn_output, self.W_O)
```

### Step 4: Transformer块

完整的transformer块。

```python
class TransformerBlock:
    def __init__(self, d_model, num_heads, d_ff):
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)
    
    def forward(self, x, mask=None):
        # 自注意力 + 残差
        attn_output = self.attention.forward(self.ln1.forward(x), mask)
        x = x + attn_output
        
        # 前馈 + 残差
        ffn_output = self.ffn.forward(self.ln2.forward(x))
        x = x + ffn_output
        
        return x
```

## Use It

训练一个小型GPT模型：

```python
# 模型配置
vocab_size = 50257
d_model = 768
num_heads = 12
num_layers = 12
d_ff = 3072
max_len = 1024

# 创建模型
class MiniGPT:
    def __init__(self):
        self.token_emb = TokenEmbedding(vocab_size, d_model)
        self.pos_emb = PositionalEmbedding(max_len, d_model)
        self.blocks = [TransformerBlock(d_model, num_heads, d_ff) for _ in range(num_layers)]
        self.ln_final = LayerNorm(d_model)
        self.head = np.random.randn(d_model, vocab_size) * np.sqrt(2.0 / (d_model + vocab_size))
    
    def forward(self, token_ids):
        batch, seq_len = token_ids.shape
        
        # 嵌入
        x = self.token_emb.forward(token_ids) + self.pos_emb.forward(seq_len)
        
        # Transformer块
        for block in self.blocks:
            x = block.forward(x)
        
        # 最终层归一化
        x = self.ln_final.forward(x)
        
        # 语言模型头
        logits = np.matmul(x, self.head)
        return logits

# 训练循环
model = MiniGPT()
optimizer = Adam(lr=3e-4)

for epoch in range(10):
    for batch in dataloader:
        # 前向传播
        logits = model.forward(batch.input_ids)
        
        # 计算损失（下一个令牌预测）
        shift_logits = logits[:, :-1, :]
        shift_labels = batch.input_ids[:, 1:]
        loss = cross_entropy(shift_logits, shift_labels)
        
        # 反向传播
        grads = compute_gradients(loss, model)
        optimizer.step(grads)
        
    print(f"Epoch {epoch}, Loss: {loss:.4f}")
```

## Ship It

本课程从零构建了一个完整的GPT-2 Small。查看`outputs/skill-mini-gpt.md`获取可重复使用的技能。

## Exercises

1. **简单：** 添加学习率调度器（余弦退火）
2. **中等：** 实现KV缓存以加速自回归生成
3. **困难：** 扩展到GPT-2 Medium（355M参数）并比较训练动态