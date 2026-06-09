# 使用 LoRA 和 QLoRA 进行微调

> 完全微调一个 7B 模型需要 56GB 显存。你没有这么多显存。大多数公司也没有。LoRA 让你用不到 1% 的参数在 6GB 显存下微调同一个模型。这不是妥协——在大多数任务上它能达到完全微调的质量。整个开源微调生态系统都建立在这一个技巧上。

**类型：** 实践
**语言：** Python
**先决条件：** 第10阶段，第06课（指令微调/SFT）
**时间：** ~75分钟
**相关课程：** 第10阶段涵盖从零实现SFT/DPO循环。本课程将这些内容与2026年的PEFT工具包（PEFT、TRL、Unsloth、Axolotl、LLaMA-Factory）结合使用。

## 学习目标

- 通过在预训练模型的注意力层中注入低秩适配器矩阵（A和B）来实现LoRA
- 计算LoRA相对于完全微调的参数节省：秩r和维度d_model训练2*r*d参数而不是d^2
- 使用QLoRA（4位量化基础模型+LoRA适配器）在消费级GPU显存内微调模型
- 将LoRA权重合并回基础模型以进行部署，并比较有无适配器时的推理速度

## 问题

你有一个基础模型：Llama 3 8B。你想让它以公司的风格回答客户支持工单。SFT是解决方案。但SFT有成本问题。

完全微调更新模型中的每个参数。Llama 3 8B有80亿参数。在fp16下，每个参数需要2字节。仅加载权重就需要16GB显存。训练期间，你还需要梯度（16GB）、Adam优化器状态（动量和方差需要32GB）和激活值。总计：单个8B模型大约需要56GB显存。

A100 80GB勉强能放下。云服务商上两个A100每小时需要3-4美元。在50,000个样本上训练3个epoch需要6-10小时。每次实验需要30-40美元。运行10次实验来调整超参数，你在部署前就已经花了400美元。

将其扩展到Llama 3 70B，数字变得荒谬。仅权重就需要140GB。你需要一个集群。每次实验需要100多美元。

还有一个更深层次的问题。完全微调修改模型中的每个权重。如果你在客户支持数据上微调，你可能会降低模型的通用能力。这被称为灾难性遗忘。模型在你的任务上变得更好，但在其他所有事情上都变差了。

你需要一种训练更少参数、使用更少内存且不会破坏模型现有知识的方法。

## 概念

### LoRA：低秩适应

微软的Edward Hu和同事在2021年6月发表了LoRA论文。论文的洞察：微调期间的权重更新具有低固有秩。你不需要更新4096x4096权重矩阵中的所有1670万参数。更新中的有用信息可以通过秩为16或32的矩阵来捕获。

以下是数学原理。标准线性层计算：

```
y = Wx
```

其中W是d_out x d_in矩阵。对于4096x4096的注意力投影，那是16,777,216个参数。

LoRA冻结W并添加低秩分解：

```
y = Wx + BAx
```

其中B是(d_out x r)，A是(r x d_in)。秩r远小于d——通常为8、16或32。

对于4096x4096层中的r=16：
- 原始参数：4096 x 4096 = 16,777,216
- LoRA参数：(4096 x 16) + (16 x 4096) = 65,536 + 65,536 = 131,072
- 减少：131,072 / 16,777,216 = 0.78%

你训练0.78%的参数，获得95-100%的质量。

```mermaid
graph LR
    X["输入 x"] --> W["冻结的 W (d x d)"]
    X --> A["A (r x d)"]
    A --> B["B (d x r)"]
    W --> Plus["+ (合并)"]
    B --> Plus
    Plus --> Y["输出 y"]

    style W fill:#1a1a2e,stroke:#e94560,color:#fff
    style A fill:#0f3460,stroke:#16213e,color:#fff
    style B fill:#0f3460,stroke:#16213e,color:#fff
```

A用随机高斯初始化。B初始化为零。这意味着LoRA的贡献从零开始——模型从其原始行为开始训练，逐渐学习适应。

### 缩放因子：Alpha

LoRA引入了一个缩放因子alpha，控制低秩更新对输出的影响程度：

```
y = Wx + (alpha / r) * BAx
```

当alpha = r时，缩放为1x。当alpha = 2r（常见默认值）时，缩放为2x。这个超参数独立于基础学习率，控制LoRA路径的学习率。

实用指南：
- alpha = 2 * rank是社区惯例（原始论文在大多数实验中使用alpha = rank）
- alpha = rank给出1x缩放，保守但稳定
- 更高的alpha意味着每步更大的更新，可以加速收敛或导致不稳定

### 应用LoRA的位置

一个Transformer有许多线性层。你不需要给所有层都添加LoRA。原始论文测试了不同的组合：

| 目标层 | 可训练参数 (7B) | 质量 |
|--------------|----------------------|---------|
| 仅q_proj | 4.7M | 良好 |
| q_proj + v_proj | 9.4M | 更好 |
| q_proj + k_proj + v_proj + o_proj | 18.9M | 注意力最佳 |
| 所有线性层（注意力+MLP） | 37.7M | 收益递减，2倍参数 |

大多数任务的甜蜜点：q_proj + v_proj。这针对自注意力中的查询和值投影，控制模型关注什么以及提取什么信息。添加MLP层对代码生成等复杂任务有帮助，但对简单任务来说参数数量翻倍而收益递减。

### 秩选择

秩r控制适应的表达能力：

| 秩 | 可训练参数（每层） | 最佳用途 |
|------|---------------------------|----------|
| 4 | 32,768 | 简单分类、情感分析 |
| 8 | 65,536 | 单领域问答、摘要 |
| 16 | 131,072 | 多领域任务、指令遵循 |
| 32 | 262,144 | 复杂推理、代码生成 |
| 64 | 524,288 | 大多数任务收益递减 |
| 128 | 1,048,576 | 很少有必要 |

Hu等人表明，r=4已经能捕获简单任务的大部分适应。r=8和r=16是实践中最常用的选择。超过r=64很少能提高质量，并开始失去LoRA的内存优势。

### QLoRA：4位量化 + LoRA

华盛顿大学的Tim Dettmers和同事在2023年5月发表了QLoRA论文。核心思想：将冻结的基础模型量化到4位精度，然后在上面附加fp16的LoRA适配器。

这极大地改变了内存方程：

| 方法 | 权重内存 (7B) | 训练内存 (7B) | 所需GPU |
|--------|-------------------|---------------------|-------------|
| 完全微调 (fp16) | 14GB | ~56GB | 1x A100 80GB |
| LoRA (fp16基础) | 14GB | ~18GB | 1x A100 40GB |
| QLoRA (4位基础) | 3.5GB | ~6GB | 1x RTX 3090 24GB |

QLoRA做出了三个技术贡献：

**NF4（Normal Float 4-bit）**：一种专门为神经网络权重设计的新数据类型。神经网络权重大致遵循正态分布。NF4将其16个量化级别放置在标准正态分布的分位数上。这对正态分布数据在信息论上是最优的。它比均匀4位量化（INT4）或标准Float4损失的信息更少。

**双重量化**：量化常数本身也占用内存。每个64个权重的块需要一个fp32缩放因子（4字节）。对于7B模型，这额外需要0.4GB。双重量化将这些常数量化为fp8，将开销减少到0.1GB。虽然小，但会累积起来。

**分页优化器**：训练期间，优化器状态（Adam的动量和方差）可能在长序列上超过GPU内存。分页优化器使用NVIDIA的统一内存在GPU内存耗尽时自动将优化器状态分页到CPU RAM，并在需要时分页回来。这以牺牲一些吞吐量为代价防止OOM崩溃。

### 质量问题

减少参数或量化基础模型会损害质量吗？来自多篇论文的结果：

| 方法 | MMLU (5-shot) | MT-Bench | HumanEval |
|--------|--------------|----------|-----------|
| 完全微调 (Llama 2 7B) | 48.3 | 6.72 | 14.6 |
| LoRA r=16 | 47.9 | 6.68 | 14.0 |
| QLoRA r=16 (NF4) | 47.5 | 6.61 | 13.4 |
| QLoRA r=64 (NF4) | 48.1 | 6.70 | 14.2 |

r=16的LoRA在大多数基准测试上与完全微调相差不到1%。r=16的QLoRA再损失零点几个百分点。r=64的QLoRA在使用少90%内存的情况下基本匹配完全微调。

### 真实世界成本

在50,000个样本（3个epoch）上微调Llama 3 8B：

| 方法 | GPU | 时间 | 成本 |
|--------|-----|------|------|
| 完全微调 | 2x A100 80GB | 8小时 | ~$32 |
| LoRA r=16 | 1x A100 40GB | 4小时 | ~$8 |
| QLoRA r=16 | 1x RTX 4090 24GB | 6小时 | ~$5 |
| QLoRA r=16 (Unsloth) | 1x RTX 4090 24GB | 2.5小时 | ~$2 |
| QLoRA r=16 | 1x T4 16GB | 12小时 | ~$4 |

在单个消费级GPU上使用QLoRA的成本不到一顿午餐。这就是为什么开源权重微调社区在2023年爆发，以及为什么下面每个训练框架在2026年都默认支持QLoRA。

### 2026年PEFT技术栈

| 框架 | 描述 | 选择场景 |
|-----------|-----------|-----------|
| **Hugging Face PEFT** | 规范的LoRA/QLoRA/DoRA/IA3库 | 需要原始控制且训练循环已在`transformers.Trainer`上 |
| **TRL** | HF的反馈强化训练器（SFT、DPO、GRPO、PPO、ORPO） | SFT后需要DPO/GRPO；构建在PEFT之上 |
| **Unsloth** | Triton内核重写的前向/反向传播 | 需要2-5倍加速+一半显存且无精度损失；Llama/Mistral/Qwen系列 |
| **Axolotl** | PEFT + TRL + DeepSpeed + Unsloth的YAML配置包装器 | 需要可重复、版本控制的训练运行 |
| **LLaMA-Factory** | PEFT + TRL的GUI/CLI/API | 需要零代码微调；支持100+模型系列 |
| **torchtune** | 原生PyTorch配方，无`transformers`依赖 | 需要最小依赖且组织已标准化PyTorch |

经验法则：研究用途或一次性实验 → PEFT。可重复的生产管道 → 启用Unsloth内核的Axolotl。一次性原型设计 → LLaMA-Factory。

### 合并适配器

训练后，你有两样东西：冻结的基础模型和一个小的LoRA适配器（通常10-100MB）。你可以：

1. **保持分离**：加载基础模型，然后加载适配器。为不同任务交换适配器。这就是你如何从一个基础模型服务多个微调变体。

2. **永久合并**：计算W' = W + (alpha/r) * BA并将结果保存为新的完整模型。合并后的模型与原始模型大小相同。没有推理开销。没有适配器需要管理。

对于服务多个任务（客户支持适配器、代码适配器、翻译适配器），保持分离。对于部署单个专用模型，合并。

组合多个适配器的高级合并技术：

- **TIES-Merging**（Yadav等人 2023）：修剪小幅度参数，解决符号冲突，然后合并。减少适配器之间的干扰。
- **DARE**（Yu等人 2023）：在合并前随机丢弃适配器参数并重新缩放其余部分。在组合能力方面出奇地有效。
- **任务算术**：简单地添加或减去适配器权重。添加"代码"适配器和"数学"适配器通常会产生一个两者都擅长的模型。

### 何时不进行微调

微调是第三个选择，不是第一个。

**第一：提示工程。** 写一个更好的系统提示。添加少样本示例。使用思维链。这不花钱，只需几分钟。如果提示能达到80%的效果，你可能不需要微调。

**第二：RAG。** 如果模型需要了解你的特定数据（文档、知识库、产品目录），检索比将其烘焙到权重中更便宜且更易维护。参见第06课。

**第三：微调。** 当你需要模型采用无法通过提示实现的特定风格、格式或推理模式时使用。当你需要一致的结构化输出时。当你需要将更大的模型蒸馏到更小的模型时。当延迟很重要且你无法承担少样本提示的额外token时。

```mermaid
graph TD
    Start["需要更好的模型行为？"] --> PE["尝试提示工程"]
    PE -->|"有效"| Done["部署它"]
    PE -->|"不够"| RAG["需要外部知识？"]
    RAG -->|"是"| RAGBuild["构建RAG管道"]
    RAG -->|"不需要，需要风格/格式更改"| FT["使用LoRA/QLoRA微调"]
    RAGBuild -->|"有效"| Done
    RAGBuild -->|"也需要风格更改"| FT
    FT --> Done

    style Start fill:#1a1a2e,stroke:#e94560,color:#fff
    style Done fill:#0f3460,stroke:#16213e,color:#fff
```

## 实践

我们使用纯PyTorch从零实现LoRA。没有库。没有魔法。你将构建LoRA层，注入到模型中，训练它，并将权重合并回去。

### 步骤1：LoRA层

```python
import torch
import torch.nn as nn
import math

class LoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=8, alpha=16):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.A = nn.Parameter(torch.randn(in_features, rank) * (1 / math.sqrt(rank)))
        self.B = nn.Parameter(torch.zeros(rank, out_features))

    def forward(self, x):
        return (x @ self.A @ self.B) * self.scaling
```

A用缩放的随机值初始化。B初始化为零。乘积BA从零开始，所以模型从其原始行为开始。

### 步骤2：包装LoRA的线性层

```python
class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank=8, alpha=16):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )

        for param in self.linear.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.linear(x) + self.lora(x)
```

原始线性层被冻结。只有LoRA参数（A和B）是可训练的。

### 步骤3：将LoRA注入模型

```python
def inject_lora(model, target_modules, rank=8, alpha=16):
    for param in model.parameters():
        param.requires_grad = False

    lora_layers = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if any(t in name for t in target_modules):
                parent_name = ".".join(name.split(".")[:-1])
                child_name = name.split(".")[-1]
                parent = dict(model.named_modules())[parent_name]
                lora_linear = LinearWithLoRA(module, rank, alpha)
                setattr(parent, child_name, lora_linear)
                lora_layers[name] = lora_linear
    return lora_layers
```

首先，冻结模型中的每个参数。然后遍历模型树，找到匹配目标名称的线性层，并用LoRA包装的版本替换它们。LoRA的A和B矩阵是整个模型中唯一可训练的参数。

### 步骤4：计算参数

```python
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "trainable_pct": 100 * trainable / total if total > 0 else 0
    }
```

### 步骤5：合并权重

```python
def merge_lora_weights(model):
    for name, module in model.named_modules():
        if isinstance(module, LinearWithLoRA):
            with torch.no_grad():
                merged = (
                    module.lora.A @ module.lora.B
                ) * module.lora.scaling
                module.linear.weight.data += merged.T
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            if parent_name:
                parent = dict(model.named_modules())[parent_name]
            else:
                parent = model
            setattr(parent, child_name, module.linear)
```

合并后，LoRA层消失了。模型与原始模型大小相同，适应被烘焙到权重中。没有推理开销。

### 步骤6：模拟QLoRA量化

```python
def quantize_to_nf4(tensor, block_size=64):
    blocks = tensor.reshape(-1, block_size)
    scales = blocks.abs().max(dim=1, keepdim=True).values / 7.0
    scales = torch.clamp(scales, min=1e-8)
    quantized = torch.round(blocks / scales).clamp(-8, 7).to(torch.int8)
    return quantized, scales

def dequantize_from_nf4(quantized, scales, original_shape):
    dequantized = quantized.float() * scales
    return dequantized.reshape(original_shape)
```

这通过将权重映射到64个块内的16个离散级别来模拟4位量化。生产QLoRA使用bitsandbytes库在GPU上实现真正的NF4。

### 步骤7：训练循环

```python
def train_lora(model, data, epochs=5, lr=1e-3, batch_size=4):
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    criterion = nn.MSELoss()

    losses = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        indices = torch.randperm(len(data["inputs"]))

        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i:i + batch_size]
            x = data["inputs"][batch_idx]
            y = data["targets"][batch_idx]

            output = model(x)
            loss = criterion(output, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        losses.append(avg_loss)

    return losses
```

### 步骤8：完整演示

```python
def demo():
    torch.manual_seed(42)
    d_model = 256
    n_classes = 10

    model = nn.Sequential(
        nn.Linear(d_model, 512),
        nn.ReLU(),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Linear(512, n_classes),
    )

    n_samples = 500
    x = torch.randn(n_samples, d_model)
    y = torch.randint(0, n_classes, (n_samples,))
    y_onehot = torch.zeros(n_samples, n_classes).scatter_(1, y.unsqueeze(1), 1.0)

    data = {"inputs": x, "targets": y_onehot}

    params_before = count_parameters(model)

    lora_layers = inject_lora(
        model, target_modules=["0", "2"], rank=8, alpha=16
    )

    params_after = count_parameters(model)

    losses = train_lora(model, data, epochs=20, lr=1e-3)

    merge_lora_weights(model)
    params_merged = count_parameters(model)

    return {
        "params_before": params_before,
        "params_after": params_after,
        "params_merged": params_merged,
        "losses": losses,
    }
```

演示创建一个小模型，向两层注入LoRA，训练它，然后将权重合并回去。参数数量在LoRA训练期间从完全可训练下降到约1%可训练，合并后返回原始架构。

## 使用它

使用Hugging Face生态系统，在真实模型上使用LoRA大约需要20行代码：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
```

对于QLoRA，添加bitsandbytes量化：

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=bnb_config,
    device_map="auto",
)

model = get_peft_model(model, lora_config)
```

就这样。相同的训练循环。相同的数据管道。基础模型现在以4位存储，LoRA适配器以fp16训练，整个过程在6GB显存内完成。

使用Hugging Face Trainer训练：

```python
from transformers import TrainingArguments, Trainer
from datasets import load_dataset

dataset = load_dataset("tatsu-lab/alpaca", split="train[:5000]")

training_args = TrainingArguments(
    output_dir="./lora-llama",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch",
    optim="paged_adamw_8bit",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

trainer.train()

model.save_pretrained("./lora-adapter")
```

保存的适配器大小为10-100MB。基础模型保持不变。你可以在Hugging Face Hub上共享适配器，无需重新分发完整模型。

## 交付

本课程产生：
- `outputs/prompt-lora-advisor.md` -- 一个帮助你为特定任务决定LoRA秩、目标模块和超参数的提示
- `outputs/skill-fine-tuning-guide.md` -- 一个教导代理何时以及如何微调的决策树技能

## 练习

1. **秩消融研究。** 使用秩2、4、8、16、32和64运行演示。绘制最终损失与秩的关系图。找到收益递减的点，即秩加倍不再使损失减半。对于256维特征的简单分类任务，这应该在r=8-16左右。

2. **目标模块比较。** 修改inject_lora以仅针对层"0"、仅层"2"、仅层"4"以及所有三层。训练每个变体20个epoch。比较收敛速度和最终损失。这反映了针对q_proj vs v_proj vs所有线性层的真实决策。

3. **量化误差分析。** 获取训练模型的权重矩阵在quantize_to_nf4 / dequantize_from_nf4之前和之后。计算均方误差、最大绝对误差以及原始权重与重建权重之间的相关性。尝试block_size值为32、64、128和256。

4. **多适配器服务。** 在数据的不同子集上训练两个LoRA适配器（偶数索引vs奇数索引）。保存两个适配器。加载基础模型一次，然后交换适配器并验证每个适配器在相同输入上产生不同的输出。这就是生产系统如何从一个基础模型服务多个微调模型。

5. **合并vs未合并推理。** 在相同100个输入上比较LoRA模型在merge_lora_weights之前和之后的输出。验证输出相同（在1e-5的浮点容差内）。然后对两者的推理速度进行基准测试——合并的应该稍快，因为它是单个矩阵乘法而不是两个。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|----------------|----------------------|
| LoRA | "高效微调" | 低秩适应：冻结基础权重，训练两个小矩阵A和B，其乘积近似完整权重更新 |
| QLoRA | "在笔记本电脑上微调" | 量化LoRA：以4位NF4加载基础模型，在其上以fp16训练LoRA适配器，使得6GB显存内可进行7B微调 |
| 秩 (r) | "模型能学多少" | A和B矩阵的内维度；控制表达能力vs参数数量 |
| Alpha | "LoRA学习率" | 应用于LoRA输出的缩放因子；alpha/r缩放适应对最终输出的贡献 |
| NF4 | "4位量化" | Normal Float 4：一种4位数据类型，量化级别位于正态分布分位数，对神经网络权重最优 |
| 适配器 | "小的训练部分" | 作为单独文件保存的LoRA A和B矩阵（10-100MB），可加载到基础模型的任何副本上 |
| 目标模块 | "哪些层应用LoRA" | LoRA适配器注入的特定线性层（q_proj、v_proj等） |
| 合并 | "烘焙进去" | 计算W + (alpha/r) * BA并替换原始权重，消除推理时的适配器开销 |
| 分页优化器 | "训练时不要OOM" | 当GPU内存耗尽时，将优化器状态（Adam动量、方差）卸载到CPU |
| 灾难性遗忘 | "微调破坏了其他一切" | 更新所有权重导致模型失去先前学习的能力 |

## 延伸阅读

- Hu等人，"LoRA：大型语言模型的低秩适应"（2021）-- 原始论文，介绍了低秩分解方法，在GPT-3 175B上测试，秩低至4
- Dettmers等人，"QLoRA：量化语言模型的高效微调"（2023）-- 引入NF4、双重量化和分页优化器，使得在单个48GB GPU上微调65B模型
- PEFT库文档（huggingface.co/docs/peft）-- Hugging Face生态系统中LoRA、QLoRA和其他参数高效方法的标准库
- Yadav等人，"TIES-Merging：解决模型合并时的干扰"（2023）-- 组合多个LoRA适配器而不降低质量的技术
- [Rafailov等人，"直接偏好优化：你的语言模型秘密是一个奖励模型"（NeurIPS 2023）](https://arxiv.org/abs/2305.18290) -- DPO推导；SFT之后的偏好调优阶段，无需奖励模型。
- [TRL文档](https://huggingface.co/docs/trl/) -- `SFTTrainer`、`DPOTrainer`、`KTOTrainer`以及与PEFT/bitsandbytes/Unsloth集成的官方参考。
- [Unsloth文档](https://docs.unsloth.ai/) -- 融合内核，使微调吞吐量翻倍且内存减半；TRL下的性能层。
- [Axolotl文档](https://axolotl-ai-cloud.github.io/axolotl/) -- YAML配置的多GPU SFT/DPO/QLoRA训练器；配置即代码的替代方案。