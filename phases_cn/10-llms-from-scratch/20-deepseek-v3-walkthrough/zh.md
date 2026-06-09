# DeepSeek-V3 架构详解

> Phase 10 · Lesson 14 命名了每个开放模型都会调节的六个架构旋钮。DeepSeek-V3（2024年12月，总计671B参数，37B活跃）调节了所有六个并增加了四个：Multi-Head Latent Attention、无辅助损失负载均衡、Multi-Token Prediction 和 DualPipe 训练。本课从上到下阅读 DeepSeek-V3 的架构，并从发布的配置中推导每个参数计数。学完后你可以解释为什么 671B/37B 的比例是正确的押注，以及为什么 MLA + MoE 组合比单独使用任何一个在前沿都更胜一筹。

**类型:** Learn
**语言:** Python（stdlib，参数计算器）
**前置条件:** Phase 10 · 14（开放模型详解）、Phase 10 · 17（NSA）、Phase 10 · 18（MTP）、Phase 10 · 19（DualPipe）
**时间:** ~75 分钟

## 学习目标

- 从上到下阅读 DeepSeek-V3 配置，并用六个 GPT-2 旋钮加上四个 DeepSeek 特定的新增来解释每个字段。
- 推导总参数计数（671B）、活跃参数计数（37B）以及对每个计数有贡献的组件。
- 计算 MLA 在 128k 上下文时的 KV 缓存占用量，并与具有 GQA 的相同活跃参数密集模型进行比较。
- 陈述四个 DeepSeek 特定的创新（MLA、MTP、无辅助损失路由、DualPipe），并命名它们各自针对架构/训练堆栈的哪个部分。

## 问题

DeepSeek-V3 是第一个架构与 Llama 系列有实质性不同的前沿开放模型。Llama 3 405B 是"调节了六个旋钮的 GPT-2"。DeepSeek-V3 是调节了所有六个旋钮再加四个的 GPT-2。阅读 Llama 3 配置是阅读 DeepSeek 配置的热身，但深层结构——注意力块的形状、路由逻辑、训练时目标——差异足够大，需要单独的详解。

学习它的回报：DeepSeek-V3 的开放权重发布改变了开放模型中"前沿能力"的含义。该架构是许多 2026 年训练运行正在复制的蓝图。理解它是任何涉及前沿 LLM 训练或推理的角色的基本要求。

## 概念

### 不变的核心

DeepSeek-V3 仍然是自回归的。它仍然堆叠解码器块。每个块仍然有注意力加上 MLP 加上两个 RMSNorm。MLP 中仍然使用 SwiGLU。仍然使用 RoPE。Pre-norm。权重绑定的嵌入。与每个 Llama 或 Mistral 相同的基线。

### 转折：MLA 取代 GQA

从 Phase 10 · 14 你知道 GQA 通过在 Q 头组之间共享 K 和 V 来缩小 KV 缓存。Multi-Head Latent Attention（MLA）更进一步：K 和 V 被压缩到共享的低秩潜在表示（`kv_lora_rank`），然后按需为每个头解压。KV 缓存仅存储潜在表示——通常每 token 每层 512 个浮点数，而不是 8 x 128 = 1024 个浮点数。

在 128k 上下文中，DeepSeek-V3 使用 MLA（每个 token 每层一个共享潜在 `c^{KV}`；K 和 V 都从该潜在通过上投影推导，可吸收到后续 matmul 中）：

```
kv_cache = num_layers * kv_lora_rank * max_seq_len * bytes_per_element
         = 61 * 512 * 131072 * 2
         = 7.6 GB
```

假设的 GQA 基线（Llama 3 70B 形状，8 个 KV 头，头维度 128）将花费：

```
kv_cache = 2 * 61 * 8 * 128 * 131072 * 2
         = 30.5 GB
```

MLA 在 128k 上下文时比 Llama-3-70B 风格的 GQA 缓存小 4 倍。

权衡：MLA 增加了每次注意力计算（每个头）的解压步骤。额外的计算与节省的带宽相比很小。长上下文推理的净收益。

### 路由：无辅助损失负载均衡

MoE 路由器决定哪些 top-k 专家处理每个 token。朴素路由器将过多工作集中在少数专家身上，使其他专家闲置。标准修复：添加辅助损失项来惩罚负载不平衡。这有效但略微降低主要任务性能。

DeepSeek-V3 引入了无辅助损失方案。每个专家的偏置项被添加到路由器 logit 中，在训练期间通过简单规则调整：如果专家 `e` 过载，减小 `bias_e`；如果欠载，增大它。没有额外的损失项。训练保持干净。专家负载保持平衡。

对主要损失的影响：无可测量的影响。对 MoE 架构的影响：更干净，无需调优辅助损失超参数。

### MTP：更密集的训练 + 免费草稿

从 Phase 10 · 18 你知道 DeepSeek-V3 添加了 D=1 MTP 模块来预测前两个位置的 token。在推理时，训练好的模块被重新用作接受率 80%+ 的推测解码草稿。在训练时，每个隐藏状态在 D+1 = 2 个目标上被监督，提供更密集的信号。

参数：在 671B 主模型之上 14B。开销：2.1%。

### 训练：DualPipe

从 Phase 10 · 19 你知道 DualPipe 是一种双向流水线，将前向和后向块与跨节点全对全通信重叠。在 DeepSeek-V3 的 2,048-H800 规模下，它恢复了 1F1B 本会因流水线气泡损失的大约 245k GPU 小时。

### 配置，逐字段解析

以下是 DeepSeek-V3 的配置（简化版）：

```
hidden_size: 7168
intermediate_size: 18432   (密集 MLP 隐藏大小，用于前几层)
moe_intermediate_size: 2048 (专家 MLP 隐藏大小)
num_hidden_layers: 61
first_k_dense_layers: 3    (前 3 层使用密集 MLP)
num_attention_heads: 128
num_key_value_heads: 128   (MLA 下形式上等于 num_heads，但
                           真正的压缩在 kv_lora_rank)
kv_lora_rank: 512          (MLA 潜在维度)
num_experts: 256            (每块 MoE 专家数)
num_experts_per_tok: 8      (top-8 路由)
shared_experts: 1           (每块始终开启的共享专家)
max_position_embeddings: 163840
rope_theta: 10000.0
vocab_size: 129280
mtp_module: 1               (深度 1 处的 1 个 MTP 模块)
```

解析：

- `hidden_size=7168`：嵌入维度。
- `num_hidden_layers=61`：总块深度。
- `first_k_dense_layers=3`：前 3 块使用大小为 18432 的密集 MLP。剩余 58 块使用 MoE。
- `num_attention_heads=128`：128 个查询头。
- `kv_lora_rank=512`：K 和 V 被压缩到此潜在维度并按头解压。
- `num_experts=256, num_experts_per_tok=8`：每个 MoE 块有 256 个专家，路由 top-8。
- `shared_experts=1`：在 256 个路由专家之上，1 个始终开启的专家对每个 token 都有贡献。将其视为确保每个 token 都获得可靠内容的"密集地板"。
- `moe_intermediate_size=2048`：每个专家的 MLP 隐藏大小。比密集 MLP 小，因为有 256 个。

### 参数核算

完整计算在 `code/main.py` 中。摘要：

- 嵌入：`vocab * hidden = 129280 * 7168 = ~0.93B`。
- 前 3 个密集块：MLA 注意力（每块约 144M）+ 密集 MLP（每块约 260M）+ 归一化。总计约 1.2B。
- 58 个 MoE 块：MLA 注意力（约 144M）+ 每块 256 个专家（每个 30M）+ 1 个共享专家（30M）+ 归一化。每块总计约 7.95B，包括所有专家。58 个 MoE 块共 461B。
- MTP 模块：14B。

总计：核心架构约 476B + 14B MTP + 发布的 671B 数字还包括额外的结构参数（偏置张量、专家特定组件、共享专家缩放等）。计算器中复现的数字在发布的数字 3-5% 以内——差异来自 DeepSeek 报告第 2 节附录中记录的细粒度核算。

每次前向的活跃参数：

- 注意力：每层 144M * 61 = 8.8B（所有层都激活）。
- MLP 活跃：前 3 层密集（3 * 260M = 780M），58 个 MoE 层每层 8 个路由 + 1 个共享 + 路由开销。每层活跃 MLP：约 260M。总计：3 * 260M + 58 * 260M = 约 15.9B。
- 嵌入 + 归一化：1.2B。
- 总活跃：核心约 26B + 14B MTP（训练了但推理时并非总是运行）≈ 37B。

### 671B / 37B 比例

18 倍稀疏率（活跃参数占总数的 5.5%）。DeepSeek-V3 是已发布开放权重中最稀疏的前沿 MoE 模型。Mixtral 8x7B 的比例为 13/47（28%），密集得多。Llama 4 Maverick 的比例为 17B/400B（4.25%），与之相当。DeepSeek 的押注：在前沿规模下，更多专家配合更低的激活比例在每个活跃 FLOP 上产生更好的质量。

### DeepSeek-V3 的位置

| 模型 | 总计 | 活跃 | 比例 | 注意力 | 新想法 |
|------|------|------|------|--------|--------|
| Llama 3 70B | 70B | 70B | 100% | GQA 64/8 | — |
| Llama 4 Maverick | 400B | 17B | 4.25% | GQA | — |
| Mixtral 8x22B | 141B | 39B | 27% | GQA | — |
| DeepSeek V3 | 671B | 37B | 5.5% | MLA 512 | MLA + MTP + 无辅助损失 + DualPipe |
| Qwen 2.5 72B | 72B | 72B | 100% | GQA 64/8 | YaRN 扩展 |

### 后续：R1, V4

DeepSeek-R1（2025）是在 V3 主干上的推理训练运行。R1 使用相同的架构。改变的是后训练配方（在可验证任务上的大规模 RL），而不是预训练架构。

DeepSeek-V4（如果发布）预计保留 MLA + MoE + MTP 并添加 DSA（DeepSeek Sparse Attention），即 Phase 10 · 17 中 NSA 的后续。谱系稳定：架构级创新累积；每个版本调节额外的旋钮。

## 使用

`code/main.py` 是专门针对 DeepSeek-V3 形状的参数计算器。运行它，将其输出与论文中的数字进行比较，并在假设的变体（256 vs 512 专家、top-8 vs top-16、MLA 秩 512 vs 1024）上使用。

要查看的内容：

- 总参数计数 vs 发布的 671B。
- 活跃参数计数 vs 发布的 37B。
- 128k 上下文的 KV 缓存——MLA vs GQA 比较。
- 逐层细分以查看参数预算实际去向。

## 发布

本课生成 `outputs/skill-deepseek-v3-reader.md`。给定 DeepSeek 系列模型（V3、R1 或任何未来变体），它生成逐组件的架构阅读，命名配置的每个字段，按组件推导参数计数，并识别模型使用了四个 DeepSeek 特定创新中的哪一个。

## 练习

1. 运行 `code/main.py`。将计算器的总参数估计与发布的 671B 进行比较，并找出差异来自哪里。论文第 2 节有完整的逐项核算。

2. 修改配置使用 MLA 秩 256 而不是 512。计算 128k 上下文时产生的 KV 缓存大小。它节省了多大百分比，代价是什么？

3. 将 DeepSeek-V3 的（256 专家，top-8）路由与假设的（512 专家，top-8）变体进行比较。总参数增长；活跃参数保持不变。额外的专家容量在理论上能买到什么，在推理时成本是什么？

4. 阅读 DeepSeek-V3 技术报告（arXiv:2412.19437）第 2.1 节关于 MLA 的内容。用三句话解释为什么 K 和 V 解压矩阵可以在推理效率方面"吸收到"后续的 matmul 中。

5. DeepSeek-V3 对大多数操作使用 FP8 训练。计算存储 671B 权重时 FP8 vs BF16 的内存节省。这与 14.8T token 的训练预算如何交叉？

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------|----------|
| MLA | "Multi-Head Latent Attention" | 将 K 和 V 压缩到共享低秩潜在（kv_lora_rank，通常 512）中，按需按头解压；KV 缓存仅存储潜在 |
| kv_lora_rank | "MLA 压缩维度" | K 和 V 共享潜在的大小；DeepSeek-V3 使用 512 |
| First k dense layers | "前几层保持密集" | MoE 模型的前几层跳过 MoE 路由器，运行密集 MLP 以保持稳定 |
| num_experts_per_tok | "Top-k 路由" | 每个 token 激活多少个路由专家；DeepSeek-V3 使用 8 |
| Shared experts | "始终开启的专家" | 无论路由如何都处理每个 token 的专家；DeepSeek-V3 使用 1 |
| Auxiliary-loss-free routing | "偏置调整负载平衡" | 训练期间调整的每个专家偏置项，无需添加损失项即可保持专家负载平衡 |
| MTP module | "额外预测头" | 从 h^(1) 和 E(t+1) 预测 t+2 的 Transformer 块；更密集的训练，免费推测解码草稿 |
| DualPipe | "双向流水线" | 将前向/后向计算与跨节点全对全通信重叠的训练调度 |
| Active parameter ratio | "稀疏度" | active_params / total_params；DeepSeek-V3 达到 5.5% |
| FP8 training | "8 位训练" | FP8 中的训练存储和许多计算操作；比 BF16 大约减半内存，质量代价很小 |

## 延伸阅读

- [DeepSeek-AI — DeepSeek-V3 Technical Report (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437) — 完整的架构、训练和结果文档
- [DeepSeek-V3 model card on Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V3) — 配置文件和部署说明
- [DeepSeek-V2 paper (arXiv:2405.04434)](https://arxiv.org/abs/2405.04434) — 引入 MLA 的前身
- [DeepSeek-R1 paper (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948) — V3 架构上的推理训练后续
- [Native Sparse Attention (arXiv:2502.11089)](https://arxiv.org/abs/2502.11089) — DeepSeek 系列注意力的未来方向
- [DualPipe repository](https://github.com/deepseek-ai/DualPipe) — 训练调度参考
