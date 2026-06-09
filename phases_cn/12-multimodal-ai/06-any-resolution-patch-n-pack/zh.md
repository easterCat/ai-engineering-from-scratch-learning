# 任意分辨率视觉：Patch-n'-Pack和NaFlex

> 真实图像不是224x224的正方形。收据是9:16，图表是16:9，医学扫描可能是4096x4096，手机截图是9:19.5。2024年之前的VLM方案——将所有内容调整为固定正方形——丢弃了使OCR、文档理解和高分辨率场景解析工作的信号。NaViT（Google，2023）表明你可以将可变分辨率patch打包到单个transformer批量中，使用块对角掩码。Qwen2-VL的M-RoPE（2024）完全放弃了绝对位置表。LLaVA-NeXT的AnyRes将高分辨率图像平铺为基础 + 子图像。SigLIP 2的NaFlex变体（2025）现在是希望单个检查点服务每个宽高比的开放VLMs的默认编码器。本课程端到端实现patch-n'-pack。

**类型：** 构建
**语言：** Python（标准库，patch打包器 + 块对角掩码）
**前置课程：** 阶段12·01（ViT patches），阶段12·05（LLaVA）
**时间：** 约120分钟

## 学习目标

- 将来自可变分辨率图像批量的patch打包成一个序列，并构建块对角注意力掩码。
- 为给定任务在AnyRes平铺（LLaVA-NeXT）、NaFlex（SigLIP 2）和M-RoPE（Qwen2-VL）之间选择。
- 计算OCR、图表和摄影的token预算，无需调整大小。
- 命名正方形调整大小的三种失败模式：压缩的文本、裁剪的内容、填充浪费的token。

## 问题描述

Transformers期望一个序列。批量是相同长度序列的堆叠。如果你的图像是224x224，你每次得到196个patch token，不需要填充，任务完成。在224上训练，在224上推理，再也不用考虑分辨率。

现实世界不配合。文档是纵向的（8.5x11英寸，约2:3）。图表截图是横向的（16:9）。收据又高又细（1:3）。医学影像是2048x2048或更大。移动设备截图是1170x2532（0.46:1）。

2024年之前的三种选择以及每种失败的原因：

1. 调整为固定正方形（224x224或336x336）。压缩扭曲文本和人脸。缩小比例破坏图表标签和OCR内容。直到LLaVA-1.5的标准做法。
2. 裁剪为固定宽高比。你丢弃了大部分图像，而选择裁剪位置本身就是一个视觉问题。
3. 填充到最长边。修复了扭曲，但在纵向图像上将50%以上的token浪费在填充上。所有那些填充token的二次注意力成本。

2024-2025年的答案：让transformer以图像的原生分辨率处理patch，并弄清楚如何将异构批量打包成一个序列，而没有浪费的计算。

## 核心概念

### NaViT和patch-n'-pack

NaViT（Dehghani等人，2023）是证明这在大规模上有效的论文。其思想是机械的：

1. 对于批量中的每个图像，在选定的patch大小（比如14）下计算其原生patch网格。
2. 将每个图像的patch展平为其自身的可变长度序列。
3. 将所有图像的patch连接成一个长序列用于批量。
4. 构建块对角注意力掩码，使图像A的patch只在图像A内关注。
5. 携带每patch的位置信息（2D RoPE或分数位置嵌入）。

三个图像的批量，尺寸为336x336（576个token）、224x224（256个token）和448x336（768个token），变成一个1600个token的序列，带有1600x1600块对角掩码。无填充。无浪费计算。transformer处理任意宽高比。

NaViT还引入了训练期间的分数patch丢弃——在批量中随机丢弃50%的patch——这既正则化又加速训练。SigLIP 2继承了这一点。

### AnyRes (LLaVA-NeXT)

LLaVA-NeXT的AnyRes是务实的选择。给定高分辨率图像和固定编码器（336的CLIP或SigLIP），平铺图像：

1. 从预定义集合中选择最适合图像宽高比的网格布局——(1x1)，(1x2)，(2x1)，(1x3)，(3x1)，(2x2)等。
2. 将完整图像平铺到网格中；每个平铺成为336x336的裁剪。
3. 还生成缩略图：整个图像调整为336x336作为全局上下文token。
4. 通过冻结的336编码器编码每个平铺。拼接平铺token + 缩略图token。

对于672x672图像在2x2网格加缩略图下：4 * 576 + 576 = 2880个视觉token。昂贵但有效——LLM看到局部细节和全局上下文。

当你的编码器冻结且只支持单一分辨率时，AnyRes是首选路线。它会大幅增加大图像的token数量（1344x1344图像在4x4网格下是9216 + 576 ≈ 9800个token，填满大多数8k LLM上下文）。

### M-RoPE (Qwen2-VL)

Qwen2-VL引入了多模态旋转位置嵌入。不是NaViT的分数位置或AnyRes的平铺加缩略图，每个patch携带3D位置（时间，高度，宽度）。查询/键旋转处理任意H、W和时间长度。

M-RoPE无需重新训练即可提供原生动态分辨率。在推理时你输入任何HxW图像，patch嵌入器产生H/14 x W/14个token，每个token获得其(t=0, r=行, c=列)位置，RoPE用正确的频率旋转注意力，完成。Qwen2.5-VL和Qwen3-VL延续了这一点。InternVL3的V2PE是相同的思想，每种模态使用可变编码。

与AnyRes不同，M-RoPE在原生分辨率下是O(H x W / P^2)个token——没有乘法平铺开销。与NaViT不同，它仍然期望每次前向传播一个图像。跨分辨率批量仍然需要额外的patch-n'-pack。

### NaFlex (SigLIP 2)

NaFlex是SigLIP 2检查点的原生灵活模式。单个模型在推理时服务多个序列长度（256，729，1024个token）。内部在训练期间使用NaViT风格的patch-n'-pack和每patch的绝对分数位置。卖点是：一个检查点，在推理时根据任务选择token预算。

对于语义任务（分类，检索），256个token。对于OCR或图表理解，1024个token。无需重新训练。

### 打包掩码

块对角掩码是大多数实现出错的地方。对于长度为`N_total`的打包序列，覆盖图像`i=0..B-1`，长度为`n_i`，形状为`(N_total, N_total)`的掩码`M`在两个索引落在同一图像块中时为1，否则为0。你可以从累积长度列表构建：

```
offsets = [0, n_0, n_0+n_1, ..., N_total]
M[i, j] = 1 iff there exists b where offsets[b] <= i < offsets[b+1] and offsets[b] <= j < offsets[b+1]
```

在PyTorch中使用`torch.block_diag`或显式gather，这是一行代码。FlashAttention的可变长度路径（`cu_seqlens`）完全跳过掩码，直接使用累积长度张量在序列内关注——对于典型批量，比密集掩码快约10倍。

### Token预算

按任务选择策略：

- OCR/文档：1024-4096个token。SigLIP 2 NaFlex在1024，或AnyRes 3x3 + 缩略图。
- 图表和UI：729-1024个token在384-448原生分辨率下。Qwen2.5-VL动态分辨率，带最大像素上限。
- 自然照片：256-576个token就够了。下游LLM看到足够多。在内容密度高的地方为token付费。
- 视频：空间池化后每帧64-128个token，2-8 FPS。课程12.17涵盖这一点。

2026年生产规则：选择每任务的最大像素上限，在该上限内以原生宽高比编码，打包批量，跳过填充。Qwen2.5-VL正好暴露了`min_pixels`和`max_pixels`这个旋钮。

## 实际应用

`code/main.py`为具有整数像素坐标的异构图像批量实现patch-n'-pack。它：

- 接受(H, W)图像尺寸列表。
- 在patch大小14下计算每个图像的patch序列长度。
- 将它们打包成总长度为`sum(n_i)`的序列。
- 构建块对角注意力掩码（密集，为了清晰）。
- 比较打包成本与正方形调整大小和AnyRes平铺。
- 为混合批量（收据，图表，截图，照片）打印token预算表。

运行它。得出的数字是每个2026年开放VLM使用patch-n'-pack的原因。

## 交付成果

本课程生成`outputs/skill-resolution-budget-planner.md`。给定混合宽高比工作负载（OCR，图表，照片，视频帧）和总token预算，它选择正确的策略（NaFlex，AnyRes，M-RoPE或固定正方形）并发出每请求配置。当你为产品确定VLM规模时使用此技能——它防止了杀死延迟预算的静默10倍token爆炸。

## 练习

1. 收据是600x1500（1:2.5）。在patch大小14下，有多少原生分辨率token？调整为336正方形后有多少？实践中哪个损失更多OCR准确率？

2. 为四个图像的批量构建块对角掩码，长度为256、576、729、1024。验证注意力矩阵是2585x2585，且恰好有`256^2 + 576^2 + 729^2 + 1024^2`个非零条目。

3. 对于1792x896图像在patch 14下，比较：（a）调整为336正方形然后编码，（b）AnyRes 2x1 + 缩略图，（c）M-RoPE在原生分辨率下。哪个使用最少的token？哪个保留最多细节？

4. 实现分数patch丢弃：给定打包序列，随机均匀丢弃50%的token，并相应更新块对角掩码。测量掩码稀疏度的变化。

5. 阅读Qwen2-VL论文（arXiv:2409.12191）第3.2节。用两句话描述`min_pixels`和`max_pixels`控制什么，以及为什么两个界限都重要。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Patch-n'-pack | "NaViT风格打包" | 将来自不同图像的可变长度patch序列连接到一个批量维度 |
| Block-diagonal mask | "打包掩码" | 将每个图像的patch限制为只关注自身的注意力掩码 |
| AnyRes | "LLaVA-NeXT平铺" | 将高分辨率图像分割成固定大小平铺的网格，外加全局缩略图；用固定编码器编码每个平铺 |
| NaFlex | "SigLIP 2原生灵活" | 单个SigLIP 2检查点，在推理时服务256/729/1024个token预算，无需重新训练 |
| M-RoPE | "多模态RoPE" | 3D旋转位置编码（时间，行，列），处理任意H、W、T，无需位置表 |
| cu_seqlens | "FlashAttention打包" | FlashAttention varlen路径使用的累积长度张量，替代密集块对角掩码 |
| min_pixels / max_pixels | "分辨率界限" | Qwen2.5-VL每请求旋钮，上限非常小或非常大输入的token数量 |
| Visual token budget | "每图像多少token" | 每图像发出的patch token粗略计数；设置LLM的提示预算和注意力成本 |

## 扩展阅读

- [Dehghani等人 — Patch n' Pack: NaViT (arXiv:2307.06304)](https://arxiv.org/abs/2307.06304)
- [Wang等人 — Qwen2-VL (arXiv:2409.12191)](https://arxiv.org/abs/2409.12191)
- [Laurençon等人 — What matters when building vision-language models? (Idefics2, arXiv:2405.02246)](https://arxiv.org/abs/2405.02246)
- [Tschannen等人 — SigLIP 2 (arXiv:2502.14786)](https://arxiv.org/abs/2502.14786)
- [Qwen团队 — Qwen2.5-VL技术报告 (arXiv:2502.13923)](https://arxiv.org/abs/2502.13923)