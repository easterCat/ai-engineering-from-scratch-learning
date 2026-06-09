# Transfusion：一个Transformer中的自回归文本 + 扩散图像

> Chameleon和Emu3将所有赌注押在离散token上。它们有效，但量化瓶颈可见——图像质量停滞在连续空间扩散模型之下。Transfusion（Meta，Zhou等人，2024年8月）采取相反的赌注：保持图像连续，完全放弃VQ-VAE，并用两个损失训练一个transformer。文本token获得下一个token预测。图像patch获得流匹配/扩散损失。两个目标优化相同的权重。Stable Diffusion 3（MMDiT）的架构是近亲。本课程讲解Transfusion论点，构建一个玩具双损失训练器，并追踪允许一个transformer同时完成两项工作的注意力掩码。

**类型：** 构建
**语言：** Python（标准库，MNIST规模玩具上的双损失训练器）
**前置课程：** 阶段12·11（Chameleon），阶段8（生成式AI）
**时间：** 约180分钟

## 学习目标

- 连接一个transformer，在一个backbone上运行两个损失（文本token上的NTP，图像patch上的扩散MSE）。
- 解释为什么跨图像patch的双向注意力加上文本token的因果注意力是正确的掩码选择。
- 比较Transfusion风格（连续图像，扩散损失）与Chameleon风格（离散图像，NTP）在计算、质量和代码复杂性上。
- 命名MMDiT的贡献：每块模态特定的权重，残差流中的联合注意力。

## 问题描述

离散 vs 连续图像token的争论比LLMs更早。连续表示（原始像素，VAE潜在变量）保留细节。离散token（VQ索引）适合transformer的原生词汇表，但在量化步骤丢失细节。

Chameleon / Emu3选择离散：一个损失，一个架构，但图像保真度受分词器质量限制。

扩散模型选择连续：出色的图像质量，但与LLM分离的模型，复杂的噪声调度工程，以及与文本生成没有干净的集成。

Transfusion问：我们能兼得吗？保持图像连续，仍然训练一个模型，使用两个损失缝合成一个梯度步骤。

## 核心概念

### 双损失架构

一个单一的仅解码器transformer处理包含以下内容的序列：

- 文本token（离散，来自BPE词汇表）。
- 图像patch（连续，16x16像素块通过线性嵌入投影到隐藏维度——与ViT编码器的输入相同）。
- `<image>`和`</image>`标签标记连续patch的位置。

前向传播运行一次。损失为每个token选择两个头之一：

- 对于文本token：词汇表logits头上的标准交叉熵。
- 对于图像patch：连续patch上的扩散损失——预测添加到每个patch的噪声。

梯度流经共享transformer主体。两个损失同时改善共享权重。

### 注意力掩码：因果文本 + 双向图像

文本token必须是因果的——你不能让文本token关注未来文本，否则教师强制会失效。然而，图像patch代表一个快照；它们应该在同一图像块内相互双向关注。

掩码：

```
M[i, j] = 1 if:
  (i is text and j is text and j <= i)   # 文本因果
  OR (i is image and j is image and same_image_block(i, j))   # 图像内双向
  OR (i is text and j is image and j < i_image_end)   # 文本关注之前的图像
  OR (i is image and j is text and j < i_image_start)   # 图像关注前面的文本
```

在训练和推理时实现为块三角掩码。

### Transformer内的扩散损失

扩散损失是标准的：向图像patch添加噪声，要求模型预测噪声（或等效的干净patch）。Transfusion的版本使用流匹配——预测从噪声到干净的速度场。

训练期间：
1. 对于每个图像patch x0，采样随机时间步t。
2. 采样噪声ε，计算xt = (1-t) * x0 + t * ε（流匹配的线性插值）。
3. transforme预测v_theta(xt, t)；损失 = MSE(v_theta(xt, t), ε - x0)。
4. 与来自相同序列的文本NTP损失一起反向传播。

推理时，生成是：
- 文本token：标准自回归采样。
- 图像patch：扩散采样循环（典型10-30步），以先前的文本token为条件。

### MMDiT：Stable Diffusion 3的变体

Stable Diffusion 3（Esser等人，2024年3月）在Transfusion同时期发布了MMDiT（多模态扩散Transformer）。架构是兄弟关系。

MMDiT的关键区别：

- 每块模态特定的权重。每个transformer块为文本token vs 图像patch有单独的Q、K、V和MLP权重。注意力是联合的（跨模态）；其他一切都是模态特定的。
- 校正流训练。一种特定的流匹配变体，已知采样且比DDPM数学更简单。
- 规模。MMDiT是SD3（2B和8B参数变体）的backbone。Transfusion论文扩展到7B。

两者都收敛于相同的核心思想：一个transformer在文本上运行NTP，在连续图像表示上运行扩散。

### 为什么这优于Chameleon风格

连续扩散与离散NTP在图像生成上的质量差距是可测量的。Transfusion论文报告：

- 在7B参数下，在FID上击败相同大小的Chameleon风格模型3-5个点。
- 无需分词器训练——图像编码器更简单（线性投影到隐藏维度，与ViT的输入层相同）。
- 推理可以并行化图像patch去噪，不像自回归图像token。

缺点：Transfusion是双损失模型，使训练动态更棘手。损失权重需要调整。NTP和扩散之间的调度不匹配可能导致一个头占主导。

### 下游有什么

Janus-Pro（课程12.15）通过解耦用于理解和生成的视觉编码器来完善Transfusion的思想——一个用SigLIP，另一个用VQ——同时共享transformer主体。Show-o（课程12.14）将扩散换成离散扩散（掩码预测）。统一生成家族在Transfusion之后迅速分支。

2026年发出图像的生产VLMs——Gemini 3 Pro，GPT-5，Claude Opus 4.7的图像生成路径——几乎肯定使用该家族的某个后代。细节是专有的。

## 实际应用

`code/main.py`在一个微小的MNIST类问题上构建玩具Transfusion：

- 文本描述是描述数字（0-9）的短整数序列。
- 图像是4x4字节网格。
- 一对共享权重的线性投影充当transformer替代品；文本上的NTP损失，噪声patch上的MSE损失。
- 训练循环交替两个损失，注意力掩码是显式的。
- 生成在一次前向传播中产生文本描述和4x4图像。

transformer是玩具。双损失管道、注意力掩码构造和推理循环是真正的制品。

## 交付成果

本课程生成`outputs/skill-two-loss-trainer-designer.md`。给定新的多模态训练任务（文本 + 图像，文本 + 音频，文本 + 视频），它设计双损失调度（损失权重，掩码形状，共享 vs 模态特定块）并标记实现风险。

## 练习

1. Transfusion风格模型训练70%文本token和30%图像patch。图像扩散损失在量级上约为文本NTP损失的10倍。什么损失权重平衡它们？

2. 为序列实现块三角掩码：`[T, T, <image>, P, P, P, P, </image>, T]`。将每个条目标记为0或1。

3. MMDiT具有模态特定的QKV权重。与Transfusion的完全共享transformer相比，这增加了多少参数计数开销？在7B参数下，值得吗？

4. 生成：给定文本提示，模型对50个token运行NTP，然后遇到`<image>`，然后在256个patch上运行20步去噪的扩散。总共有多少次前向传播？

5. 阅读SD3论文第3节。描述校正流以及为什么它比DDPM在更少的推理步骤内收敛。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Two-loss training | "NTP + 扩散" | 一个transformer在相同梯度步骤中优化文本token的交叉熵和连续图像patch的MSE |
| Flow matching | "校正流" | 扩散变体，预测从噪声到干净数据的速度场；比DDPM数学更简单 |
| MMDiT | "多模态DiT" | Stable Diffusion 3的架构：联合注意力，模态特定的MLP和归一化 |
| Block-triangular mask | "因果文本 + 双向图像" | 文本上因果但图像区域内双向的注意力掩码 |
| Continuous image representation | "无VQ" | 图像patch作为实数值向量，而不是整数码本索引 |
| Velocity prediction | "v参数化" | 网络输出是噪声和数据之间的速度场，而不是噪声本身 |

## 扩展阅读

- [Zhou等人 — Transfusion (arXiv:2408.11039)](https://arxiv.org/abs/2408.11039)
- [Esser等人 — Stable Diffusion 3 / MMDiT (arXiv:2403.03206)](https://arxiv.org/abs/2403.03206)
- [Peebles & Xie — DiT (arXiv:2212.09748)](https://arxiv.org/abs/2212.09748)
- [Zhao等人 — MonoFormer (arXiv:2409.16280)](https://arxiv.org/abs/2409.16280)
- [Xie等人 — Show-o (arXiv:2408.12528)](https://arxiv.org/abs/2408.12528)