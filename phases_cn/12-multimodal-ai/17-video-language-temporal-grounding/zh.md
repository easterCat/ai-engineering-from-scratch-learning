# 视频-语言模型：时间Token和Grounding

> 视频不是一叠照片。5秒剪辑具有因果顺序、动作动词和事件时间，图像模型无法表示。Video-LLaMA（Zhang等人，2023年6月）发布了第一个带音频-视觉grounding的开放视频-LLM。VideoChat和Video-LLaVA扩展了这种模式。到2025年，Qwen2.5-VL的TMRoPE缩小了与前沿专有模型的差距。每个系统以不同方式解决时间token——每剪辑Q-former，每帧拼接池化，每token TMRoPE。本课程讲解模式，构建统一 vs 动态帧采样器，并在时间grounding任务上评估。

**类型：** 构建
**语言：** Python（标准库，帧采样器 + 时间grounding评估器）
**前置课程：** 阶段12·08（LLaVA-OneVision）
**时间：** 约180分钟

## 学习目标

- 解释为什么时间位置编码独立于视觉编码器改变视频VLM性能。
- 比较均匀、动态FPS和事件驱动帧采样在每秒token数 vs grounding准确率上。
- 描述每剪辑Q-former（Video-LLaMA）vs 每帧池化（Video-LLaVA）vs 每token M-RoPE（Qwen2.5-VL）设计。
- 命名四个视频基准：VideoMME，TempCompass，EgoSchema，Video-MMMU。

## 问题描述

1分钟视频在30 FPS下是1800帧。每帧196个视觉token（ViT-B在224下），那是35.2万token——大于任何2024年LLM上下文。

存在三种缩减策略：

1. 子采样帧（1-8 FPS，取决于内容）。
2. 激进池化每帧的patch token（3x3或4x4双线性池化）。
3. 通过Q-former压缩，取16帧剪辑输出64个token。

每种权衡不同。子采样丢失时间细节。池化丢失空间细节。Q-former两者都丢失一点但节省token。

时间位置编码是另一个轴：模型如何知道第5帧在第6帧之前？选项包括简单1D时间RoPE（Video-LLaMA）、可学习时间嵌入（Video-LLaVA）和TMRoPE（Qwen2.5-VL，完整3D）。

## 核心概念

### Video-LLaMA：每剪辑Q-former + 音频分支

Video-LLaMA（2023）是第一个开放视频-LLM。架构：

- 16帧剪辑在2 FPS下（所以8秒）。
- 逐帧ViT特征 -> 视频Q-former，对所有16帧cross-attention -> 32个可学习查询 -> LLM。
- 并行音频分支：波形 -> ImageBind音频编码器 -> 音频Q-former -> 32个查询 -> LLM。

优势：音频-视觉联合推理。弱点：固定剪辑长度，无任意时间grounding。

### VideoChat和Video-LLaVA

VideoChat保留了Video-LLaMA的思想但去掉音频并简化。Video-LLaVA（Lin等人，2023）在图像和视频帧上训练单一视觉编码器（"对齐先于投影"），提供统一表示。两者都是冻结CLIP编码器 + MLP + LLM。

两者都不处理长视频。都是8-16帧系统。

### Qwen2.5-VL和TMRoPE

Qwen2.5-VL引入了TMRoPE——时间-模态旋转位置嵌入。每个patch token携带(t, h, w)位置，其中t是实际时间戳（不是帧索引）。

与简单时间嵌入的关键区别：

- 绝对时间，不是索引。模型看到"在4.2秒"而不是"在第15帧"。
- 每token旋转，不是每剪辑。每个视觉token按其时间戳独立旋转。
- 与动态FPS兼容。如果你这里以2 FPS采样，那里以4 FPS采样，TMRoPE原生处理不均匀间距。

TMRoPE启用"猫在第几秒跳？"查询。模型可以输出"在4.2秒"。Video-LLaMA只能说"剪辑早期"。

### 帧采样策略

均匀：在持续时间内均匀采样N帧。简单，丢失运动峰值。

动态FPS：根据运动强度自适应采样。光流或帧差分选择高运动段进行更密集采样。Qwen2.5-VL在此上训练。

事件驱动：运行轻量级检测器，在动作发生处采样更多。VideoAgent使用。

关键帧 + 上下文：在镜头边界处采样 + 几个相邻帧。用于电影内容。

### 每帧池化

在1 FPS和每帧576个token下，5分钟剪辑是172,800个token。用Qwen2.5-VL-72B的128k上下文可行但昂贵。

3x3双线性池化减少到每帧64个token -> 5分钟19,200个token。大多数任务的最佳点。

更激进池化（6x6 -> 每帧16个token）用于空间细节不太重要的代理工作流程。

### 四个视频基准

- VideoMME：全面视频理解，短 + 中 + 长。
- TempCompass：细粒度时间推理，"之前"/"之后"问题。
- EgoSchema：长视野第一人称视频。
- Video-MMMU：多模态多学科视频问题。

完整视频-VLM评估覆盖所有四个。它们强调不同轴——TempCompass全关于排序，EgoSchema关于3+分钟推理，VideoMME跨越持续时间。

### Grounding输出格式

时间grounding的输出格式：

- 自由文本："猫在4秒左右跳。"易于解析但不精确。
- 结构化JSON：`{"event": "jump", "start": 4.1, "end": 4.3}`。Qwen2.5-VL训练这个。
- 基于token：特殊`<time>4.1</time>` token与答案交错。Qwen2.5-VL的内部格式。

基于token对下游使用最准确。Qwen2.5-VL的JSON输出格式直接解析。

### 2026年最佳实践

2026年视频VLMs：

- 编码器：SigLIP 2带M-RoPE或TMRoPE（Qwen2.5-VL）。
- 帧采样：动态FPS（1-4，根据运动），带最大帧上限。
- 每帧池化：3x3双线性。
- 输出：带时间+事件字段的结构化JSON。
- 基准：VideoMME + TempCompass用于通用；EgoSchema用于长视野。

## 实际应用

`code/main.py`包括：

- 均匀和动态FPS帧采样器。
- 玩具时间grounding评估器：给定时间T的"真实"事件和模型输出，带容差评分准确率。
- 跨Video-LLaMA（16帧，Q-former）、Video-LLaVA（8帧，MLP）、Qwen2.5-VL（动态FPS + TMRoPE）的比较。

## 交付成果

本课程生成`outputs/skill-video-vlm-frame-planner.md`。给定视频任务（监控，动作识别，时间grounding，摘要），它选择帧采样器、池化因子、输出格式和预期准确率层。

## 练习

1. 对于3分钟烹饪演示，选择均匀 vs 动态FPS。用token计数证明。

2. TMRoPE具体添加了什么简单时间嵌入表无法做到的？

3. 编写VLM可以学习发出的时间grounding JSON模式。包括错误情况。

4. 阅读Video-LLaVA第3节关于"对齐先于投影"。为什么这比训练单独图像和视频编码器更好？

5. 给定VideoMME排行榜，截至2026年，顶级开放模型和顶级专有模型之间的差距是多少？该差距有多少可归因于时间编码 vs 基础LLM规模？

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Temporal grounding | "时间定位答案" | VLM输出事件发生时的特定时间范围 |
| TMRoPE | "时间-多模态RoPE" | 带绝对时间戳的3D旋转位置，Qwen2.5-VL使用 |
| Dynamic FPS | "运动感知采样" | 在高运动段采样更多帧，静态段更少 |
| Frame pooling | "每帧空间压缩" | 在LLM前用双线性插值减少每帧patch |
| Video Q-former | "剪辑压缩器" | cross-attention瓶颈，将N帧映射到K个可学习查询 |
| VideoMME | "视频基准" | 全面短/中/长视频基准，2500+样本 |

## 扩展阅读

- [Zhang等人 — Video-LLaMA (arXiv:2306.02858)](https://arxiv.org/abs/2306.02858)
- [Li等人 — VideoChat (arXiv:2305.06355)](https://arxiv.org/abs/2305.06355)
- [Lin等人 — Video-LLaVA (arXiv:2311.10122)](https://arxiv.org/abs/2311.10122)
- [Qwen团队 — Qwen2.5-VL (arXiv:2502.13923)](https://arxiv.org/abs/2502.13923)
- [Lin等人 — VILA-1.5 (arXiv:2312.07533)](https://arxiv.org/abs/2312.07533)