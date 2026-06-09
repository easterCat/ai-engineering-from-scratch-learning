# Qwen-VL家族与动态FPS视频

> Qwen-VL家族——Qwen-VL（2023），Qwen2-VL（2024），Qwen2.5-VL（2025），Qwen3-VL（2025）——是2026年最有影响力的开放视觉-语言模型血统。每一代都做出了一个决定性的架构押注，开放生态系统在十二个月内复制：通过M-RoPE的原生动态分辨率、带绝对时间对齐的动态FPS采样、ViT中的窗口注意力以及结构化代理输出格式。到Qwen3-VL时，方案已经稳定：具有原生宽高比输入的2D-RoPE-ViT编码器、MLP投影器到大型Qwen3语言基础，以及强调OCR、grounding和代理行为作为一等目标的训练阶段。本课程按时间顺序讲解家族，这样你就能理解为什么每个旋钮都在它所在的位置。

**类型：** 学习
**语言：** Python（标准库，M-RoPE编码器 + 动态FPS采样器）
**前置课程：** 阶段12·06（patch-n'-pack）
**时间：** 约120分钟

## 学习目标

- 计算M-RoPE的三轴旋转（时间，高度，宽度），并解释为什么需要所有三个轴。
- 为视频选择动态FPS采样策略，并推理每秒token数与事件检测准确率。
- 按顺序命名四个Qwen-VL代际升级以及每个启用的功能。
- 连接Qwen2.5-VL风格的JSON代理输出格式，并从VLM响应中解析结构化工具调用。

## 问题描述

Qwen-VL于2023年8月发布，是对LLaVA-1.5和BLIP-2的直接回应。Qwen团队针对的差距有三个方面：分辨率、视频和结构化输出。

分辨率：LLaVA-1.5在336x336下运行。对照片不错，对中文发票或密集电子表格截图无用。Qwen-VL的第一个创新是448x448和grounding边界框输出，让模型可以指向事物。

视频：Video-LLaMA堆叠逐帧编码器并将其输入LLM。它适用于短片段，不适用于时间轴是信号的多分钟视频。Qwen团队想要一个理解时间的单一编码器。

结构化输出：LLaVA发出自由形式文本。代理需要JSON。Qwen-VL在显式JSON输出格式上训练，包括边界框坐标作为文本。

每个Qwen-VL代都扩展了这三个轴之一。

## 核心概念

### Qwen-VL（2023年8月）

第一代：OpenCLIP ViT-bigG/14作为编码器（25亿参数），LLama兼容的Q-Former（1步，256查询），Qwen-7B基础。贡献：

- 448x448分辨率（当时开放VLM的SOTA）。
- Grounding：在具有显式坐标token输出的图像-文本对上训练。"The cat is at <box>(112, 204), (280, 344)</box>"。
- 从一开始就是中英文多语言训练。

当时的基准：在英语上与GPT-4V有竞争力，在中文上占主导地位。grounding监督是真正的亮点。

### Qwen2-VL（2024年9月）——M-RoPE和原生分辨率

Qwen2-VL用原生动态分辨率ViT编码器替换了固定分辨率 + Q-Former堆栈。主要更改：

- 原生动态分辨率。ViT接受任何能被28整除的HxW（patch 14，2倍空间合并）。1120x672图像（40x24合并patch）产生960个视觉token。无调整大小，无平铺，无缩略图。
- M-RoPE（多模态RoPE）。每个token携带3D位置（t, h, w）而不是1D。对于图像t=0，对于视频t = 帧索引。RoPE按每轴频率旋转查询/键向量。无位置嵌入表。
- MLP投影器。去掉Q-Former；使用2层MLP在合并patch token上。
- 带动态FPS的视频。默认以1-2 FPS采样视频，但模型接受任意帧数。

结果：Qwen2-VL-7B在几个多模态基准上匹配GPT-4o，并在DocVQA上击败它（94.5 vs 88.4）。架构更改是决定性的举措。

### Qwen2.5-VL（2025年2月）——动态FPS + 绝对时间

Qwen2.5-VL的重大转变是视频。动态FPS不仅仅是"需要时采样更多帧"。论文形式化：

- 绝对时间token。不是位置索引（帧0，1，2...），而是使用实际时间戳。"At 0:04, the cat jumps."模型看到`<time>0.04</time>` token与帧token交错。
- 动态FPS。慢镜头以1 FPS采样，动作以4+ FPS采样。用户或训练器选择；M-RoPE自适应。
- ViT中的窗口注意力。空间注意力是窗口化的（块内局部），以提高吞吐量；每几层全局注意力。
- 显式JSON输出格式。在工具调用数据上训练："{\"tool\": \"click\", \"coords\": [380, 220]}"。开箱即用的代理就绪。
- MRoPE-v2缩放。位置随最大输入大小缩放，因此10分钟视频不会耗尽频率范围。

基准：Qwen2.5-VL-72B在大多数视频基准上击败GPT-4o，在文档上匹配Gemini 2.0，并为GUI grounding设置开放模型SOTA（ScreenSpot：84%准确率 vs GPT-4o的38%）。

### Qwen3-VL（2025年11月）

Qwen3-VL是增量升级，巩固而非重新发明：更大的LLM backbone（Qwen3-72B），扩展的训练数据，改进的OCR，通过Qwen3"思考模式"更强的推理。ViT和M-RoPE保持不变。论文关注数据和训练改进而非架构。

血统要点：到2025年，Qwen-VL架构已经稳定。额外的代扩展计算和数据，而不是原语。

### 数学上的M-RoPE

经典RoPE使用配对坐标将维度为`d`的查询`q`按位置`m`旋转：

```
q_rot[2i]   = q[2i]   * cos(m * theta_i) - q[2i+1] * sin(m * theta_i)
q_rot[2i+1] = q[2i]   * sin(m * theta_i) + q[2i+1] * cos(m * theta_i)
theta_i     = 10000^(-2i/d)
```

M-RoPE将隐藏维度分成三个带。假设`d = 96`。分配32维给时间，32给高度，32给宽度。每个带按其自己的轴位置旋转。(t=5, h=10, w=20)的patch获得旋转`R_t(5)`，`R_h(10)`，`R_w(20)`应用于其三个带。

文本token使用`t = text_index, h = 0, w = 0`（或归一化选择），保持兼容性。视频帧使用`t = frame_time, h = row, w = col`。单图像使用`t = 0`。

好处是：一种位置编码处理文本、图像和视频，无需分支代码或不同的位置表。

### 动态FPS采样逻辑

给定持续时间`T`秒的视频和目标token预算`B`：

1. 计算你能负担的最大FPS：`fps_max = B / (T * tokens_per_frame)`。
2. 从`{1, 2, 4, 8}`中选择满足`fps <= fps_max`的目标FPS。
3. 如果运动高（光流启发式或显式用户请求），选择更高FPS。如果运动低，选择更低。
4. 在选定FPS下均匀采样；在帧之间插入`<time>t</time>` token。

Qwen2.5-VL隐式训练此逻辑；在推理时用户通过`fps`参数控制。60秒动作序列在4 FPS下，每帧81个token = 19440个token，在32k上下文中可管理。

### 结构化代理输出

Qwen2.5-VL的代理训练显式针对结构化工具调用：

```
{
  "tool": "mouse_click",
  "coords": [1024, 512],
  "button": "left",
  "modifier": null
}
```

解析是确定性的：对模型输出进行JSON.parse。相比自由形式的"click at (1024, 512)"需要正则表达式和歧义处理。这种转变是Qwen2.5-VL的ScreenSpot分数从Qwen2-VL的55%跃升到84%的原因。

## 实际应用

`code/main.py`实现：

- M-RoPE位置计算用于混合文本、图像patch和视频帧的打包序列。
- 动态FPS采样器：给定（持续时间，预算，运动级别），选择FPS并发出帧时间戳。
- 一个玩具Qwen2.5-VL JSON输出解析器，处理带坐标字段的工具调用响应。

运行它，然后在5分钟视频上将固定FPS换成动态FPS时感受差异。

## 交付成果

本课程生成`outputs/skill-qwen-vl-pipeline-designer.md`。给定视频任务（监控，代理，动作识别，无障碍），它发出Qwen2.5-VL配置（帧预算，FPS策略，窗口注意力标志，代理输出模式）和延迟估计。当你为视频产品部署Qwen-VL系列模型时使用此技能。

## 练习

1. 计算(t=3, h=5, w=7)的patch的M-RoPE旋转，隐藏维度48（每带16，基础theta 10000）。显示每个带中前三对的旋转角度。

2. 10分钟安防摄像头录像在1 FPS下产生多少帧？在384分辨率下3倍池化，总共多少token？Qwen2.5-VL的默认32k上下文能处理吗？

3. 为30秒网球对打 vs 30秒食谱演示 vs 30秒UI代理录像选择FPS。用动态FPS逻辑证明每个选择的合理性。

4. Qwen2.5-VL完全放弃了Q-Former。为什么简单MLP在2025年有效，但在2023年无效？（提示：数据规模和编码器质量。）

5. 将三个Qwen2.5-VL JSON工具调用输出解析为Python字典。格式错误的JSON什么会失败，Qwen手册推荐什么恢复策略？

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| M-RoPE | "多模态RoPE" | 3D旋转位置嵌入，隐藏维度中有时间、高度和宽度带 |
| Dynamic FPS | "智能采样" | 根据运动、持续时间和token预算为每个视频选择的帧采样率 |
| Absolute time token | "时间戳token" | `<time>t</time>`在序列中交错，因此模型看到实际秒数而非帧索引 |
| Window attention | "局部注意力" | 空间自注意力限制在小窗口内以提高速度；周期性添加全局注意力 |
| Structured agent output | "JSON模式" | 训练数据监督，教VLM发出带坐标和工具名称的可解析JSON |
| min_pixels / max_pixels | "分辨率界限" | 每请求Qwen2.5-VL控制，限制总像素数因此token数量 |
| Grounding | "指向它" | 输出边界框坐标作为文本token；从Qwen-VL v1开始使用 |

## 扩展阅读

- [Bai等人 — Qwen-VL (arXiv:2308.12966)](https://arxiv.org/abs/2308.12966)
- [Wang等人 — Qwen2-VL (arXiv:2409.12191)](https://arxiv.org/abs/2409.12191)
- [Qwen团队 — Qwen2.5-VL技术报告 (arXiv:2502.13923)](https://arxiv.org/abs/2502.13923)
- [Qwen团队 — Qwen3-VL (arXiv:2511.21631)](https://arxiv.org/abs/2511.21631)
- [Zhu等人 — InternVL3 (arXiv:2504.10479)](https://arxiv.org/abs/2504.10479)