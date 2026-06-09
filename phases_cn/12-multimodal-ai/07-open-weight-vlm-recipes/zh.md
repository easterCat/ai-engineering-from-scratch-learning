# 开放权重VLM方案：真正重要的是什么

> 2024-2026年开放权重VLM文献是消融表的森林。Apple的MM1测试了图像编码器、连接器和数据混合的13种组合。Allen AI的Molmo证明详细的人工描述优于GPT-4V蒸馏。Cambrian-1运行了20多个编码器比较。Idefics2将五轴设计空间形式化。Prismatic VLMs在受控基准上比较了27种训练方案。从所有这些噪音中，少量结果在论文中成立：图像编码器比连接器架构更重要，数据混合比两者都更重要，详细的人工描述优于蒸馏合成数据。本课程阅读这些表格，这样你就不必亲自阅读。

**类型：** 学习 + 实验室
**语言：** Python（标准库，消融表解析器 + 方案选择器）
**前置课程：** 阶段12·05（LLaVA基线）
**时间：** 约180分钟

## 学习目标

- 命名五轴VLM设计空间：图像编码器、连接器、LLM、数据混合、分辨率调度。
- 阅读MM1 / Idefics2 / Cambrian-1消融表，并预测哪个旋钮移动给定基准。
- 给定计算预算和任务混合，为新VLM选择方案（编码器、连接器、数据、分辨率）。
- 解释为什么详细的人工描述在相同token计数下优于GPT-4V蒸馏。

## 问题描述

存在数百个开放权重VLM。"良好"与"最先进"之间的差距大多不是架构。而是数据、分辨率调度和编码器选择。当你的模型表现不佳时，知道首先调整哪个旋钮可以为你节省500万GPU小时的错误。

2023年浪潮（LLaVA-1.5，InstructBLIP，MiniGPT-4）在描述对预训练 + LLaVA-Instruct-150k上运行。良好的基线。在MMMU上达到约35%。

2024年浪潮（MM1，Idefics2，Molmo，Cambrian-1，Prismatic VLMs）运行了详尽的消融。结果令人惊讶且实用。

## 核心概念

### 五轴设计空间

Idefics2（Laurençon等人，2024）命名了这些轴：

1. 图像编码器。CLIP ViT-L/14，SigLIP SO400m/14，DINOv2 ViT-g/14，InternViT-6B。编码器在patch大小、分辨率和预训练目标上不同。
2. 连接器。MLP（2-4层），Q-Former（32查询 + cross-attn），Perceiver Resampler（64查询），C-Abstractor（卷积 + 双线性池化）。
3. 语言模型。Llama-3 8B / 70B，Mistral 7B，Phi-3，Gemma-2，Qwen2.5。LLM大小是主要的参数成本。
4. 训练数据。描述对（CC3M，LAION），交错（OBELICS，MMC4），指令（LLaVA-Instruct，ShareGPT4V，PixMo，Cauldron）。
5. 分辨率调度。固定224/336/448，AnyRes，原生动态。训练期间逐步增加或恒定。

每个生产VLM在每个轴上做出选择。MMMU分数的大部分方差由轴1、4和5解释——而不是由你选择的连接器解释。

### 轴1：编码器 > 连接器

MM1第3.2节显示：从CLIP ViT-L/14切换到SigLIP SO400m/14增加了3+个MMMU点。将连接器从MLP切换到Perceiver Resampler增加了不到1个点。Idefics2复制了：SigLIP > CLIP，Q-Former ≈ MLP ≈ Perceiver在相同token计数下。

Cambrian-1的"Cambrian Vision Encoders Match-Up"（Tong等人，2024）在视觉中心基准（CV-Bench）上运行了20多个编码器。排行榜顶部是DINOv2和SigLIP的混合；CLIP在中间；ImageBind和ViT-MAE较低。从CLIP ViT-L到DINOv2 ViT-g/14的差距在CV-Bench上约5-7个点。

2026年开放VLMs的默认编码器是SigLIP 2 SO400m/14，用于语义+密集特征，有时与DINOv2 ViT-g/14特征连接（Cambrian的"Spatial Vision Aggregator"这样做）。

### 轴2：连接器设计无关紧要

MM1、Idefics2、Prismatic和MM-Interleaved都得出相同结论：在固定视觉token计数下，连接器架构几乎不重要。在池化patch上的2层MLP在相同token预算下与32查询Q-Former性能在1个点内。

重要的是token计数。更多视觉token = 更多LLM计算 = 更好性能直到某一点，然后收益递减。每图像64个token对OCR来说太少。576-1024个token是大多数开放VLMs的最佳点。2048+仅对文档和图表有帮助。

Q-Former vs MLP是成本问题，不是质量问题：Q-Former将token限制在32-64，无论图像分辨率如何；MLP发出所有patch token。对于高分辨率输入，Q-Former节省LLM上下文；对于低分辨率，差异是噪音。

### 轴3：LLM大小设定上限

将LLM从7B加倍到13B在每个VLM论文中可靠地增加2-4个MMMU点。在70B时，你饱和大多数基准测试。VLM的多模态推理上限是LLM的文本推理上限——视觉编码器只能为其提供信息，不能为其推理。

这就是为什么Qwen2.5-VL-72B和Claude Opus 4.7碾压MMMU-Pro和ScreenSpot-Pro：语言大脑巨大。7B VLM无法通过巧妙的连接器设计替代70B VLM。

### 轴4：数据——详细人工描述优于蒸馏

Molmo + PixMo（Deitke等人，2024）是2024年每个人都应该阅读的结果。Allen AI让人类标注者用1-3分钟密集语音转文本方式描述图像，产生71.2万密集描述图像。训练数据中没有GPT-4V蒸馏。

Molmo-72B在11个基准中的11个上击败了Llama-3.2-90B-Vision。差异不是架构——而是描述质量。详细人工描述每图像包含比简短网络描述多5-10倍的信息，并在GPT-4V蒸馏产生幻觉时保持事实基础。

ShareGPT4V（Chen等人，2023）和Cauldron（Idefics2）遵循相同的剧本，混合人工 + GPT-4V描述。趋势很明确：对于2026年前沿，描述密度 > 描述数量 > 蒸馏便利性。

### 轴5：分辨率及其调度

Idefics2的消融：384 -> 448增加1-2个点。448 -> 980使用图像分割（AnyRes）在OCR基准上再增加3-5个点。平坦分辨率训练在中等准确率上达到平台期；分辨率逐步增加（从224开始，结束于448或原生）训练更快，结束更高。

Cambrian-1运行了分辨率与token的权衡：在固定计算下，你可以在较低分辨率下拥有更多token，或在较高分辨率下拥有更少token。较高分辨率在OCR上胜出；较低分辨率更多token在一般场景理解上胜出。

2026年生产方案：阶段1在384固定分辨率下训练，阶段2在OCR密集任务中使用动态分辨率最高1280。

### Prismatic受控比较

Prismatic VLMs（Karamcheti等人，2024）是控制所有轴的论文。相同的13B LLM，相同的指令数据，相同的评估——每次只有一个轴变化。结果：

- 每图像视觉token计数解释约60%的方差。
- 编码器选择解释约20%。
- 连接器架构解释约5%。
- 其他所有（数据混合，调度器，学习率）剩余约15%。

这是一个粗略的分解，但它是文献中"我应该首先消融什么"的最干净答案。

### 2026年选择器

根据证据，2026年新项目的默认开放VLM方案：

- 编码器：SigLIP 2 SO400m/14在原生分辨率下带NaFlex，如果需要分割/grounding则与DINOv2 ViT-g/14连接。
- 连接器：patch token上的2层MLP。除非你受token限制，否则跳过Q-Former。
- LLM：Qwen2.5 / Llama-3.1 / Gemma 2，7B用于成本，70B用于质量，由目标延迟选择。
- 数据：PixMo + ShareGPT4V + Cauldron，加上任务特定的指令数据。
- 分辨率：动态（最小256，最长边最大1280像素）。
- 调度：阶段1对齐（仅投影器），阶段2完全微调，阶段3任务特定微调。

这些默认值中的每一个都可以追溯到本课程末尾引用的论文中的实测消融。

## 实际应用

`code/main.py`是一个消融表解析器和方案选择器。它编码了MM1和Idefics2消融表（精简版），并让你查询：

- "给定预算X和任务Y，哪个方案胜出？"
- "如果我在7B Llama上将SigLIP换成CLIP，预期的MMMU差异是什么？"
- "对于80%置信度的答案，我应该首先消融哪个轴？"

输出是带有预期基准差异和"首先消融"建议的排名方案列表。

## 交付成果

本课程生成`outputs/skill-vlm-recipe-picker.md`。给定目标任务混合、计算预算和延迟目标，它发出完整方案（编码器，连接器，LLM，数据混合，分辨率调度），并引用支持每个选择的消融。阻止工程师在每次新VLM项目开始时重新发明Idefics2消融表。

## 练习

1. 阅读MM1第3.2节。对于固定2B LLM在50M图像预算下，哪个编码器胜出？如果LLM是13B，答案会翻转吗？为什么？

2. Cambrian-1发现连接DINOv2 + SigLIP在视觉中心基准上优于单独使用，但在MMMU上没有增加信号。预测哪些基准提升，哪些保持平坦。

3. 你的目标是2B LLM上的移动UI代理。选择编码器、连接器、分辨率和数据混合。用特定消融表证明每个选择的合理性。

4. Molmo发布4B和72B模型。4B与封闭7B VLMs有竞争力；72B在11/11基准上击败Llama-3.2-90B-Vision。这告诉你关于LLM大小平台假设什么？

5. 设计一个消融表，在7B VLM上分离数据混合质量和编码器质量。最少需要多少次训练运行？提出四个轴设置。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Ablation | "转动一个旋钮" | 训练多次运行，恰好在一个设计空间轴上不同，其他所有保持不变 |
| Connector | "桥接"/"投影器" | 将视觉编码器输出映射到LLM token空间的可训练模块（MLP，Q-Former，Perceiver） |
| Detailed human caption | "密集描述" | 多句子人工编写的描述（通常80-300个token），比网络alt文本更丰富 |
| Distillation | "GPT-4V描述" | 由更强的专有VLM生成的训练数据；方便但容易继承幻觉 |
| AnyRes / dynamic res | "高分辨率路径" | 通过平铺或M-RoPE提供大于编码器原生分辨率图像的策略 |
| Resolution ramp | "课程学习" | 从低分辨率开始并增加的训练调度，加速对齐学习 |
| Vision-centric bench | "CV-Bench / BLINK" | 强调细粒度视觉感知而非语言密集推理的评估 |
| PixMo | "Molmo的数据" | Allen AI的71.2万密集描述图像数据集；人类语音转录为密集描述 |

## 扩展阅读

- [McKinzie等人 — MM1 (arXiv:2403.09611)](https://arxiv.org/abs/2403.09611)
- [Laurençon等人 — Idefics2 / 构建VLMs什么重要 (arXiv:2405.02246)](https://arxiv.org/abs/2405.02246)
- [Deitke等人 — Molmo和PixMo (arXiv:2409.17146)](https://arxiv.org/abs/2409.17146)
- [Tong等人 — Cambrian-1 (arXiv:2406.16860)](https://arxiv.org/abs/2406.16860)
- [Karamcheti等人 — Prismatic VLMs (arXiv:2402.07865)](https://arxiv.org/abs/2402.07865)