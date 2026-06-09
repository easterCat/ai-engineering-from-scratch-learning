# 音频-语言模型：从Whisper到Audio Flamingo 3的弧线

> Whisper（Radford等人，2022年12月）解决了语音识别——68万小时弱监督多语言语音，简单的编码器-解码器transformer，一个使每个后续ASR发布都引用它的基准。但识别不是推理。询问"这段录音中有什么乐器"或"说话者表达什么情绪"或"第3分钟发生了什么"需要音频理解，而不是转录。Qwen-Audio，SALMONN，LTU和NVIDIA的Audio Flamingo 3（AF3，2025年7月）逐步构建了该栈：保留Whisper类编码器，加上Q-formers，在音频-文本指令数据上训练，添加思维链推理。本课程讲解这条弧线。

**类型：** 构建
**语言：** Python（标准库，log-Mel频谱图 + 音频Q-former骨架）
**前置课程：** 阶段6（语音和音频），阶段12·03（Q-Former）
**时间：** 约180分钟

## 学习目标

- 从波形计算log-Mel频谱图：加窗、FFT、滤波器组、对数变换。
- 比较编码器选项：Whisper编码器、BEATs、AF-Whisper混合。每种何时胜出。
- 构建音频Q-former：N个可学习查询cross-attention到频谱图patch。
- 解释级联（Whisper然后LLM）vs 端到端音频-LLM训练：为什么端到端在推理上扩展更好。

## 问题描述

语音识别已被Whisper解决。音频OCR是商品。但"商品"止于转录。如果模型不能对其听到的内容进行推理——时间、说话者、情绪、音乐结构、环境声音——仅转录无法驱动产品功能。

三个明显路线：

1. 级联：Whisper转录，LLM对转录进行推理。适用于纯语音场景。对音乐、环境音频、多说话者重叠、情绪失败。

2. 端到端音频-LLM：音频编码器将音频token直接输入LLM，跳过转录。保留声学信息（情绪、说话者、环境）。需要新训练数据。

3. 混合：音频编码器 + 文本解码器，既能转录又能推理。Qwen-Audio和Audio Flamingo选择这条路。

## 核心概念

### Log-Mel频谱图：输入特征

每个音频编码器从相同特征开始：log-Mel频谱图。

1. 重采样到16 kHz。
2. 短时傅里叶变换，25ms窗口，10ms跳跃。
3. 取FFT结果的幅度。
4. 应用Mel滤波器组（通常80个滤波器，对数间隔0-8000 Hz）以扭曲到感知频率。
5. 对数压缩（log(1 + x)）用于动态范围。

结果：形状为(T, 80)的2D数组，其中T是时间帧数。对于30秒剪辑在100 Hz帧率下：(3000, 80)。

### Whisper的编码器

Whisper的编码器是12层ViT风格transformer，将log-Mel频谱图作为时间帧序列处理。输出：每时间帧一个隐藏状态向量。

对于ASR，Whisper的解码器是cross-attention transformer，以编码器输出为条件生成文本token。标准编码器-解码器。

对于ALMs（音频-LLMs），你想要编码器输出作为不同LLM的输入。模式：Whisper编码器冻结，Q-former可训练，LLM冻结或调整。

### BEATs和音频特定编码器

Whisper在语音主导数据上训练。对音乐和环境音频较弱。

BEATs（Chen等人，2022）是在AudioSet上训练的自监督transformer。在相同参数计数下比Whisper更好地捕获音乐和环境声音。

AF-Whisper（Audio Flamingo 3的混合）：连接Whisper + BEATs特征作为音频输入。Whisper携带语言信号，BEATs携带声学信号。

### 音频Q-former

与BLIP-2的视觉Q-former相同模式。固定数量的可学习查询（通常32或64）cross-attention到音频编码器的输出帧。查询成为LLM消费的音频token。

训练对齐阶段：仅Q-former，在音频-文本对（AudioCaps，Clotho）上的对比 + 描述损失。指令阶段：端到端，解冻LLM，在指令数据上训练。

### 弧线——SALMONN，Qwen-Audio，AF3

SALMONN（Tang等人，2023）：Whisper + BEATs + Q-former + LLaMA。第一个具有严肃推理能力的开放音频-LLM。MMAU基准显示约0.55复合。

Qwen-Audio（Chu等人，2023）：类似架构，在更丰富数据集上训练，为多轮对话调整。MMAU约0.60。

LTU——Listen，Think，Understand（Gong等人，2023）：显式推理数据，专注于音频剪辑上的思维链。更小但更专注。

Audio Flamingo 3（Goel等人，2025年7月）：当前开放SOTA。8B LLM backbone（Qwen2 7B），Whisper-large编码器连接BEATs，64查询Q-former，在100万+音频-文本指令对上训练。MMAU 0.72，在某些子任务上匹配专有前沿。

AF3还引入音频按需思维链：模型可以选择性地在最终答案前发出思考token（"让我先识别乐器：..."）。启用思考时复杂推理任务准确率提升3-5个点。

### 级联 vs 端到端

级联管道：

1. Whishper转录音频 → 文本。
2. LLM对文本推理。

完美适用于"总结这个播客"。对以下失败：
- "这首歌的情绪是什么？"——情绪在声音中，不在文字中。
- "谁在说话，Alice还是Bob？"——需要说话人识别。
- "爆炸在第几秒发生？"——时间grounding在文本中丢失。
- "这是真实还是生成音频？"——深度伪造检测需要声学特征。

端到端保留声学信号。Qwen-Audio和AF3原生处理音乐、环境和情绪。

### 2026年生产方案

对于新音频理解产品：

- 如果：转录是目标，无音乐，无情绪推理，选择级联。
- 如果：音乐、情绪、多说话者或复杂音频推理，选择AF3 / Qwen-Audio系列。

级联更便宜更简单。端到端更有能力。

### MMAU——音频推理基准

MMAU（大规模多模态音频理解）是2024-2025年音频推理基准：

- 10,000个音频-文本QA对，跨语音、音乐、环境声音。
- 涵盖分类、时间推理、因果推理、开放式QA。
- 测试级联系统遗漏的内容。

开放SOTA（AF3）为0.72；专有前沿约0.78（Gemini 2.5 Pro，Claude Opus 4.7）。差距比VideoMME的开放-封闭差异小，表明音频-LLMs正在成熟。

## 实际应用

`code/main.py`：

- 在标准库中实现log-Mel频谱图计算：加窗、朴素DFT、Mel滤波器组。
- 音频Q-former骨架：给定编码器输出帧，计算Q、K、V、注意力，并发出N个token。
- 级联 vs 端到端在玩具任务上的比较。

## 交付成果

本课程生成`outputs/skill-audio-llm-pipeline-picker.md`。给定音频任务（转录、音乐标记、情绪推理、多说话者日记、环境分类），它选择级联、端到端AF3或混合。

## 练习

1. 计算30秒剪辑在16kHz、25ms窗口、10ms跳跃、80个Mel bin下的log-Mel频谱图维度。在48kHz下这如何变化？

2. 为什么Whisper在音乐上表现不佳？BEATs捕获了哪些Whisper没有的音频特征？

3. 64查询 vs 32查询的音频Q-former：在什么任务复杂度下64查询值得？32查询节省什么计算？

4. 阅读AF3第4节关于按需思考。提出三个思维链最有帮助的音频任务。

5. 使用AF3输出实现最小日记管道。你如何发出说话人变化信号？

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Log-Mel spectrogram | "Mel特征" | Mel滤波器组后的对数幅度值2D（时间，频率）数组 |
| Audio Q-former | "音频Perceiver" | 从音频编码器输出到固定长度查询的cross-attention瓶颈，馈送给LLM |
| Cascaded | "ASR然后LLM" | Whisper转录、文本LLM推理的管道；丢失声学信息 |
| End-to-end | "音频-LLM" | 音频特征通过Q-former直接进入LLM；保留声学信号 |
| BEATs | "音频AudioSet编码器" | 在AudioSet上训练的SSL transformer；在音乐+环境声音上强 |
| MMAU | "音频推理基准" | 10k QA对，跨语音、音乐、环境；2024评估标准 |
| On-demand thinking | "音频CoT" | 模型可以选择性地在最终答案前发出推理token，准确率提升3-5点 |

## 扩展阅读

- [Radford等人 — Whisper (arXiv:2212.04356)](https://arxiv.org/abs/2212.04356)
- [Chu等人 — Qwen-Audio (arXiv:2311.07919)](https://arxiv.org/abs/2311.07919)
- [Goel等人 — Audio Flamingo 3 (arXiv:2507.08128)](https://arxiv.org/abs/2507.08128)
- [Tang等人 — SALMONN (arXiv:2310.13289)](https://arxiv.org/abs/2310.13289)
- [Gong等人 — LTU (arXiv:2305.10790)](https://arxiv.org/abs/2305.10790)