# 神经音频编解码器 — EnCodec、SNAC、Mimi、DAC与语义-声学分离

> 2026年音频生成几乎全是标记。EnCodec、SNAC、Mimi和DAC将连续波形转换为transformer可以预测的离散序列。语义vs声学标记分离 — 第一个码本作为语义，其余作为声学 — 是Transformer以来音频最重要的架构转变。

**类型：** 学习
**语言：** Python
**前置条件：** 阶段6 · 02（频谱图），阶段10 · 11（量化），阶段5 · 19（子词标记化）
**时间：** ~60分钟

## 问题

语言模型处理离散标记。音频是连续的。如果你想要用于语音/音乐的LLM风格模型 — MusicGen、Moshi、Sesame CSM、VibeVoice、Orpheus — 你首先需要一个**神经音频编解码器**：一个学习的编码器将音频离散化为小词汇表的标记，以及一个匹配的解码器重建波形。

两个家族已经出现：

1. **重建优先的编解码器** — EnCodec、DAC。优化感知音频质量。标记是"声学的" — 它们捕获一切，包括说话人身份、音色、背景噪声。
2. **语义优先的编解码器** — Mimi（Kyutai）、SpeechTokenizer。强制第一个码本编码语言/音素内容（通常通过从WavLM蒸馏）。后续码本是声学细节。

2024-2026年的洞察：**纯重建编解码器在你尝试从文本生成时给你模糊的语音。** 编解码器标记上的LLM必须在同一码本中学习语言结构和声学结构，这不可扩展。分离它们 — 语义码本0，声学码本1-N — 是使Moshi和Sesame CSM工作的关键。

## 概念

![四种编解码器格局：EnCodec、DAC、SNAC（多尺度）、Mimi（语义+声学）](../assets/codec-comparison.svg)

### 核心技巧：残差向量量化（RVQ）

不是使用一个大码本（需要数百万个码才能获得好质量），所有现代音频编解码器使用**RVQ**：小型码本的级联。第一个码本量化编码器输出；第二个量化残差；等等。每个码本1024个码。8个码本=有效词汇量1024^8 = 10^24。

推断时，解码器每帧求和所有选择的码以重建。

### 2026年重要的四种编解码器

**EnCodec（Meta，2022）。** 基线。波形上的编码器-解码器，RVQ瓶颈。24 kHz，最多32个码本，默认4个码本@1.5 kbps。使用`1D conv + transformer + 1D conv`架构。被MusicGen使用。

**DAC（Descript，2023）。** RVQ与L2归一化码本、周期激活函数、改进损失。任何开源编解码器中最高重建保真度 — 有时12个码本与原始语音无法区分。44.1 kHz全频带。

**SNAC（Hubert Siuzdak，2024）。** 多尺度RVQ — 粗码本以低于细码本的帧率运行。有效建模音频层次：~12 Hz的粗"草图"加50 Hz的细节。被Orpheus-3B使用，因为层次结构很好地映射到基于LM的生成。

**Mimi（Kyutai，2024）。** 2026年游戏改变者。12.5 Hz帧率（极低），8个码本@4.4 kbps。码本0**从WavLM蒸馏** — 训练预测WavLM的语音内容特征。码本1-7是声学残差。这种分离驱动Moshi（课程15）和Sesame CSM。

### 帧率对语言建模很重要

更低帧率=更短序列=更快LM。

| 编解码器 | 帧率 | 1秒=N帧 | 适合 |
|---------|------|---------|------|
| EnCodec-24k | 75 Hz | 75 | 音乐、通用音频 |
| DAC-44.1k | 86 Hz | 86 | 高保真音乐 |
| SNAC-24k（粗） | ~12 Hz | 12 | AR-LM高效 |
| Mimi | 12.5 Hz | 12.5 | 流式语音 |

在12.5 Hz下，10秒语句只有125个编解码器帧 — transformer可以轻松预测它们。

### 语义vs声学标记

```
frame_t → [semantic_token_t, acoustic_token_0_t, acoustic_token_1_t, ..., acoustic_token_6_t]
```

- **语义标记（Mimi中的码本0）。** 编码说了什么 — 音素、单词、内容。通过辅助预测损失从WavLM蒸馏。
- **声学标记（码本1-7）。** 编码音色、说话人身份、韵律、背景噪声、精细细节。

AR LM首先预测语义标记（以文本为条件），然后预测声学标记（以语义+说话人参考为条件）。这种分解是现代TTS可以零样本克隆声音的原因：语义模型处理内容；声学模型处理音色。

### 2026年重建质量（比特每秒，更低比特率更好）

| 编解码器 | 比特率 | PESQ | ViSQOL |
|---------|--------|------|--------|
| Opus-20kbps | 20 kbps | 4.0 | 4.3 |
| EnCodec-6kbps | 6 kbps | 3.2 | 3.8 |
| DAC-6kbps | 6 kbps | 3.5 | 4.0 |
| SNAC-3kbps | 3 kbps | 3.3 | 3.8 |
| Mimi-4.4kbps | 4.4 kbps | 3.1 | 3.7 |

传统编解码器如Opus在每比特感知质量上仍然获胜。神经编解码器在**离散标记**（Opus不产生）和**生成模型质量**（LM用这些标记能做什么）上获胜。

## 构建

### 步骤1：使用EnCodec编码

```python
from encodec import EncodecModel
import torch

model = EncodecModel.encodec_model_24khz()
model.set_target_bandwidth(6.0)  # kbps

wav = torch.randn(1, 1, 24000)
with torch.no_grad():
    encoded = model.encode(wav)
codes, scale = encoded[0]
# codes: (1, n_codebooks, n_frames), dtype=int64
```

6 kbps下`n_codebooks=8`。每个码是0-1023（10位）。

### 步骤2：解码并测量重建

```python
with torch.no_grad():
    wav_recon = model.decode([(codes, scale)])

from torchaudio.functional import compute_deltas
import torch.nn.functional as F

mse = F.mse_loss(wav_recon[:, :, :wav.shape[-1]], wav).item()
```

### 步骤3：语义-声学分离（Mimi风格）

```python
from moshi.models import loaders
mimi = loaders.get_mimi()

with torch.no_grad():
    codes = mimi.encode(wav)  # shape (1, 8, frames@12.5Hz)

semantic = codes[:, 0]
acoustic = codes[:, 1:]
```

语义码本0与WavLM对齐。你可以训练文本到语义transformer — 比直接到音频小得多的词汇。然后单独的声码器到波形解码器以说话人参考为条件。

### 步骤4：为什么AR LM在编解码器标记上有效

对于Mimi 12.5 Hz × 8个码本的10秒语音片段：

```
N_tokens = 10 * 12.5 * 8 = 1000 tokens
```

1000个标记对transformer来说是微不足道的上下文。256M参数transformer可以在现代GPU上毫秒级生成10秒语音。

## 使用

将问题映射到编解码器：

| 任务 | 编解码器 |
|------|---------|
| 通用音乐生成 | EnCodec-24k |
| 最高保真重建 | DAC-44.1k |
| 语音上的AR LM（TTS） | SNAC或Mimi |
| 流式全双工语音 | Mimi（12.5 Hz） |
| 带文本的音效库 | EnCodec + T5条件 |
| 细粒度音频编辑 | DAC + 修复 |

经验法则：**如果你构建生成模型，从Mimi或SNAC开始。如果你构建压缩流水线，使用Opus。**

## 陷阱

- **太多码本。** 添加码本线性增加保真度但也线性增加LM序列长度。停在8-12。
- **帧率不匹配。** 在12.5 Hz Mimi上训练LM然后在50 Hz EnCodec上微调会静默失败。
- **假设所有码本相等。** 在Mimi中，码本0携带内容；丢失它会破坏可懂度。丢失码本7几乎不明显。
- **仅使用重建质量作为唯一指标。** 编解码器可以有很好的重建但如果语义结构不好则对基于LM的生成无用。

## 交付

保存为`outputs/skill-codec-picker.md`。为给定的生成或压缩任务选择编解码器。

## 练习

1. **简单。** 运行`code/main.py`。它实现一个玩具标量+残差量化器并测量添加码本时的重建误差。
2. **中等。** 安装`encodec`并在保留语音片段上比较1、4、8、32个码本。绘制PESQ或MSE vs 比特率。
3. **困难。** 加载Mimi。编码一个片段。将码本0替换为随机整数；解码。然后类似替换码本7。比较两种损坏 — 码本0损坏应破坏可懂度；码本7损坏应几乎不改变任何内容。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------|----------|
| RVQ | 残差量化 | 小型码本的级联；每个量化前一个残差。 |
| Frame rate | 编解码器速度 | 每秒多少个标记帧。更低=更快LM。 |
| Semantic codebook | 码本0（Mimi） | 从SSL特征蒸馏的码本；编码内容。 |
| Acoustic codebooks | 其他一切 | 音色、韵律、噪声、精细细节。 |
| PESQ / ViSQOL | 感知质量 | 与MOS相关的客观指标。 |
| EnCodec | Meta编解码器 | RVQ基线；被MusicGen使用。 |
| Mimi | Kyutai编解码器 | 12.5 Hz帧率；语义-声学分离；驱动Moshi。 |

## 延伸阅读

- [Défossez et al. (2023). EnCodec](https://arxiv.org/abs/2210.13438) — RVQ基线。
- [Kumar et al. (2023). Descript Audio Codec (DAC)](https://arxiv.org/abs/2306.06546) — 最高保真开源。
- [Siuzdak (2024). SNAC](https://arxiv.org/abs/2410.14411) — 多尺度RVQ。
- [Kyutai (2024). Mimi codec](https://kyutai.org/codec-explainer) — 语义-声学分离，WavLM蒸馏。
- [Borsos et al. (2023). AudioLM](https://arxiv.org/abs/2209.03143) — 两阶段语义/声学范式。
- [Zeghidour et al. (2021). SoundStream](https://arxiv.org/abs/2107.03312) — 原始可流式RVQ编解码器。
