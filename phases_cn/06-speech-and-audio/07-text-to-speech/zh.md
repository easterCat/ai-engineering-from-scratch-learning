# 文本转语音（TTS） — 从Tacotron到F5和Kokoro

> ASR将语音反转为文本；TTS将文本反转为语音。2026年的工具栈由三部分组成：文本→标记，标记→mel，mel→波形。每一部分都有一个适合笔记本电脑的默认模型。

**类型：** 构建
**语言：** Python
**前置条件：** 阶段6 · 02（频谱图与Mel），阶段5 · 09（Seq2Seq），阶段7 · 05（完整Transformer）
**时间：** ~75分钟

## 问题

你有一个字符串："Please remind me to water the plants at 6 pm." 你需要一个3秒的音频片段，听起来自然，有正确的韵律（停顿、重音），以正确的元音发音"plants"，并在CPU上运行低于300 ms以用于实时语音助手。你还需要交换声音，处理代码切换输入（"remind me at 6 pm, daijoubu?"），并且不要在名字上尴尬。

现代TTS流水线如下：

1. **文本前端。** 归一化文本（日期、数字、电子邮件），转换为音素或子词标记，预测韵律特征。
2. **声学模型。** 文本→mel频谱图。Tacotron 2（2017），FastSpeech 2（2020），VITS（2021），F5-TTS（2024），Kokoro（2024）。
3. **声码器。** Mel→波形。WaveNet（2016），WaveRNN，HiFi-GAN（2020），BigVGAN（2022），2024+的神经编解码器声码器。

在2026年，声学+声码器的分割与端到端扩散和流匹配模型变得模糊。但三部分的心智模型对于调试仍然成立。

## 概念

![Tacotron、FastSpeech、VITS、F5/Kokoro并排](../assets/tts.svg)

**Tacotron 2（2017）。** Seq2seq：字符嵌入→BiLSTM编码器→位置敏感注意力→自回归LSTM解码器发出mel帧。慢（AR），长文本不稳定。仍被引用为基线。

**FastSpeech 2（2020）。** 非自回归。持续时间预测器输出每个音素获得多少mel帧。单遍，比Tacotron快10倍。失去一些自然度（单调对齐）但到处部署。

**VITS（2021）。** 联合训练编码器+基于流的持续时间+HiFi-GAN声码器端到端，使用变分推断。高质量，单一模型。2022-2024年主导开源TTS。变体：YourTTS（多说话人零样本），XTTS v2（2024，Coqui）。

**F5-TTS（2024）。** 流匹配上的扩散transformer。自然韵律，5秒参考音频的零样本语音克隆。2026年开源TTS排行榜顶部。335M参数。

**Kokoro（2024）。** 小型（82M），CPU可运行，实时使用中最佳英语TTS。封闭词汇表英语专用，apache-2.0。

**OpenAI TTS-1-HD、ElevenLabs v2.5、Google Chirp-3。** 商业最先进。ElevenLabs v2.5情感标签（"[whispered]"、"[laughing]"）和角色声音在2026年主导有声读物制作。

### 声码器演变

| 时代 | 声码器 | 延迟 | 质量 |
|------|--------|------|------|
| 2016 | WaveNet | 仅离线 | 发布时SOTA |
| 2018 | WaveRNN | 约实时 | 良好 |
| 2020 | HiFi-GAN | 100×实时 | 接近人类 |
| 2022 | BigVGAN | 50×实时 | 跨说话人/语言泛化 |
| 2024 | SNAC、DAC（神经编解码器） | 与AR模型集成 | 离散标记，比特高效 |

到2026年，大多数"TTS"模型是端到端从文本到波形；mel频谱图是内部表示。

### 评估

- **MOS（平均意见分数）。** 1-5分，众包。仍是黄金标准；非常慢。
- **CMOS（比较MOS）。** A-vs-B偏好。每次标注更紧的置信区间。
- **UTMOS、DNSMOS。** 无参考神经MOS预测器。用于排行榜。
- **CER（字符错误率）通过ASR。** 将TTS输出通过Whisper，针对输入文本计算CER。可懂度的代理。
- **SECS（说话人嵌入余弦相似度）。** 语音克隆质量。

2026年LibriTTS test-clean上的数据：

| 模型 | UTMOS | CER（通过Whisper） | 大小 |
|------|-------|-------------------|------|
| Ground truth | 4.08 | 1.2% | — |
| F5-TTS | 3.95 | 2.1% | 335M |
| XTTS v2 | 3.81 | 3.5% | 470M |
| VITS | 3.62 | 3.1% | 25M |
| Kokoro v0.19 | 3.87 | 1.8% | 82M |
| Parler-TTS Large | 3.76 | 2.8% | 2.3B |

## 构建

### 步骤1：音素化输入

```python
from phonemizer import phonemize
ph = phonemize("Hello world", language="en-us", backend="espeak")
# 'həloʊ wɜːld'
```

音素是通用桥梁。避免将原始文本馈送到VITS级别质量以下的任何内容。

### 步骤2：运行Kokoro（2026年CPU默认）

```python
from kokoro import KPipeline
tts = KPipeline(lang_code="a")  # "a" = 美式英语
audio, sr = tts("Please remind me to water the plants at 6 pm.", voice="af_bella")
# audio: float32 tensor, sr=24000
```

离线运行，单文件，82M参数。

### 步骤3：使用F5-TTS进行语音克隆

```python
from f5_tts.api import F5TTS
tts = F5TTS()
wav = tts.infer(
    ref_file="my_voice_5s.wav",
    ref_text="The quick brown fox jumps over the lazy dog.",
    gen_text="Please remind me to water the plants.",
)
```

传入5秒参考片段+其转录；F5克隆韵律和音色。

### 步骤4：从头构建HiFi-GAN声码器

太大而无法放入教程脚本，但形状是：

```python
class HiFiGAN(nn.Module):
    def __init__(self, mel_channels=80, upsample_rates=[8, 8, 2, 2]):
        super().__init__()
        # 4个上采样块，总共256倍从mel率到音频率
        ...
    def forward(self, mel):
        return self.blocks(mel)  # -> 波形
```

训练：对抗（判别器在短窗口上）+ mel频谱图重建损失 + 特征匹配损失。已商品化 — 使用`hifi-gan`仓库或nvidia-NeMo的预训练检查点。

### 步骤5：完整流水线（伪代码）

```python
text = "Please remind me at 6 pm."
phones = phonemize(text)
mel = acoustic_model(phones, speaker=alice)      # [T, 80]
wav = vocoder(mel)                                # [T * 256]
soundfile.write("out.wav", wav, 24000)
```

## 使用

2026年的工具栈：

| 情况 | 选择 |
|------|------|
| 实时英语语音助手 | Kokoro（CPU）或XTTS v2（GPU） |
| 5秒参考的语音克隆 | F5-TTS |
| 商业角色声音 | ElevenLabs v2.5 |
| 有声读物叙述 | ElevenLabs v2.5或XTTS v2 + 微调 |
| 低资源语言 | 在5-20小时目标语言数据上训练VITS |
| 表现力/情感标签 | ElevenLabs v2.5或StyleTTS 2微调 |

截至2026年的开源领导者：**F5-TTS用于质量，Kokoro用于效率**。除非你是历史学家，否则不要使用Tacotron。

## 陷阱

- **没有文本归一化器。** "Dr. Smith"读作"Doctor"还是"Drive"？"2026"读作"twenty twenty six"还是"two zero two six"？在音素化器*之前*归一化。
- **OOV专有名词。** "Ghumare" → "ghyu-mair"？为未知标记部署回退字素到音素模型。
- **削波。** 声码器输出很少削波，但推断时mel缩放不匹配可能超过±1.0。始终`np.clip(wav, -1, 1)`。
- **采样率不匹配。** Kokoro输出24 kHz；你的下游流水线期望16 kHz → 重采样或获得混叠。

## 交付

保存为`outputs/skill-tts-designer.md`。为给定的声音、延迟和语言目标设计TTS流水线。

## 练习

1. **简单。** 运行`code/main.py`。从玩具词汇构建音素字典，估计每个音素的持续时间，并打印假"mel"调度。
2. **中等。** 安装Kokoro，以声音`af_bella`和`am_adam`合成相同句子。比较音频持续时间和主观质量。
3. **困难。** 录制你自己的5秒参考片段。使用F5-TTS克隆它。报告参考和克隆输出之间的SECS。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------|----------|
| Phoneme | 声音单元 | 抽象声音类；英语39个（ARPABet）。 |
| Duration predictor | 每个音素持续多久 | 非AR模型输出；每音素整数帧。 |
| Vocoder | Mel → 波形 | 将mel-spec映射到原始样本的神经网络。 |
| HiFi-GAN | 标准声码器 | 基于GAN；2020-2024年主导。 |
| MOS | 主观质量 | 人类评分者的1-5平均意见分数。 |
| SECS | 语音克隆指标 | 目标和输出说话人嵌入之间的余弦相似度。 |
| F5-TTS | 2024开源SOTA | 流匹配扩散；零样本克隆。 |
| Kokoro | CPU英语领导者 | 82M参数模型，Apache 2.0。 |

## 延伸阅读

- [Shen et al. (2017). Tacotron 2](https://arxiv.org/abs/1712.05884) — seq2seq基线。
- [Kim, Kong, Son (2021). VITS](https://arxiv.org/abs/2106.06103) — 端到端基于流。
- [Chen et al. (2024). F5-TTS](https://arxiv.org/abs/2410.06885) — 当前开源SOTA。
- [Kong, Kim, Bae (2020). HiFi-GAN](https://arxiv.org/abs/2010.05646) — 2026年仍在部署的声码器。
- [Kokoro-82M on HuggingFace](https://huggingface.co/hexgrad/Kokoro-82M) — 2024年CPU友好英语TTS。
