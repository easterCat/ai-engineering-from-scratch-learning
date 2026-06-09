# 音频基础 — 波形、采样、傅里叶变换

> 波形是原始信号。频谱图是表示形式。Mel特征是机器学习友好的形式。每个现代ASR和TTS流水线都遵循这个阶梯，第一级是理解采样和傅里叶。

**类型：** 学习
**语言：** Python
**前置条件：** 阶段1 · 06（向量与矩阵），阶段1 · 14（概率分布）
**时间：** ~45分钟

## 问题

麦克风产生压力-时间信号。你的神经网络消耗张量。它们之间存在一系列约定，当违反这些约定时，会产生静默的bug：模型训练正常但WER翻倍，或TTS产生嘶嘶声，或语音克隆系统记住了麦克风而不是说话者。

语音系统中的每个bug都追溯到以下三个问题之一：

1. 数据以什么采样率录制，模型期望什么采样率？
2. 信号是否存在混叠？
3. 你是在原始样本上操作还是在频率表示上操作？

正确解决这些问题，阶段6的其余部分就变得可行。如果搞错了，即使是Whisper-Large-v4也会产生垃圾。

## 概念

![波形、采样、DFT和频率箱可视化](../assets/audio-fundamentals.svg)

**波形。** 一维浮点数组，值在`[-1.0, 1.0]`范围内。按样本编号索引。要转换为秒，除以采样率：`t = n / sr`。16 kHz的10秒片段是160,000个浮点数的数组。

**采样率（sr）。** 每秒采样数。2026年的常见采样率：

| 采样率 | 用途 |
|--------|------|
| 8 kHz | 电话、传统VOIP。奈奎斯特在4 kHz处会杀死辅音。避免用于ASR。 |
| 16 kHz | ASR标准。Whisper、Parakeet、SeamlessM4T v2都使用16 kHz。 |
| 22.05 kHz | 旧模型的TTS vocoder训练。 |
| 24 kHz | 现代TTS（Kokoro、F5-TTS、xTTS v2）。 |
| 44.1 kHz | CD音频、音乐。 |
| 48 kHz | 电影、专业音频、高保真TTS（VALL-E 2、NaturalSpeech 3）。 |

**奈奎斯特-香农。** 采样率`sr`可以明确表示最高`sr/2`的频率。`sr/2`边界是*奈奎斯特频率*。超过奈奎斯特的频率会被*混叠*——折叠到较低频率——并损坏信号。下采样前始终进行低通滤波。

**位深度。** 16位PCM（有符号int16，范围±32,767）是通用的交换格式。音乐使用24位，内部DSP使用32位浮点。像`soundfile`这样的库读取int16但在`[-1, 1]`中暴露float32数组。

**傅里叶变换。** 任何有限信号都是不同频率正弦波的和。离散傅里叶变换（DFT）计算`N`个样本的`N`个复系数——每个频率箱一个。`箱k`映射到频率`k · sr / N` Hz。幅度是该频率的振幅，角度是相位。

**FFT。** 快速傅里叶变换：当`N`是2的幂时，DFT的`O(N log N)`算法。每个音频库在底层都使用FFT。16 kHz的1024样本FFT给出512个可用频率箱，跨度0-8 kHz，分辨率为15.6 Hz。

**分帧+加窗。** 我们不对整个片段进行FFT。我们将其切割成重叠的*帧*（通常25 ms，10 ms跳步），每帧乘以窗函数（Hann、Hamming）以消除边缘不连续性，然后对每帧进行FFT。这就是短时傅里叶变换（STFT）。课程02从此处继续。

## 构建

### 步骤1：读取片段并绘制波形

`code/main.py`仅使用标准库`wave`模块来保持演示无依赖。生产中你会使用`soundfile`或`torchaudio.load`（两者都返回`(waveform, sr)`元组）：

```python
import soundfile as sf
waveform, sr = sf.read("clip.wav", dtype="float32")  # shape (T,), sr=int
```

### 步骤2：从基本原理合成正弦波

```python
import math

def sine(freq_hz, sr, seconds, amp=0.5):
    n = int(sr * seconds)
    return [amp * math.sin(2 * math.pi * freq_hz * i / sr) for i in range(n)]
```

16 kHz的440 Hz正弦波（音乐会A）持续1秒是16,000个浮点数。使用`wave.open(..., "wb")`以16位PCM编码写入。

### 步骤3：手动计算DFT

```python
def dft(x):
    N = len(x)
    out = []
    for k in range(N):
        re = sum(x[n] * math.cos(-2 * math.pi * k * n / N) for n in range(N))
        im = sum(x[n] * math.sin(-2 * math.pi * k * n / N) for n in range(N))
        out.append((re, im))
    return out
```

`O(N²)` — 对于`N=256`确认正确性足够，但对实际音频无用。实际代码调用`numpy.fft.rfft`或`torch.fft.rfft`。

### 步骤4：找到主导频率

幅度峰值索引`k_star`映射到频率`k_star * sr / N`。在440 Hz正弦波上运行应返回箱`440 * N / sr`处的峰值。

### 步骤5：演示混叠

以10 kHz采样7 kHz正弦波（奈奎斯特=5 kHz）。7 kHz音调高于奈奎斯特，折叠到`10 − 7 = 3 kHz`。FFT峰值出现在3 kHz处。这是经典的混叠演示，也是每个DAC/ADC都配备砖墙低通滤波器的原因。

## 使用

2026年你实际会使用的工具栈：

| 任务 | 库 | 原因 |
|------|-----|------|
| 读写WAV/FLAC/OGG | `soundfile`（libsndfile包装器） | 最快、稳定、返回float32。 |
| 重采样 | `torchaudio.transforms.Resample`或`librosa.resample` | 内置正确的抗混叠。 |
| STFT / Mel | `torchaudio`或`librosa` | GPU友好；PyTorch生态系统。 |
| 实时流式处理 | `sounddevice`或`pyaudio` | 跨平台PortAudio绑定。 |
| 检查文件 | `ffprobe`或`soxi` | CLI、快速、报告sr/通道/编解码器。 |

决策规则：**在匹配其他任何内容之前先匹配采样率**。Whisper期望16 kHz单声道float32。传入44.1 kHz立体声会得到看起来像模型bug的垃圾。

## 交付

保存为`outputs/skill-audio-loader.md`。该技能帮助你检查音频输入是否符合下游模型的期望，并在不匹配时正确重采样。

## 练习

1. **简单。** 在16 kHz下合成220 Hz + 440 Hz + 880 Hz的1秒混合。运行DFT。确认在预期箱处有三个峰值。
2. **中等。** 以48 kHz录制你声音的3秒WAV。使用`torchaudio.transforms.Resample`（带抗混叠）下采样到16 kHz，然后使用朴素抽取（每三个样本取一个）下采样到16 kHz。对两者进行FFT。混叠出现在哪里？
3. **困难。** 仅使用`math`和步骤3中的DFT从头构建STFT。帧大小400，跳步160，Hann窗。使用`matplotlib.pyplot.imshow`绘制幅度。这是课程02的频谱图。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------|----------|
| 采样率 | 每秒采样数 | ADC测量信号的频率（Hz）。 |
| 奈奎斯特 | 可以表示的最大频率 | `sr/2`；其以上的能量会混叠回来。 |
| 位深度 | 每个样本的分辨率 | `int16` = 65,536级；`float32` = `[-1, 1]`中24位精度。 |
| DFT | 序列的傅里叶变换 | `N`个样本 → `N`个复频率系数。 |
| FFT | 快速DFT | `O(N log N)`算法，要求`N` = 2的幂。 |
| 箱 | 频率列 | `k · sr / N` Hz；分辨率 = `sr / N`。 |
| STFT | 底层的频谱图 | 随时间分帧+加窗的FFT。 |
| 混叠 | 奇怪的频率幽灵 | 奈奎斯特以上的能量镜像到较低的箱。 |

## 延伸阅读

- [Shannon (1949). Communication in the Presence of Noise](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) — 采样定理背后的论文。
- [Smith — The Scientist and Engineer's Guide to Digital Signal Processing](https://www.dspguide.com/ch8.htm) — 免费的权威DSP教科书。
- [librosa docs — audio primer](https://librosa.org/doc/latest/tutorial.html) — 带代码的实践演练。
- [Heinrich Kuttruff — Room Acoustics (6th ed.)](https://www.routledge.com/Room-Acoustics/Kuttruff/p/book/9781482260434) — 关于为什么真实音频不是纯正弦波的参考。
- [Steve Eddins — FFT Interpretation notebook](https://blogs.mathworks.com/steve/2020/03/30/fft-spectrum-and-spectral-densities/) — 10分钟内理解频率箱直觉。
