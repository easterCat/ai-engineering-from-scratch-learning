# 频谱图、Mel标度与音频特征

> 神经网络不能很好地处理原始波形。它们处理频谱图。它们处理mel频谱图更好。2026年的每个ASR、TTS和音频分类器都依赖于这个单一的预处理选择。

**类型：** 构建
**语言：** Python
**前置条件：** 阶段6 · 01（音频基础）
**时间：** ~45分钟

## 问题

取一个10秒的16 kHz片段。那是160,000个浮点数，都在`[-1, 1]`中，与"狗叫"或"单词cat"标签几乎完全不相关。原始波形包含信息，但模型无法轻易提取的形式。相隔100 ms的两个相同音素具有完全不同的原始样本。

频谱图解决了这个问题。它在人类感知忽略它的地方折叠时间细节（微秒抖动），并在感知关注的地方保留结构（哪些频率有能量，在~10-25 ms的时间窗口内）。

Mel频谱图更进一步。人类对音高是对数感知的：100 Hz与200 Hz听起来"距离相同"，就像1000 Hz与2000 Hz。Mel标度扭曲频率轴以匹配。Mel标度频谱图是2010年至2026年语音ML中最重要的单一特征。

## 概念

![从波形到STFT到mel频谱图到MFCC的阶梯](../assets/mel-features.svg)

**STFT（短时傅里叶变换）。** 将波形切片为重叠帧（典型：25 ms窗，10 ms跳步 = 在16 kHz下400样本/160样本）。每帧乘以窗函数（Hann是默认；Hamming略有不同的权衡）。对每帧进行FFT。将幅度谱堆叠成形状为`(n_frames, n_freq_bins)`的矩阵。这就是你的频谱图。

**对数幅度。** 原始幅度跨越5-6个数量级。取`log(|X| + 1e-6)`或`20 * log10(|X|)`以压缩动态范围。每个生产流水线使用对数幅度，而不是原始幅度。

**Mel标度。** 频率`f`（Hz）通过`m = 2595 * log10(1 + f / 700)`映射到mel `m`。映射在1 kHz以下大致线性，在1 kHz以上大致对数。覆盖0-8 kHz的80个mel箱是标准ASR输入。

**Mel滤波器组。** 一组在mel标度上均匀间隔的三角滤波器。每个滤波器是相邻FFT箱的加权和。将STFT幅度乘以滤波器组矩阵，一次矩阵乘法即可得到mel频谱图。

**对数-mel频谱图。** `log(mel_spec + 1e-10)`。Whisper的输入。Parakeet的输入。SeamlessM4T的输入。2026年通用的音频前端。

**MFCC。** 取对数-mel频谱图，应用DCT（类型II），保留前13个系数。去相关特征并进一步压缩。直到2015年左右，CNN/Transformer在原始log-mel上赶上之前，一直是主导特征。仍用于说话人识别（x-vectors、ECAPA）。

**分辨率权衡。** 更大的FFT = 更好的频率分辨率但更差的时间分辨率。25 ms / 10 ms是音频ML默认；音乐使用50 ms / 12.5 ms；瞬态检测（鼓点、爆破音）使用5 ms / 2 ms。

## 构建

### 步骤1：波形分帧

```python
def frame(signal, frame_len, hop):
    n = 1 + (len(signal) - frame_len) // hop
    return [signal[i * hop : i * hop + frame_len] for i in range(n)]
```

10秒的16 kHz片段，`frame_len=400, hop=160`产生998帧。

### 步骤2：Hann窗

```python
import math

def hann(N):
    return [0.5 * (1 - math.cos(2 * math.pi * n / (N - 1))) for n in range(N)]
```

在FFT之前逐元素相乘。消除在非零端点处截断引起的频谱泄漏。

### 步骤3：STFT幅度

```python
def stft_magnitude(signal, frame_len=400, hop=160):
    win = hann(frame_len)
    frames = frame(signal, frame_len, hop)
    return [magnitudes(dft([w * s for w, s in zip(win, f)])) for f in frames]
```

生产使用`torch.stft`或`librosa.stft`（FFT支持，向量化）。这里的循环是教学性的；它在`code/main.py`中处理短片段。

### 步骤4：mel滤波器组

```python
def hz_to_mel(f):
    return 2595.0 * math.log10(1.0 + f / 700.0)

def mel_to_hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1)

def mel_filterbank(n_mels, n_fft, sr, fmin=0, fmax=None):
    fmax = fmax or sr / 2
    mels = [hz_to_mel(fmin) + (hz_to_mel(fmax) - hz_to_mel(fmin)) * i / (n_mels + 1)
            for i in range(n_mels + 2)]
    hzs = [mel_to_hz(m) for m in mels]
    bins = [int(h * n_fft / sr) for h in hzs]
    fb = [[0.0] * (n_fft // 2 + 1) for _ in range(n_mels)]
    for m in range(n_mels):
        for k in range(bins[m], bins[m + 1]):
            fb[m][k] = (k - bins[m]) / max(1, bins[m + 1] - bins[m])
        for k in range(bins[m + 1], bins[m + 2]):
            fb[m][k] = (bins[m + 2] - k) / max(1, bins[m + 2] - bins[m + 1])
    return fb
```

80个mel覆盖0-8 kHz，`n_fft=400`给出`(80, 201)`矩阵。将`(n_frames, 201)` STFT幅度乘以转置得到`(n_frames, 80)` mel频谱图。

### 步骤5：对数-mel

```python
def log_mel(mel_spec, eps=1e-10):
    return [[math.log(max(v, eps)) for v in frame] for frame in mel_spec]
```

常见替代：`librosa.power_to_db`（参考归一化dB），`10 * log10(power + eps)`。Whisper使用更复杂的裁剪+归一化例程（参见Whisper的`log_mel_spectrogram`）。

### 步骤6：MFCC

```python
def dct_ii(x, n_coeffs):
    N = len(x)
    return [
        sum(x[n] * math.cos(math.pi * k * (2 * n + 1) / (2 * N)) for n in range(N))
        for k in range(n_coeffs)
    ]
```

对每个log-mel帧应用DCT，保留前13个系数。这就是你的MFCC矩阵。第一个系数通常被丢弃（它编码整体能量）。

## 使用

2026年的工具栈：

| 任务 | 特征 |
|------|------|
| ASR（Whisper、Parakeet、SeamlessM4T） | 80 log-mels，10 ms跳步，25 ms窗 |
| TTS声学模型（VITS、F5-TTS、Kokoro） | 80 mels，5-12 ms跳步以获得精细时间控制 |
| 音频分类（AST、PANNs、BEATs） | 128 log-mels，10 ms跳步 |
| 说话人嵌入（ECAPA-TDNN、WavLM） | 80 log-mels或原始波形SSL |
| 音乐（MusicGen、Stable Audio 2） | EnCodec离散标记（不是mels） |
| 关键词检测 | 40个MFCC用于小型设备 |

经验法则：**如果你不处理音乐，从80个log-mel开始。** 任何偏差都需要证明其合理性。

## 2026年仍然存在的陷阱

- **Mel数量不匹配。** 训练使用80个mels，推理使用128个mels。静默失败。在两端记录特征形状。
- **上游采样率不匹配。** 在22.05 kHz计算的mels与16 kHz不同。在特征化*之前*修复采样率。
- **dB与log。** Whisper期望log-mel，不是dB-mel。一些HF流水线自动检测；你的自定义代码不会。
- **归一化漂移。** 训练期间按语句归一化，推理期间全局归一化。生产bug导致WER翻倍。
- **填充泄漏。** 在片段末尾零填充会在尾帧中产生平坦频谱。对称填充或复制填充。

## 交付

保存为`outputs/skill-feature-extractor.md`。该技能为给定模型目标选择特征类型、mel数量、帧/跳步和归一化。

## 练习

1. **简单。** 运行`code/main.py`。它合成一个chirp（频率从200扫到4000 Hz）并打印每帧的argmax mel箱。绘制（可选）并确认它匹配扫描。
2. **中等。** 使用`n_mels`在{40, 80, 128}和`frame_len`在{200, 400, 800}重新运行。测量时间轴上的尖峰带宽。哪种组合最能解析chirp？
3. **困难。** 实现`power_to_db`并比较小型CNN分类器在AudioMNIST上的ASR准确率，使用（a）原始log-mel，（b）dB-mel（`ref=max`），（c）MFCC-13 + delta + delta-delta。报告top-1准确率。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------|----------|
| 帧 | 切片 | 送入一个FFT的25 ms波形块。 |
| 跳步 | 步幅 | 连续帧之间的样本数；10 ms是ASR默认。 |
| 窗 | Hann/Hamming东西 | 逐点乘法器，将帧边缘衰减到零。 |
| STFT | 频谱图生成器 | 分帧+加窗的FFT；产生时间×频率矩阵。 |
| Mel | 扭曲的频率 | 对数感知标度；`m = 2595·log10(1 + f/700)`。 |
| 滤波器组 | 矩阵 | 将STFT投影到mel箱的三角滤波器。 |
| Log-mel | Whisper的输入 | `log(mel_spec + eps)`；2026年标准化。 |
| MFCC | 传统特征 | log-mel的DCT；13个系数，去相关。 |

## 延伸阅读

- [Davis, Mermelstein (1980). Comparison of parametric representations for monosyllabic word recognition](https://ieeexplore.ieee.org/document/1163420) — MFCC论文。
- [Stevens, Volkmann, Newman (1937). A Scale for the Measurement of the Psychological Magnitude Pitch](https://pubs.aip.org/asa/jasa/article-abstract/8/3/185/735757/) — 原始mel标度。
- [OpenAI — Whisper source, log_mel_spectrogram](https://github.com/openai/whisper/blob/main/whisper/audio.py) — 阅读参考实现。
- [librosa feature extraction docs](https://librosa.org/doc/main/feature.html) — `mfcc`、`melspectrogram`和跳步/窗的参考。
- [NVIDIA NeMo — audio preprocessing](https://docs.nvidia.com/deeplearning/nemo/user-guide/docs/en/main/asr/asr_all.html#featurizers) — Parakeet + Canary模型的生产级流水线。
