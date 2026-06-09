# 音频分类 — 从MFCC上的k-NN到AST和BEATs

> 从"狗叫vs警笛"到"这是什么语言"的一切都是音频分类。特征是mels。架构每十年演变一次。评估保持AUC、F1和每类召回率。

**类型：** 构建
**语言：** Python
**前置条件：** 阶段6 · 02（频谱图与Mel），阶段3 · 06（CNN），阶段5 · 08（文本的CNN和RNN）
**时间：** ~75分钟

## 问题

你得到一个10秒的片段。你想知道："它是什么？"城市声音（警笛、钻头、狗）、语音命令（是/否/停止）、语言ID（英/西/阿）、说话人情绪（愤怒/中性）或环境声音（室内/室外、嘈杂）。所有这些都是*音频分类*，在2026年，基线架构已经成熟：log-mel → CNN或Transformer → softmax。

核心困难不是网络。而是数据。音频数据集具有严重的类别不平衡、强域偏移（干净vs嘈杂）和标签噪声（谁决定"城市嘈杂"vs"餐厅噪音"？）。80%的问题是策划、增强和评估，而不是将CNN换成Transformer。

## 概念

![音频分类阶梯：MFCC上的k-NN到AST到BEATs](../assets/audio-classification.svg)

**MFCC上的k-NN（1990年代基线）。** 按片段展平MFCC，计算与标记库的余弦相似度，返回前K个的多数投票。在干净的小数据集（Speech Commands、ESC-50）上出奇地强大。无需GPU运行。

**log-mel上的2D CNN（2015-2019）。** 将`(T, n_mels)` log-mel视为图像。应用ResNet-18或VGG风格。全局平均池化时间轴。softmax分类。在2026年大多数kaggle竞赛中仍是基线。

**音频频谱图Transformer，AST（2021-2024）。** 将log-mel分块（例如16×16块），添加位置嵌入，馈送到ViT。在AudioSet上监督学习的最先进（mAP 0.485）。

**BEATs和WavLM-base（2024-2026）。** 在数百万小时上自监督预训练。用你原本需要的监督数据的1-10%微调你的任务。在2026年，这是非语音音频的默认起点。BEATs-iter3在AudioSet上比AST高1-2 mAP，同时使用1/4的计算量。

**Whisper编码器作为冻结骨干（2024）。** 取Whisper的编码器，丢弃解码器，附加线性分类器。在语言ID和简单事件分类上接近SOTA，无需音频增强。"免费午餐"基线。

### 类别不平衡是真正的挑战

ESC-50：50类，每类40个片段 — 平衡，简单。UrbanSound8K：10类，不平衡10:1。AudioSet：632类，长尾100,000:1。有效的技术：

- 训练期间平衡采样（不在评估中）。
- Mixup：线性插值两个片段（及其标签）作为增强。
- SpecAugment：掩码随机时间和频率带。简单；关键。

### 评估

- 多类互斥（Speech Commands）：top-1准确率，top-5准确率。
- 多类多标签（AudioSet、UrbanSound风格）：平均精度均值（mAP）。
- 严重不平衡：每类召回率 + 宏F1。

2026年你应该知道的数据：

| 基准 | 基线 | 2026 SOTA | 来源 |
|------|------|-----------|------|
| ESC-50 | 82% (AST) | 97.0% (BEATs-iter3) | BEATs论文 (2024) |
| AudioSet mAP | 0.485 (AST) | 0.548 (BEATs-iter3) | HEAR排行榜 2026 |
| Speech Commands v2 | 98% (CNN) | 99.0% (Audio-MAE) | HEAR v2结果 |

## 构建

### 步骤1：特征化

```python
def featurize_mfcc(signal, sr, n_mfcc=13, n_mels=40, frame_len=400, hop=160):
    mag = stft_magnitude(signal, frame_len, hop)
    fb = mel_filterbank(n_mels, frame_len, sr)
    mels = apply_filterbank(mag, fb)
    log = log_transform(mels)
    return [dct_ii(frame, n_mfcc) for frame in log]
```

### 步骤2：固定长度汇总

```python
def summarize(mfcc_frames):
    n = len(mfcc_frames[0])
    mean = [sum(f[i] for f in mfcc_frames) / len(mfcc_frames) for i in range(n)]
    var = [
        sum((f[i] - mean[i]) ** 2 for f in mfcc_frames) / len(mfcc_frames) for i in range(n)
    ]
    return mean + var
```

简单但强大：时间上的均值+方差给出13系数MFCC的26维固定嵌入。即时运行。直到2017年还在ESC-50上击败最先进NN基线。

### 步骤3：k-NN

```python
def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-12
    nb = math.sqrt(sum(x * x for x in b)) or 1e-12
    return dot / (na * nb)

def knn_classify(q, bank, labels, k=5):
    sims = sorted(range(len(bank)), key=lambda i: -cosine(q, bank[i]))[:k]
    votes = Counter(labels[i] for i in sims)
    return votes.most_common(1)[0][0]
```

### 步骤4：升级到log-mel上的CNN

在PyTorch中：

```python
import torch.nn as nn

class AudioCNN(nn.Module):
    def __init__(self, n_mels=80, n_classes=50):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(128, n_classes)

    def forward(self, x):  # x: (B, 1, T, n_mels)
        return self.head(self.body(x).flatten(1))
```

3M参数。在ESC-50上用单个RTX 4090训练约10分钟。80%+准确率。

### 步骤5：2026年默认 — 微调BEATs

```python
from transformers import ASTFeatureExtractor, ASTForAudioClassification

ext = ASTFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
model = ASTForAudioClassification.from_pretrained(
    "MIT/ast-finetuned-audioset-10-10-0.4593",
    num_labels=50,
    ignore_mismatched_sizes=True,
)

inputs = ext(audio, sampling_rate=16000, return_tensors="pt")
logits = model(**inputs).logits
```

对于BEATs，使用`microsoft/BEATs-base`通过`beats`库；transformers API是相同的形状。

## 使用

2026年的工具栈：

| 情况 | 从这里开始 |
|------|-----------|
| 小数据集（<1000片段） | MFCC均值上的k-NN（你的基线）+ 音频增强 |
| 中等数据集（1K-100K） | BEATs或AST微调 |
| 大数据集（>100K） | 从头训练或微调Whisper编码器 |
| 实时、边缘 | 40-MFCC CNN，量化为int8（KWS风格） |
| 多标签（AudioSet） | BEATs-iter3 + BCE损失 + mixup + SpecAugment |
| 语言ID | MMS-LID，SpeechBrain VoxLingua107基线 |

决策规则：**从冻结骨干开始，而不是新模型。** 微调BEATs头在数小时内获得95%的SOTA，而不是数周。

## 交付

保存为`outputs/skill-classifier-designer.md`。为给定的音频分类任务选择架构、增强、类别平衡策略和评估指标。

## 练习

1. **简单。** 运行`code/main.py`。它在4类合成数据集（不同音高的纯音）上训练k-NN MFCC基线。报告混淆矩阵。
2. **中等。** 用[均值、方差、偏度、峰度]替换`summarize`。4矩池化在相同合成数据集上是否击败均值+方差？
3. **困难。** 使用`torchaudio`，在ESC-50 fold 1上训练2D CNN。报告5折交叉验证准确率。添加SpecAugment（时间掩码=20，频率掩码=10）并报告变化。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------|----------|
| AudioSet | 音频的ImageNet | Google的200万片段、632类弱标记YouTube数据集。 |
| ESC-50 | 小型分类基准 | 50类 × 40个环境声音片段。 |
| AST | 音频频谱图Transformer | log-mel块上的ViT；2021 SOTA。 |
| BEATs | 自监督音频 | Microsoft模型，iter3在2026年领先AudioSet。 |
| Mixup | 配对增强 | `x = λ·x1 + (1-λ)·x2; y = λ·y1 + (1-λ)·y2`。 |
| SpecAugment | 基于掩码的增强 | 将频谱图的随机时间和频率带置零。 |
| mAP | 主要多标签指标 | 跨类别和阈值的平均精度均值。 |

## 延伸阅读

- [Gong, Chung, Glass (2021). AST: Audio Spectrogram Transformer](https://arxiv.org/abs/2104.01778) — 2021-2024年的记录架构。
- [Chen et al. (2022, rev. 2024). BEATs: Audio Pre-Training with Acoustic Tokenizers](https://arxiv.org/abs/2212.09058) — 2024+默认。
- [Park et al. (2019). SpecAugment](https://arxiv.org/abs/1904.08779) — 主导的音频增强。
- [Piczak (2015). ESC-50 dataset](https://github.com/karolpiczak/ESC-50) — 持续存在的50类基准。
- [Gemmeke et al. (2017). AudioSet](https://research.google.com/audioset/) — 632类YouTube分类法；仍是黄金标准。
