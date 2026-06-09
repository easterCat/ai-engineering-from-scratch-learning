# 语音识别（ASR） — CTC、RNN-T、Attention

> 语音识别是每个时间步的音频分类，由知道英语和静音的序列模型粘合在一起。CTC、RNN-T和attention是三种实现方式。选择一种并理解原因。

**类型：** 构建
**语言：** Python
**前置条件：** 阶段6 · 02（频谱图与Mel），阶段5 · 08（文本的CNN和RNN），阶段5 · 10（Attention）
**时间：** ~45分钟

## 问题

你有一个10秒的16 kHz片段。你想要一个字符串："turn on the kitchen lights"。挑战是结构性的：音频帧不与字符一一对应。单词"okay"可能需要200 ms或1200 ms。静音穿插在语音中。一些音素比其他的更长。输出标记的数量不是预先知道的。

三种公式解决这个问题：

1. **CTC（连接时序分类）。** 发出每帧标记概率，包括特殊的*空白*。在解码时折叠重复和空白。非自回归，快速。被wav2vec 2.0、MMS使用。
2. **RNN-T（循环神经网络转录器）。** 联合网络在给定编码器帧和先前标记的情况下预测下一个标记。可流式传输。被Google的设备端ASR、NVIDIA Parakeet使用。
3. **Attention编码器-解码器。** 编码器将音频压缩为隐藏状态，解码器交叉注意力自回归生成标记。被Whisper、SeamlessM4T使用。

在2026年，LibriSpeech test-clean上的SOTA WER是1.4%（Parakeet-TDT-1.1B，NVIDIA）和1.58%（Whisper-Large-v3-turbo）。差异很小；部署差异很大。

## 概念

![三种ASR公式：CTC、RNN-T、attention编码器-解码器](../assets/asr-formulations.svg)

**CTC直觉。** 让编码器输出`T`个帧级分布，分布在`V+1`个标记上（V个字符+空白）。对于长度为`U < T`的目标字符串`y`，任何折叠到`y`的帧对齐都计入。CTC损失对所有此类对齐求和。推断：逐帧argmax，折叠重复，删除空白。

优点：非自回归、可流式传输、零前瞻。缺点：*条件独立假设* — 每帧预测独立于其他帧，因此没有内部语言模型。通过束搜索或浅融合使用外部LM修复。

**RNN-T直觉。** 添加*预测器*网络嵌入标记历史和*连接器*将预测器状态与编码器帧组合成`V+1`上的联合分布（`+1`是空/不发出）。明确建模CTC忽略的条件依赖。可流式传输，因为每步仅依赖过去的帧和过去的标记。

优点：可流式传输 + 内部LM。缺点：训练更复杂且内存消耗更大（3D损失网格）；RNN-T损失内核本身就是一个完整的库类别。

**Attention编码器-解码器。** 编码器（6-32 transformer层）在log-mel帧上。解码器（6-32 transformer层）交叉注意力编码器输出以自回归生成标记。无对齐约束 — attention可以在音频中的任何位置查看。非流式传输，除非你限制attention（分块Whisper-Streaming，2024）。

优点：离线ASR最高质量，使用标准seq2seq工具易于训练。缺点：自回归延迟与输出长度成正比；无法流式传输，除非进行工程处理。

### WER：一个数字

**词错误率** = `(S + D + I) / N`，其中S=替换，D=删除，I=插入，N=参考词数。与单词级Levenshtein编辑距离匹配。越低越好。WER高于20%通常不可用；低于5%是朗读语音的人类水平。2026年标准基准上的数据：

| 模型 | LibriSpeech test-clean | LibriSpeech test-other | 大小 |
|------|------------------------|------------------------|------|
| Parakeet-TDT-1.1B | 1.40% | 2.78% | 1.1B参数 |
| Whisper-Large-v3-turbo | 1.58% | 3.03% | 809M |
| Canary-1B Flash | 1.48% | 2.87% | 1B |
| Seamless M4T v2 | 1.7% | 3.5% | 2.3B |

所有这些都是编码器-解码器或基于RNN-T。纯CTC系统（wav2vec 2.0）在test-clean上约1.8-2.1%。

## 构建

### 步骤1：贪心CTC解码

```python
def ctc_greedy(frame_logits, blank=0, vocab=None):
    # frame_logits: 每帧概率向量列表
    preds = [max(range(len(p)), key=lambda i: p[i]) for p in frame_logits]
    out = []
    prev = -1
    for p in preds:
        if p != prev and p != blank:
            out.append(p)
        prev = p
    return "".join(vocab[i] for i in out) if vocab else out
```

两条规则：折叠连续重复，删除空白。示例：`a a _ _ a b b _ c` → `a a b c`。

### 步骤2：束搜索CTC

```python
def ctc_beam(frame_logits, beam=8, blank=0):
    import math
    beams = [([], 0.0)]  # (标记, log_prob)
    for p in frame_logits:
        log_p = [math.log(max(pi, 1e-10)) for pi in p]
        candidates = []
        for seq, lp in beams:
            for t, lpt in enumerate(log_p):
                new = seq[:] if t == blank else (seq + [t] if not seq or seq[-1] != t else seq)
                candidates.append((new, lp + lpt))
        candidates.sort(key=lambda x: -x[1])
        beams = candidates[:beam]
    return beams[0][0]
```

生产使用前缀树束搜索与LM融合；这是概念骨架。

### 步骤3：WER

```python
def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[len(r)][len(h)] / max(1, len(r))
```

### 步骤4：对Whisper进行推断

```python
import whisper
model = whisper.load_model("large-v3-turbo")
result = model.transcribe("clip.wav")
print(result["text"])
```

2026年最强通用ASR的一行代码。在24 GB GPU上以约20×实时运行。

### 步骤5：使用Parakeet或wav2vec 2.0进行流式传输

```python
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="nvidia/parakeet-tdt-1.1b")
for chunk in streaming_audio():
    print(asr(chunk, return_timestamps=True))
```

流式ASR需要分块编码器注意力和延续状态；使用支持它的库（Parakeet使用NeMo，`transformers` pipeline使用`chunk_length_s`）。

## 使用

2026年的工具栈：

| 情况 | 选择 |
|------|------|
| 英语、离线、最高质量 | Whisper-large-v3-turbo |
| 多语言、鲁棒 | SeamlessM4T v2 |
| 流式、低延迟 | Parakeet-TDT-1.1B或Riva |
| 边缘、移动、<500 ms延迟 | Whisper-Tiny量化或Moonshine（2024） |
| 长音频 | Whisper + 基于VAD的分块（WhisperX） |
| 特定领域（医疗、法律） | 微调wav2vec 2.0 + 领域LM融合 |

## 2026年仍然存在的陷阱

- **没有VAD。** 在静音上运行Whisper会产生幻觉（"Thanks for watching!"）。始终用VAD门控。
- **字符vs词vs子词WER。** 在归一化（小写、去除标点）*之后*报告词级WER。
- **语言ID漂移。** Whisper的自动LID将嘈杂片段错误路由到日语或威尔士语；当你知道时强制`language="en"`。
- **没有分块的长片段。** Whisper有30秒窗口。对于更长的任何内容使用`chunk_length_s=30, stride=5`。

## 交付

保存为`outputs/skill-asr-picker.md`。为给定的部署目标选择模型、解码策略、分块和LM融合。

## 练习

1. **简单。** 运行`code/main.py`。它贪心解码手工制作的CTC输出并与参考计算WER。
2. **中等。** 正确实现步骤2中的前缀树束搜索（考虑空白合并规则）。在10个示例的合成数据集上与贪心比较。
3. **困难。** 在[LibriSpeech test-clean](https://www.openslr.org/12)上使用`whisper-large-v3-turbo`。在前100个语句上计算WER。与已发布数据比较。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------|----------|
| CTC | 空白标记损失 | 对所有帧到标记对齐的边缘化；非AR。 |
| RNN-T | 流式损失 | CTC + 下一个标记预测器；处理词序。 |
| Attention enc-dec | Whisper风格 | 编码器 + 交叉注意力解码器；最佳离线质量。 |
| WER | 你报告的数字 | 单词级的`(S+D+I)/N`。 |
| Blank | 空虚 | CTC中的特殊标记，表示"此帧不发出"。 |
| LM fusion | 外部语言模型 | 在束搜索期间添加加权LM对数概率。 |
| VAD | 静音门 | 语音活动检测器；修剪非语音。 |

## 延伸阅读

- [Graves et al. (2006). Connectionist Temporal Classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf) — CTC论文。
- [Graves (2012). Sequence Transduction with RNNs](https://arxiv.org/abs/1211.3711) — RNN-T论文。
- [Radford et al. / OpenAI (2022). Whisper: Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) — 2022年权威论文；v3-turbo扩展在2024年。
- [NVIDIA NeMo — Parakeet-TDT card](https://huggingface.co/nvidia/parakeet-tdt-1.1b) — 2026 Open ASR Leaderboard领先者。
- [Hugging Face — Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) — 25+模型的实时基准。
