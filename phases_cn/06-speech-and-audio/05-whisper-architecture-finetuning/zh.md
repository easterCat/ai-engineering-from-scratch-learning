# Whisper — 架构与微调

> Whisper是一个30秒窗口的transformer编码器-解码器，在680k小时的多语言弱监督音频文本对上训练。一个架构，多个任务，在99种语言中鲁棒。2026年参考ASR。

**类型：** 构建
**语言：** Python
**前置条件：** 阶段6 · 04（ASR），阶段5 · 10（Attention），阶段7 · 05（完整Transformer）
**时间：** ~75分钟

## 问题

Whisper由OpenAI于2022年9月发布，是第一个作为商品发布的ASR模型：粘贴音频，获取文本，99种语言，对噪声鲁棒，在笔记本电脑上运行。到2024年，OpenAI发布了Large-v3和Turbo变体；到2026年，Whisper是从播客转录到语音助手到YouTube字幕的一切的默认基线。

但Whisper不是一个你可以永远当作黑盒的流水线。域偏移会杀死它 — 技术术语、说话人重音、专有名词、短片段、静音。你需要知道：

1. 它内部实际是什么。
2. 如何正确地给它分块、流式或长音频。
3. 何时微调以及如何微调。

## 概念

![Whisper编码器-解码器、任务、分块推断、微调](../assets/whisper.svg)

**架构。** 标准transformer编码器-解码器。

- 输入：30秒log-mel频谱图，80 mels，10 ms跳步 → 3000帧。较短的片段零填充，较长的片段分块。
- 编码器：卷积下采样（步幅2）+ `N`个transformer块。对于Large-v3：32层，1280维，20头。
- 解码器：`N`个transformer块，具有因果自注意力+对编码器输出的交叉注意力。与编码器相同大小。
- 输出：51,865个标记词汇表上的BPE标记。

Large-v3有1.55B参数。Turbo使用4层解码器（从32层），将延迟降低8倍，WER影响<1%。

**提示格式。** Whist是一个多任务模型，通过解码器提示中的特殊标记引导：

```
<|startoftranscript|><|en|><|transcribe|><|notimestamps|> Hello world.
```

- `<|en|>` — 语言标签；强制翻译vs转录行为。
- `<|transcribe|>`或`<|translate|>` — 从任何语言输入翻译英语输出，或逐字转录。
- `<|notimestamps|>` — 跳过词级时间戳（更快）。

提示让一个模型执行许多任务。将`<|en|>`改为`<|fr|>`，它转录法语。

**30秒窗口。** 一切都固定在30秒。更长的片段需要分块；较短的片段填充。窗口不是原生流式的 — 这就是为什么WhisperX、Whisper-Streaming和faster-whisper存在。

**Log-mel归一化。** `(log_mel - mean) / std`，其中统计来自Whisper自己的训练语料。你*必须*使用Whisper的预处理（`whisper.audio.log_mel_spectrogram`），而不是`librosa.feature.melspectrogram`。

### 2026年变体

| 变体 | 参数 | 延迟（A100） | WER（LibriSpeech-clean） |
|------|------|-------------|------------------------|
| Tiny | 39M | 1×实时 | 5.4% |
| Base | 74M | 1× | 4.1% |
| Small | 244M | 1× | 3.0% |
| Medium | 769M | 1× | 2.7% |
| Large-v3 | 1.55B | 2× | 1.8% |
| Large-v3-turbo | 809M | 8× | 1.58% |
| Whisper-Streaming（2024） | 1.55B | 流式 | 2.0% |

### 微调

2026年规范工作流：

1. 收集10-100小时目标域音频及对齐转录。
2. 运行`transformers.Seq2SeqTrainer`，使用`generate_with_loss`回调。
3. 参数高效：在注意力层`q_proj`、`k_proj`、`v_proj`上LoRA将GPU内存减少4倍，WER成本<0.3。
4. 如果你有<10小时，冻结编码器。只调整解码器。
5. 使用Whisper自己的分词器和提示格式；永远不要更换分词器。

社区结果：在20小时医疗口述上微调Medium将医疗词汇上的WER从12%降至4.5%。在4小时冰岛语上微调Turbo将WER从18%降至6%。

## 构建

### 步骤1：开箱即用运行Whisper

```python
import whisper
model = whisper.load_model("large-v3-turbo")
result = model.transcribe(
    "clip.wav",
    language="en",
    task="transcribe",
    temperature=0.0,
    condition_on_previous_text=False,  # 防止失控重复
)
print(result["text"])
for seg in result["segments"]:
    print(f"[{seg['start']:.2f}–{seg['end']:.2f}] {seg['text']}")
```

你应该始终覆盖的关键默认值：`temperature=0.0`（采样默认0.0 → 0.2 → 0.4 ... 回退链），`condition_on_previous_text=False`（防止级联幻觉问题），和`no_speech_threshold=0.6`（静音检测）。

### 步骤2：分块长音频

```python
# whisperx是2026年带词级时间戳的长音频参考
import whisperx
model = whisperx.load_model("large-v3-turbo", device="cuda", compute_type="float16")
segments = model.transcribe("1hour.mp3", batch_size=16, chunk_size=30)
```

WhisperX添加了（1）Silero VAD门控，（2）通过wav2vec 2.0的词级对齐，（3）通过`pyannote.audio`的说话人分离。2026年生产转录的工作马。

### 步骤3：使用LoRA微调

```python
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import LoraConfig, get_peft_model

model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo")
lora = LoraConfig(
    r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1, bias="none", task_type="SEQ_2_SEQ_LM",
)
model = get_peft_model(model, lora)
# model.print_trainable_parameters()  -> ~3M trainable / 809M total
```

然后标准Trainer循环。每1000步检查点。在保留集上用WER评估。

### 步骤4：检查每层学到了什么

```python
# 在解码期间获取交叉注意力权重以查看解码器关注什么。
with torch.inference_mode():
    out = model.generate(
        input_features=features,
        return_dict_in_generate=True,
        output_attentions=True,
    )
# out.cross_attentions: 层 × 头 × 步 × 源长度
```

用热图可视化 — 你会看到对角线对齐，因为解码器步扫描编码器帧。这条对角线是Whisper的词时间戳概念。

## 使用

2026年的工具栈：

| 情况 | 选择 |
|------|------|
| 通用英语、离线 | Large-v3-turbo通过`whisperx` |
| 移动/边缘 | Whisper-Tiny量化（int8）或Moonshine |
| 多语言长音频 | Large-v3通过`whisperx` + 说话人分离 |
| 低资源语言 | 用LoRA微调Medium或Turbo |
| 流式（2秒延迟） | Whisper-Streaming或Parakeet-TDT |
| 词级时间戳 | WhisperX（通过wav2vec 2.0强制对齐） |

`faster-whisper`（CTranslate2后端）是2026年最快的CPU+GPU推断运行时 — 比原生快4倍，输出相同。

## 2026年仍然存在的陷阱

- **静音上的幻觉文本。** Whisper在字幕上训练包括"Thanks for watching!"、"Subscribe!"、歌词。调用前始终VAD门控。
- **`condition_on_previous_text`级联。** 一个幻觉污染后续窗口。设置为`False`，除非你需要跨块的流畅性。
- **短片段填充。** 2秒片段填充到30秒可能在尾部静音中产生幻觉。使用`pad=False`或VAD门控。
- **错误的mel统计。** 使用librosa的mels而不是Whisper的会产生近乎随机的输出。使用`whisper.audio.log_mel_spectrogram`。

## 交付

保存为`outputs/skill-whisper-tuner.md`。为给定领域设计Whisper微调或推断流水线。

## 练习

1. **简单。** 运行`code/main.py`。它对Whisper风格提示进行标记化，计算解码形状预算，并打印10分钟片段的分块调度。
2. **中等。** 安装`faster-whisper`，转录10分钟播客，将WER与人工转录比较。尝试`language="auto"` vs 强制`language="en"`。
3. **困难。** 使用HF `datasets`，选择Whisper挣扎的语言（例如乌尔都语），在2小时数据上用LoRA微调Medium 2个epoch，并报告WER变化。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------|----------|
| 30秒窗口 | Whisper的限制 | 硬输入上限；更长的音频分块。 |
| SOT | 转录开始 | `<|startoftranscript|>`启动解码器提示。 |
| Timestamps token | 时间对齐 | 51k词汇中每0.02秒偏移是一个特殊标记。 |
| Turbo | 快速变体 | 4解码器层，8倍快，<1% WER回归。 |
| WhisperX | 长音频包装器 | VAD + Whisper + wav2vec对齐 + 说话人分离。 |
| LoRA fine-tune | 高效微调 | 向注意力添加低秩适配器；训练约0.3%参数。 |
| Hallucination | 静默失败 | Whisper从噪声/静音产生流畅英语。 |

## 延伸阅读

- [Radford et al. (2022). Whisper paper](https://arxiv.org/abs/2212.04356) — 原始架构和训练方案。
- [OpenAI (2024). Whisper Large-v3-turbo release](https://github.com/openai/whisper/discussions/2363) — 4解码器层，8倍加速。
- [Bain et al. (2023). WhisperX](https://arxiv.org/abs/2303.00747) — 长音频、词对齐、说话人分离。
- [Systran — faster-whisper repo](https://github.com/SYSTRAN/faster-whisper) — CTranslate2支持，4倍更快。
- [HuggingFace — Whisper fine-tune tutorial](https://huggingface.co/blog/fine-tune-whisper) — 规范LoRA / 全量微调演练。
