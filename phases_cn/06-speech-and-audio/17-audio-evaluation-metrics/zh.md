# 音频评估 — WER、MOS、UTMOS、MMAU、FAD和开放排行榜

> 你无法部署你无法测量的东西。这节课命名了2026年每个音频任务的指标：ASR（WER、CER、RTFx），TTS（MOS、UTMOS、SECS、WER-on-ASR-round-trip），音频语言（MMAU、LongAudioBench），音乐（FAD、CLAP），和说话人（EER）。加上你比较的排行榜。

**类型：** 学习
**语言：** Python
**前置条件：** 阶段6 · 04, 06, 07, 09, 10；阶段2 · 09（模型评估）
**时间：** ~60分钟

## 问题

每个音频任务有多个指标，每个测量不同的轴。使用错误的指标是你部署一个在仪表板上看起来很好但在生产中糟糕的模型的方式。2026年规范列表：

| 任务 | 主要 | 次要 |
|------|------|------|
| ASR | WER | CER · RTFx · 首标记延迟 |
| TTS | MOS / UTMOS | SECS · WER-on-ASR-round-trip · CER · TTFA |
| 语音克隆 | SECS（ECAPA余弦） | MOS · CER |
| 说话人验证 | EER | minDCF · 操作点处的FAR/FRR |
| 分离 | DER | JER · 说话人混淆 |
| 音频分类 | top-1 · mAP | 宏F1 · 每类召回率 |
| 音乐生成 | FAD | CLAP · 听证小组MOS |
| 音频语言模型 | MMAU-Pro | LongAudioBench · AudioCaps FENSE |
| 流式S2S | 延迟P50/P95 | WER · MOS |

## 概念

![音频评估矩阵 — 指标vs任务vs 2026年排行榜](../assets/eval-landscape.svg)

### ASR指标

**WER（词错误率）。** `(S + D + I) / N`。小写、去除标点、数字归一化后评分。使用`jiwer`或OpenAI的`whisper_normalizer`。<5% = 人类水平朗读语音。

**CER（字符错误率）。** 相同公式，字符级。用于声调语言（普通话、粤语），其中词分割模糊。

**RTFx（逆实时因子）。** 每墙上时钟秒处理的音频秒数。越高越好。Parakeet-TDT达到3380×。Whisper-large-v3约30×。

**首标记延迟。** 从音频输入到第一个转录标记的墙上时钟。对流式至关重要。Deepgram Nova-3：约150 ms。

### TTS指标

**MOS（平均意见分数）。** 1-5人类评分。黄金标准但慢。每个样本收集20+听众，每个模型100+样本。

**UTMOS（2022-2026）。** 学习的MOS预测器。在标准基准上与人类MOS相关约0.9。F5-TTS：UTMOS 3.95；ground truth：4.08。

**SECS（说话人编码器余弦相似度）。** 用于语音克隆。参考和克隆输出之间的ECAPA嵌入余弦。>0.75 = 可识别克隆。

**WER-on-ASR-round-trip。** 在TTS输出上运行Whisper，针对输入文本计算WER。捕获可懂度回归。2026年SOTA：<2% CER。

**TTFA（首音频时间）。** 墙上时钟延迟。Kokoro-82M：约100 ms；F5-TTS：约1秒。

### 语音克隆专用

**SECS + MOS + CER**作为三元组。高SECS但低MOS的克隆意味着音色正确但不自然；相反意味着自然语音但错误说话人。

### 说话人验证

**EER（等错误率）。** 误接受率等于误拒绝率的阈值。VoxCeleb1-O上的ECAPA：0.87%。

**minDCF（最小检测代价）。** 选择操作点（通常FAR=0.01）处的加权代价。比EER更相关生产。

### 分离

**DER（分离错误率）。** `(FA + Miss + Confusion) / 总说话人时间`。漏检语音+误报语音+说话人混淆，每个作为比例。AMI会议：DER约10-20%是现实。pyannote 3.1+Precision-2商业：<10% DER在良好录制音频上。

**JER（Jaccard错误率）。** DER的替代，对短片段偏差鲁棒。

### 音频分类

多标签：**mAP（平均精度均值）**跨所有类。AudioSet：BEATs-iter3 0.548 mAP。

多类互斥：**top-1、top-5准确率**。Speech Commands v2：99.0% top-1（Audio-MAE）。

不平衡：**宏F1** + **每类召回率**。按类报告 — 聚合准确率隐藏哪些类失败。

### 音乐生成

**FAD（Fréchet音频距离）。** 真实vs生成音频的VGGish嵌入分布之间的距离。MusicGen-small在MusicCaps上：4.5。MusicLM：4.0。越低越好。

**CLAP分数。** 使用CLAP嵌入的文本-音频对齐分数。>0.3 = 合理对齐。

**听证小组MOS。** 仍是消费级音乐的最终裁决。Suno v5 ELO 1293在TTS Arena（来自配对人类偏好）。

### 音频语言基准

**MMAU（大规模多音频理解）。** 10k音频-QA对。

**MMAU-Pro。** 1800个困难项目，四个类别：语音/声音/音乐/多音频。4选随机25%。Gemini 2.5 Pro整体约60%；多音频约22%跨所有模型。

**LongAudioBench。** 带语义查询的多分钟片段。Audio Flamingo Next击败Gemini 2.5 Pro。

**AudioCaps / Clotho。** 字幕基准。SPICE、CIDEr、FENSE指标。

### 流式语音到语音

**延迟P50 / P95 / P99。** 从用户语音结束到第一个可听见响应的墙上时钟。Moshi：200 ms；GPT-4o Realtime：300 ms。

输出上的**WER / MOS**。

**插入响应性。** 从用户中断到助手静音的时间。目标<150 ms。

### 2026年排行榜

| 排行榜 | 跟踪 | URL |
|--------|------|-----|
| Open ASR Leaderboard（HF） | 英语+多语言+长音频 | `huggingface.co/spaces/hf-audio/open_asr_leaderboard` |
| TTS Arena（HF） | 英语TTS | `huggingface.co/spaces/TTS-AGI/TTS-Arena` |
| Artificial Analysis Speech | TTS+STT，来自配对投票的ELO | `artificialanalysis.ai/speech` |
| MMAU-Pro | LALM推理 | `mmaubenchmark.github.io` |
| SpeakerBench / VoxSRC | 说话人识别 | `voxsrc.github.io` |
| MMAU音乐子集 | 音乐LALM | （在MMAU内） |
| HEAR benchmark | 自监督音频 | `hearbenchmark.com` |

## 构建

### 步骤1：带归一化的WER

```python
from jiwer import wer, Compose, ToLowerCase, RemovePunctuation, Strip

transform = Compose([ToLowerCase(), RemovePunctuation(), Strip()])
score = wer(
    truth="Please turn on the lights.",
    hypothesis="please turn on the light",
    truth_transform=transform,
    hypothesis_transform=transform,
)
# ~0.17
```

### 步骤2：TTS往返WER

```python
def ttr_wer(tts_model, asr_model, texts):
    errors = []
    for txt in texts:
        audio = tts_model.synthesize(txt)
        recog = asr_model.transcribe(audio)
        errors.append(wer(truth=txt, hypothesis=recog))
    return sum(errors) / len(errors)
```

### 步骤3：语音克隆的SECS

```python
from speechbrain.inference.speaker import EncoderClassifier
sv = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb")

emb_ref = sv.encode_batch(load_wav("reference.wav"))
emb_clone = sv.encode_batch(load_wav("cloned.wav"))
secs = torch.nn.functional.cosine_similarity(emb_ref, emb_clone, dim=-1).item()
```

### 步骤4：音乐生成的FAD

```python
from frechet_audio_distance import FrechetAudioDistance
fad = FrechetAudioDistance()
score = fad.get_fad_score("generated_folder/", "reference_folder/")
```

### 步骤5：说话人验证的EER（与课程6相同的代码）

```python
def eer(same_scores, diff_scores):
    thresholds = sorted(set(same_scores + diff_scores))
    best = (1.0, 0.0)
    for t in thresholds:
        far = sum(1 for s in diff_scores if s >= t) / len(diff_scores)
        frr = sum(1 for s in same_scores if s < t) / len(same_scores)
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2)
    return best[1]
```

## 使用

每次部署配对固定的评估工具，在每次模型更新时运行。三条基本原则：

1. **评分前归一化。** 小写、去除标点、数字展开。报告归一化规则。
2. **报告分布，不是平均值。** 延迟的P50/P95/P99。分类的每类召回率。MMAU的每类别。
3. **运行一个规范公共基准。** 即使你的生产数据不同，在Open ASR/TTS Arena/MMAU上报告让审阅者可以苹果对苹果比较。

## 陷阱

- **UTMOS外推。** 在VCTK风格干净语音上训练；对嘈杂/克隆/情感音频评分差。
- **MOS小组偏差。** 20个Amazon Mechanical Turk工人 ≠ 20个目标用户。如果利害关系大，付费领域小组。
- **FAD依赖参考集。** 跨模型与相同参考分布比较。
- **聚合WER。** 5%的整体WER可能隐藏口音语音上30%的WER。按人口统计切片报告。
- **公共基准饱和。** 大多数前沿模型在标准基准上接近上限。构建反映你流量的内部保留集。

## 交付

保存为`outputs/skill-audio-evaluator.md`。为任何音频模型发布选择指标、基准和报告格式。

## 练习

1. **简单。** 运行`code/main.py`。在玩具输入上计算WER/CER/EER/SECS/FAD-ish/MMAU-ish。
2. **中等。** 构建TTS往返WER工具。将你的Kokoro或F5-TTS输出通过Whisper。在50个提示上计算WER。标记WER>10%的提示。
3. **困难。** 在MMAU-Pro语音+多音频子集（各50个项目）上评分你的课程10 LALM选择。报告每类别准确率并与已发布数据比较。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------|----------|
| WER | ASR分数 | 归一化后的单词级`(S+D+I)/N`。 |
| CER | 字符WER | 用于声调语言或字符级系统。 |
| MOS | 人类意见 | 1-5评分；20+听众×100样本。 |
| UTMOS | ML MOS预测器 | 学习模型；与人类MOS相关约0.9。 |
| SECS | 语音克隆相似度 | 参考和克隆之间的ECAPA余弦。 |
| EER | 说话人验证分数 | FAR=FRR的阈值。 |
| DER | 分离分数 | (FA+Miss+Confusion)/总计。 |
| FAD | 音乐生成质量 | VGGish嵌入上的Fréchet距离。 |
| RTFx | 吞吐量 | 每墙上时钟秒的音频秒数。 |

## 延伸阅读

- [jiwer](https://github.com/jitsu/jiwer) — 带归一化工具的WER/CER库。
- [UTMOS (Saeki et al. 2022)](https://arxiv.org/abs/2204.02152) — 学习的MOS预测器。
- [Fréchet Audio Distance (Kilgour et al. 2019)](https://arxiv.org/abs/1812.08466) — 音乐生成标准。
- [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) — 2026年实时排名。
- [TTS Arena](https://huggingface.co/spaces/TTS-AGI/TTS-Arena) — 人类投票TTS排行榜。
- [MMAU-Pro benchmark](https://mmaubenchmark.github.io/) — LALM推理排行榜。
- [HEAR benchmark](https://hearbenchmark.com/) — 音频SSL基准。
