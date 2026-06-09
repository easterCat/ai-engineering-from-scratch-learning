# 语音活动检测与轮换 — Silero、Cobra和刷新技巧

> 每个语音代理都依赖于两个决策：用户现在在说话吗，他们说完了吗？VAD回答第一个。轮换检测（VAD+静音挂起+语义端点模型）回答第二个。任何一个搞错，你的助手要么切断用户要么永远不停。

**类型：** 构建
**语言：** Python
**前置条件：** 阶段6 · 11（实时音频），阶段6 · 12（语音助手）
**时间：** ~45分钟

## 问题

语音代理在每个20 ms块上做出三个不同的决策：

1. **这帧是语音吗？** — VAD。二元，逐帧。
2. **用户是否开始了新语句？** — 起始检测。
3. **用户是否结束了？** — 端点检测（轮换结束）。

天真答案（能量阈值）在任何噪声上失败 — 交通、键盘、人群嘈杂。2026年答案：Silero VAD（开源，深度学习）+ 轮换检测模型（语义端点）+ VAD校准的静音挂起。

## 概念

![VAD级联：能量→Silero→轮换检测器→刷新技巧](../assets/vad-turn-taking.svg)

### 三层VAD级联

**第1层：能量门。** 最便宜。阈值RMS在-40 dBFS。过滤明显静音但在任何高于阈值的噪声上触发。

**第2层：Silero VAD**（2020-2026，MIT）。1M参数。在6000+语言上训练。在单CPU线程上每30 ms块运行约1 ms。5% FPR下87.7% TPR。开源默认。

**第3层：语义轮换检测器。** LiveKit的轮换检测模型（2024-2026）或你自己的小型分类器。区分"句子中暂停"和"说完"。使用语言上下文（语调+最近单词），而不仅仅是静音。

### 关键参数及其默认值

- **阈值。** Silero输出概率；>0.5（默认）或>0.3（敏感）分类为语音。更低阈值=更少首词裁剪，更多误报。
- **最小语音持续时间。** 拒绝短于250 ms的语音 — 通常是咳嗽或椅子噪声。
- **静音挂起（端点）。** VAD返回0后，等待500-800 ms再宣布轮换结束。太短→中断用户。太长→感觉迟钝。
- **预卷缓冲。** VAD触发前保留300-500 ms音频。防止"hey"被裁剪。

### 刷新技巧（Kyutai 2025）

流式STT模型有前瞻延迟（Kyutai STT-1B 500 ms，STT-2.6B 2.5 s）。通常你必须在语音结束后等待那么长时间才能获得转录。刷新技巧：当VAD触发语音结束时，**向STT发送刷新信号**强制立即输出。STT以约4×实时处理，所以500 ms缓冲在约125 ms内完成。

端到端：125 ms VAD + 刷新STT = 对话延迟。

### 2026年VAD比较

| VAD | 5% FPR下TPR | 延迟 | 许可 |
|-----|------------|------|------|
| WebRTC VAD（Google，2013） | 50.0% | 30 ms | BSD |
| Silero VAD（2020-2026） | 87.7% | ~1 ms | MIT |
| Cobra VAD（Picovoice） | 98.9% | ~1 ms | 商业 |
| pyannote分割 | 95% | ~10 ms | MIT风格 |

Silero是正确的默认。Cobra是合规/准确度升级。纯能量VAD在2026年生产中没有位置。

## 构建

### 步骤1：能量门

```python
def energy_vad(chunk, threshold_dbfs=-40.0):
    rms = (sum(x * x for x in chunk) / len(chunk)) ** 0.5
    dbfs = 20.0 * math.log10(max(rms, 1e-10))
    return dbfs > threshold_dbfs
```

### 步骤2：Python中的Silero VAD

```python
from silero_vad import load_silero_vad, get_speech_timestamps

vad = load_silero_vad()
audio = torch.tensor(waveform_16k, dtype=torch.float32)
segments = get_speech_timestamps(
    audio, vad, sampling_rate=16000,
    threshold=0.5,
    min_speech_duration_ms=250,
    min_silence_duration_ms=500,
    speech_pad_ms=300,
)
for s in segments:
    print(f"{s['start']/16000:.2f}s - {s['end']/16000:.2f}s")
```

### 步骤3：轮换结束状态机

```python
class TurnDetector:
    def __init__(self, silence_hangover_ms=500, min_speech_ms=250):
        self.state = "idle"
        self.speech_ms = 0
        self.silence_ms = 0
        self.silence_hangover_ms = silence_hangover_ms
        self.min_speech_ms = min_speech_ms

    def update(self, is_speech, chunk_ms=20):
        if is_speech:
            self.speech_ms += chunk_ms
            self.silence_ms = 0
            if self.state == "idle" and self.speech_ms >= self.min_speech_ms:
                self.state = "speaking"
                return "START"
        else:
            self.silence_ms += chunk_ms
            if self.state == "speaking" and self.silence_ms >= self.silence_hangover_ms:
                self.state = "idle"
                self.speech_ms = 0
                return "END"
        return None
```

### 步骤4：刷新技巧骨架

```python
def flush_on_end(stt_client, audio_buffer):
    stt_client.send_audio(audio_buffer)
    stt_client.send_flush()
    return stt_client.recv_transcript(timeout_ms=150)
```

STT（Kyutai、Deepgram、AssemblyAI）必须支持刷新才能工作。Whisper流式不支持 — 它是基于块的，总是等待块。

## 使用

| 情况 | VAD选择 |
|------|---------|
| 开源、快速、通用 | Silero VAD |
| 商业呼叫中心 | Cobra VAD |
| 设备端（手机） | Silero VAD ONNX |
| 研究/分离 | pyannote分割 |
| 零依赖回退 | WebRTC VAD（传统） |
| 需要轮换结束质量 | Silero + LiveKit轮换检测器分层 |

经验法则：除非真的没有其他选择，否则永远不要部署纯能量VAD。

## 陷阱

- **固定阈值。** 在安静中有效，在嘈杂中失败。要么在设备上校准，要么切换到Silero。
- **太短的静音挂起。** 代理在句子中途中断。500-800 ms是对话语音的最佳点。
- **太长的挂起。** 感觉迟钝。与目标用户进行A/B测试。
- **没有预卷缓冲。** 用户音频的前200-300 ms丢失。始终保留滚动预卷。
- **忽略语义端点。** "Hmm, let me think..."包含长暂停。用户讨厌在思考中被切断。使用LiveKit的轮换检测器或类似工具。

## 交付

保存为`outputs/skill-vad-tuner.md`。为工作负载选择VAD模型、阈值、挂起、预卷和轮换检测策略。

## 练习

1. **简单。** 运行`code/main.py`。模拟语音+静音+语音+咳嗽序列并测试三个VAD层。
2. **中等。** 安装`silero-vad`，处理5分钟录音，调整阈值以最小化首词裁剪和误触发。报告精确率/召回率。
3. **困难。** 构建迷你轮换检测器：Silero VAD + 在最后10个单词嵌入上的3层MLP（使用sentence-transformers）。在手标注轮换结束数据集上训练。以10% F1击败仅Silero。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------|----------|
| VAD | 语音检测器 | 逐帧二元：这是语音吗？ |
| Turn detection | 端点 | VAD+静音挂起+语义端点。 |
| Silence hangover | 说话后等待 | 宣布轮换结束前的等待时间；500-800 ms。 |
| Pre-roll | 说话前缓冲 | VAD触发前保留300-500 ms音频。 |
| Flush trick | Kyutai技巧 | VAD→刷新STT→125 ms而不是500 ms延迟。 |
| Semantic endpoint | "他们有意停止吗？" | 查看单词而不仅仅是静音的ML分类器。 |
| TPR @ FPR 5% | ROC点 | 标准VAD基准；Silero 87.7%，WebRTC 50%。 |

## 延伸阅读

- [Silero VAD](https://github.com/snakers4/silero-vad) — 参考开放VAD。
- [Picovoice Cobra VAD](https://picovoice.ai/products/cobra/) — 商业准确度领导者。
- [Kyutai — Unmute + flush trick](https://kyutai.org/stt) — 低于200 ms的工程技巧。
- [LiveKit — turn detection](https://docs.livekit.io/agents/logic/turns/) — 生产中的语义端点。
- [WebRTC VAD](https://webrtc.googlesource.com/src/) — 传统基线。
- [pyannote segmentation](https://github.com/pyannote/pyannote-audio) — 分离级分割。
