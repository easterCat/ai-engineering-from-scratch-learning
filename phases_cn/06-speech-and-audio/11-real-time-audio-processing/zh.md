# 实时音频处理

> 批处理流水线处理文件。实时流水线在下一个20毫秒到来之前处理接下来的20毫秒。每个对话AI、广播工作室和电话机器人都依赖于这个延迟预算。

**类型：** 构建
**语言：** Python
**前置条件：** 阶段6 · 02（频谱图），阶段6 · 04（ASR），阶段6 · 07（TTS）
**时间：** ~75分钟

## 问题

你想要一个感觉活着的语音助手。人类对话轮换延迟约230 ms（静音到响应）。任何高于500 ms的感觉像机器人；高于1500 ms感觉坏了。2026年完整**听取→理解→响应→说话**循环的预算：

| 阶段 | 预算 |
|------|------|
| 麦克风→缓冲 | 20 ms |
| VAD | 10 ms |
| ASR（流式） | 150 ms |
| LLM（第一个标记） | 100 ms |
| TTS（第一个块） | 100 ms |
| 渲染→扬声器 | 20 ms |
| **总计** | **~400 ms** |

Moshi（Kyutai，2024）计时200 ms全双工。GPT-4o-realtime（2024）计时~320 ms。2022年的级联流水线在2500 ms部署。10倍改进来自三项技术：（1）到处流式，（2）带部分结果的异步流水线，（3）可中断生成。

## 概念

![带环形缓冲、VAD门控、中断的流式音频流水线](../assets/real-time.svg)

**帧/块/窗口。** 实时音频以固定大小块流动。常见选择：20 ms（16 kHz下320样本）。下游所有内容必须跟上这个节奏。

**环形缓冲。** 固定大小的循环缓冲。生产者线程写入新帧，消费者线程读取。防止热路径中的分配。大小≈最大延迟×采样率；2秒16 kHz环=32,000样本。

**VAD（语音活动检测）。** 当没人说话时门控下游工作。Silero VAD 4.0（2024）在CPU上每30 ms帧运行<1 ms。`webrtcvad`是较旧的替代。

**流式ASR。** 在音频到达时发出部分转录的模型。Parakeet-CTC-0.6B流式模式（NeMo，2024）在320 ms延迟下做2-5% WER。Whisper-Streaming（Macháček等人，2023）分块Whisper以~2 s延迟接近流式。

**中断。** 当用户在助手说话时说话，你必须（a）检测插入，（b）停止TTS，（c）丢弃剩余LLM输出。全部在100 ms内，否则用户感知到聋的助手。

**WebRTC Opus传输。** 20 ms帧，48 kHz，自适应比特率8-128 kbps。浏览器和移动标准。LiveKit、Daily.co、Pion是2026年构建语音应用的栈。

**抖动缓冲。** 网络数据包无序/迟到到达。抖动缓冲重新排序和平滑；太小→可听见的间隙，太大→延迟。60-80 ms典型。

### 常见陷阱

- **线程争用。** Python的GIL+重模型可能饿死音频线程。使用C回调音频库（sounddevice、PortAudio）并让Python远离热路径。
- **采样率转换延迟。** 流水线内的重采样增加5-20 ms。要么预先重采样，要么使用零延迟重采样器（PolyPhase、`soxr_hq`）。
- **TTS预热。** 即使像Kokoro这样的快速TTS在第一次请求上也有100-200 ms预热。缓存模型并在第一次真实轮换前用虚拟运行预热。
- **回声消除。** 没有AEC，TTS输出重新进入麦克风并在机器人自己的语音上触发ASR。WebRTC AEC3是开源默认。

## 构建

### 步骤1：环形缓冲

```python
import collections

class RingBuffer:
    def __init__(self, capacity):
        self.buf = collections.deque(maxlen=capacity)
    def write(self, frame):
        self.buf.extend(frame)
    def read(self, n):
        return [self.buf.popleft() for _ in range(min(n, len(self.buf)))]
    def level(self):
        return len(self.buf)
```

容量决定最大缓冲延迟。16 kHz下32,000样本=2秒。

### 步骤2：VAD门控

```python
def simple_energy_vad(frame, threshold=0.01):
    return sum(x * x for x in frame) / len(frame) > threshold ** 2
```

生产中替换为Silero VAD：

```python
import torch
vad, _ = torch.hub.load("snakers4/silero-vad", "silero_vad")
is_speech = vad(torch.tensor(frame), 16000).item() > 0.5
```

### 步骤3：流式ASR

```python
# 通过NeMo的Parakeet-CTC-0.6B流式
from nemo.collections.asr.models import EncDecCTCModelBPE
asr = EncDecCTCModelBPE.from_pretrained("nvidia/parakeet-ctc-0.6b")
# chunk_ms=320 ms, look_ahead_ms=80 ms
for chunk in audio_stream():
    partial_text = asr.transcribe_streaming(chunk)
    print(partial_text, end="\r")
```

### 步骤4：中断处理器

```python
class Dialog:
    def __init__(self):
        self.tts_task = None

    def on_user_speech(self, frame):
        if self.tts_task and not self.tts_task.done():
            self.tts_task.cancel()   # 插入
        # 然后馈送到流式ASR

    def on_final_user_utterance(self, text):
        self.tts_task = asyncio.create_task(self.reply(text))

    async def reply(self, text):
        async for tts_chunk in llm_then_tts(text):
            speaker.write(tts_chunk)
```

依赖于异步I/O和可取消的TTS流式传输。WebRTC peerconnection.stop()在音频轨道上是规范方式。

## 使用

2026年的工具栈：

| 层 | 选择 |
|----|------|
| 传输 | LiveKit（WebRTC）或Pion（Go） |
| VAD | Silero VAD 4.0 |
| 流式ASR | Parakeet-CTC-0.6B或Whisper-Streaming |
| LLM首标记 | Groq、Cerebras、vLLM-streaming |
| 流式TTS | Kokoro或ElevenLabs Turbo v2.5 |
| 回声消除 | WebRTC AEC3 |
| 端到端原生 | OpenAI Realtime API或Moshi |

## 陷阱

- **缓冲500 ms以求安全。** 缓冲*是*你的延迟下限。缩小它。
- **不固定线程。** 音频回调在比UI优先级低的线程上=负载下出现故障。
- **TTS块太小。** 低于200 ms的块使声码器伪影可听见。320 ms块是最佳点。
- **没有抖动缓冲。** 真实网络有抖动；没有平滑你会得到爆裂声。
- **单次错误处理。** 音频流水线必须防崩溃。一个异常杀死会话。

## 交付

保存为`outputs/skill-realtime-designer.md`。设计带有每个阶段具体延迟预算的实时音频流水线。

## 练习

1. **简单。** 运行`code/main.py`。模拟环形缓冲+能量VAD；打印假10秒流的阶段延迟。
2. **中等。** 使用`sounddevice`，构建一个直通循环，以20 ms帧处理你的麦克风并在每帧打印VAD状态。
3. **困难。** 使用`aiortc`构建全双工回声测试：浏览器→WebRTC→Python→WebRTC→浏览器。用1 kHz脉冲测量端到端延迟。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------|----------|
| Ring buffer | 循环队列 | 固定大小、无锁（或SPSC锁定）的音频帧FIFO。 |
| VAD | 静音门 | 标记语音vs非语音的模型或启发式。 |
| Streaming ASR | 实时STT | 在音频到达时发出部分文本；有限前瞻。 |
| Jitter buffer | 网络平滑器 | 重新排序无序数据包的队列；60-80 ms典型。 |
| AEC | 回声消除 | 减去扬声器到麦克风的反馈路径。 |
| Barge-in | 用户中断 | 系统在TTS中途检测到用户语音；必须取消播放。 |
| Full duplex | 同时双向 | 用户和机器人可以同时说话；Moshi是全双工。 |

## 延伸阅读

- [Macháček et al. (2023). Whisper-Streaming](https://arxiv.org/abs/2307.14743) — 分块接近流式Whisper。
- [Kyutai (2024). Moshi](https://kyutai.org/Moshi.pdf) — 全双工200 ms延迟。
- [LiveKit Agents framework (2024)](https://docs.livekit.io/agents/) — 生产音频代理编排。
- [Silero VAD repo](https://github.com/snakers4/silero-vad) — 低于1 ms VAD，Apache 2.0。
- [WebRTC AEC3 paper](https://webrtc.googlesource.com/src/+/main/modules/audio_processing/aec3/) — 开源下的回声消除。
