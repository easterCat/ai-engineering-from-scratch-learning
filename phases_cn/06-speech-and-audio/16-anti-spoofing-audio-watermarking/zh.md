# 语音反欺骗与音频水印 — ASVspoof 5、AudioSeal、WaveVerify

> 语音克隆比防御部署得更快。2026年生产语音系统需要两样东西：一个检测器（AASIST、RawNet2）分类真实vs伪造语音，和一个水印（AudioSeal）在压缩和编辑后存活。两者都部署，否则不要部署语音克隆。

**类型：** 构建
**语言：** Python
**前置条件：** 阶段6 · 06（说话人识别），阶段6 · 08（语音克隆）
**时间：** ~75分钟

## 问题

三种相关防御：

1. **反欺骗/深度伪造检测。** 给定音频片段，是合成的还是真实的？ASVspoof基准（ASVspoof 2019 → 2021 → 5）是黄金标准。
2. **音频水印。** 在生成音频中嵌入不可感知的信号，检测器以后可以提取。AudioSeal（Meta）和WavMark是开放选项。
3. **认证出处。** 音频文件+元数据的加密签名。C2PA / 内容真实性倡议。

检测处理不合作的对手。水印处理合规 — AI生成的音频应可识别为如此。2026年两者都需要。

## 概念

![反欺骗vs水印vs出处 — 三层防御](../assets/spoofing-watermark.svg)

### ASVspoof 5 — 2024-2025基准

与往届最大变化：

- **众包数据**（不是工作室干净）— 真实条件。
- **约2000说话人**（vs之前约100）。
- **32种攻击算法。** TTS+语音转换+对抗扰动。
- **两个赛道。** 对策（CM）独立检测；欺骗鲁棒ASV（SASV）用于生物识别系统。

ASVspoof 5上的最先进：~7.23% EER。在较旧的ASVspoof 2019 LA上：0.42% EER。真实部署：野外片段上预期5-10% EER。

### AASIST和RawNet2 — 检测模型家族

**AASIST**（2021，更新至2026）。频谱特征上的图注意力。ASVspoof 5对策任务的当前SOTA。

**RawNet2。** 原始波形上的卷积前端+TDNN骨干。更简单的基线；微调后仍有竞争力。

**NeXt-TDNN + SSL特征。** 2025变体：ECAPA风格+WavLM特征+焦点损失。在ASVspoof 2019 LA上实现0.42% EER。

### AudioSeal — 2024年水印默认

Meta的**AudioSeal**（2024年1月，v0.2 2024年12月）。关键设计：

- **局部化。** 以16 kHz采样分辨率（1/16000秒）逐帧检测水印。
- **生成器+检测器联合训练。** 生成器学习嵌入不可感知信号；检测器学习通过增强找到它。
- **鲁棒。** 在MP3/AAC压缩、EQ、速度偏移±10%、噪声混合+10 dB SNR后存活。
- **快速。** 检测器以485×实时运行；比WavMark快1000倍。
- **容量。** 16位payload（可以编码模型ID、生成时间戳、用户ID），可嵌入每个语句。

### WavMark

AudioSeal之前的开放基线。可逆神经网络，32位/秒。问题：

- 同步暴力搜索慢。
- 可以被高斯噪声或MP3压缩移除。
- 不适合实时。

### WaveVerify（2025年7月）

解决AudioSeal的弱点 — 特别是时间操作（反转、速度）。使用FiLM生成器+混合专家检测器。在标准攻击上与AudioSeal竞争；处理时间编辑。

### 对手利用的差距

来自AudioMarkBench："在音高偏移下，所有水印显示比特恢复准确率低于0.6，表明接近完全移除。"**音高偏移是通用攻击。** 没有2026年水印对激进音高修改完全鲁棒。这就是为什么你需要检测（AASIST）与水印并存。

### C2PA / 内容真实性倡议

不是ML技术 — 清单格式。音频文件携带关于创建工具、作者、日期的加密签名元数据。Audobox/Seamless使用它。对出处有好处；如果不良行为者重新编码并剥离元数据则无效。

## 构建

### 步骤1：简单频谱特征检测器（玩具）

```python
def spectral_rolloff(spec, percentile=0.85):
    cum = 0
    total = sum(spec)
    if total == 0:
        return 0
    threshold = total * percentile
    for k, v in enumerate(spec):
        cum += v
        if cum >= threshold:
            return k
    return len(spec) - 1

def is_suspicious(audio):
    spec = magnitude_spectrum(audio)
    rolloff = spectral_rolloff(spec)
    return rolloff / len(spec) > 0.92
```

合成语音通常有异常平坦的高频能量。生产检测器使用AASIST，不是这个。但直觉成立。

### 步骤2：AudioSeal嵌入+检测

```python
from audioseal import AudioSeal
import torch

generator = AudioSeal.load_generator("audioseal_wm_16bits")
detector = AudioSeal.load_detector("audioseal_detector_16bits")

audio = load_wav("generated.wav", sr=16000)[None, None, :]
payload = torch.tensor([[1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0]])
watermark = generator.get_watermark(audio, sample_rate=16000, message=payload)
watermarked = audio + watermark

result, decoded_payload = detector.detect_watermark(watermarked, sample_rate=16000)
# result: [0, 1]中的浮点 — 水印存在的概率
# decoded_payload: 16位；与嵌入的payload匹配
```

### 步骤3：评估 — EER

```python
def eer(real_scores, fake_scores):
    thresholds = sorted(set(real_scores + fake_scores))
    best = (1.0, 0.0)
    for t in thresholds:
        far = sum(1 for s in fake_scores if s >= t) / len(fake_scores)
        frr = sum(1 for s in real_scores if s < t) / len(real_scores)
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2)
    return best[1]
```

### 步骤4：生产集成

```python
def safe_tts(text, voice, clone_reference=None):
    if clone_reference is not None:
        verify_consent(user_id, clone_reference)
    audio = tts_model.synthesize(text, voice)
    audio_with_wm = audioseal_embed(audio, payload=build_payload(user_id, model_id))
    manifest = c2pa_sign(audio_with_wm, user_id, timestamp=now())
    return audio_with_wm, manifest
```

每次生成部署：（1）水印，（2）签名清单，（3）保留策略合规审计日志。

## 使用

| 用例 | 防御 |
|------|------|
| 部署TTS/语音克隆 | 每个输出AudioSeal嵌入（不可协商） |
| 生物识别语音解锁 | AASIST+ECAPA集成；活体挑战 |
| 呼叫中心欺诈检测 | 20%传入呼叫样本上的AASIST |
| 播客真实性 | 上传时C2PA签名，AI生成时AudioSeal |
| 研究/训练检测器 | ASVspoof 5 train/dev/eval集 |

## 陷阱

- **水印但检测器从不运行。** 毫无意义。在CI中部署检测器。
- **没有校准的检测。** AASIST在ASVspoof LA上训练过拟合；真实世界准确率下降。在你的域上校准。
- **音高偏移差距。** 激进音高偏移移除大多数水印。有检测回退。
- **元数据剥离和重新托管。** C2PA通过重新编码可以轻松绕过。始终添加加密+感知（水印）防御。
- **活体作为检测。** 要求用户说随机短语。防止重放攻击但不防止实时克隆。

## 交付

保存为`outputs/skill-spoof-defender.md`。为语音生成部署选择检测模型、水印、出处清单和操作手册。

## 练习

1. **简单。** 运行`code/main.py`。玩具检测器+玩具水印在合成音频上嵌入/检测。
2. **中等。** 安装`audioseal`，在TTS输出中嵌入16位payload，重新解码。用噪声损坏音频并测量比特恢复准确率。
3. **困难。** 在ASVspoof 2019 LA上微调RawNet2或AASIST。测量EER。在保留的F5-TTS生成片段上测试 — 看OOD检测如何退化。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------|----------|
| ASVspoof | 基准 | 双年挑战；2024=ASVspoof 5。 |
| CM（对策） | 检测器 | 分类器：真实语音vs合成/转换。 |
| SASV | 说话人验证+CM | 集成生物识别+欺骗检测。 |
| AudioSeal | Meta水印 | 局部化，16位payload，比WavMark快485倍。 |
| Bit Recovery Accuracy | 水印存活 | 攻击后恢复的payload位比例。 |
| C2PA | 出处清单 | 关于创建/作者的加密元数据。 |
| AASIST | 检测器家族 | 基于图注意力的反欺骗SOTA。 |

## 延伸阅读

- [Todisco et al. (2024). ASVspoof 5](https://dl.acm.org/doi/10.1016/j.csl.2025.101825) — 当前基准。
- [Defossez et al. (2024). AudioSeal](https://arxiv.org/abs/2401.17264) — 水印默认。
- [Chen et al. (2025). WaveVerify](https://arxiv.org/abs/2507.21150) — MoE检测器用于时间攻击。
- [Jung et al. (2022). AASIST](https://arxiv.org/abs/2110.01200) — SOTA检测骨干。
- [AudioMarkBench (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/5d9b7775296a641a1913ab6b4425d5e8-Paper-Datasets_and_Benchmarks_Track.pdf) — 鲁棒性评估。
- [C2PA specification](https://c2pa.org/specifications/specifications/) — 出处清单格式。
