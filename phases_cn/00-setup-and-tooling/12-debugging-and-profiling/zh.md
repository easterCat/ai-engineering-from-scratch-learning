# 调试与性能分析

> 最糟糕的 AI bug 不会崩溃。它们在垃圾数据上静默训练并报告漂亮的损失曲线。

**类型：** Build
**语言：** Python
**前置条件：** 课程 1（开发环境），基本的 PyTorch 熟悉度
**时间：** ~60分钟

## 学习目标

- 使用条件 `breakpoint()` 和 `debug_print` 在训练过程中检查张量形状、数据类型和 NaN 值
- 使用 `cProfile`、`line_profiler` 和 `tracemalloc` 分析训练循环以找到瓶颈
- 检测常见的 AI bug：形状不匹配、NaN 损失、数据泄露和错误设备的张量
- 设置 TensorBoard 以可视化损失曲线、权重直方图和梯度分布

## 问题

AI 代码与普通代码的失败方式不同。Web 应用崩溃时有堆栈跟踪。配置错误的训练循环运行 8 小时，消耗 $200 的 GPU 时间，产生一个预测每个输入平均值的模型。代码从不报错。bug 是一个在错误设备上的张量、一个忘记的 `.detach()` 或标签泄露到特征中。

你需要调试工具在这些静默故障浪费你的时间和计算之前捕获它们。

## 概念

AI 调试在三个层次上操作：

```mermaid
graph TD
    L3["3. 训练动态\n损失曲线，梯度范数，激活值"] --> L2
    L2["2. 张量操作\n形状，数据类型，设备，NaN/Inf 值"] --> L1
    L1["1. 标准 Python\n断点，日志，性能分析，内存"]
```

大多数人直接跳到第 3 层（盯着 TensorBoard）。但 80% 的 AI bug 存在于第 1 层和第 2 层。

## 实践

### 第 1 部分：打印调试（是的，它有效）

打印调试被轻视了。不应该。对于张量代码，有针对性的打印语句比单步调试器更好，因为你需要同时看到形状、数据类型和值范围。

```python
def debug_print(name, tensor):
    print(f"{name}: shape={tensor.shape}, dtype={tensor.dtype}, "
          f"device={tensor.device}, "
          f"min={tensor.min().item():.4f}, max={tensor.max().item():.4f}, "
          f"mean={tensor.mean().item():.4f}, "
          f"has_nan={tensor.isnan().any().item()}")
```

在每个可疑操作后调用此函数。找到 bug 后，删除打印。简单。

### 第 2 部分：Python 调试器（pdb 和 breakpoint）

内置调试器在 AI 工作中被低估了。在你的训练循环中放入 `breakpoint()` 并交互式检查张量。

```python
def training_step(model, batch, criterion, optimizer):
    inputs, labels = batch
    outputs = model(inputs)
    loss = criterion(outputs, labels)

    if loss.item() > 100 or torch.isnan(loss):
        breakpoint()

    loss.backward()
    optimizer.step()
```

当调试器将你带入时，有用的命令：

- `p outputs.shape` 检查形状
- `p loss.item()` 查看损失值
- `p torch.isnan(outputs).sum()` 计算 NaN 数量
- `p model.fc1.weight.grad` 检查梯度
- `c` 继续，`q` 退出

这是条件调试。你只在看起来有问题时停止。对于 10,000 步的训练运行，这很重要。

### 第 3 部分：Python 日志

当你的调试超出快速检查时，用日志替换打印语句。

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

logger.info("开始训练: lr=%.4f, batch_size=%d", lr, batch_size)
logger.warning("检测到损失尖峰: %.4f 在步骤 %d", loss.item(), step)
logger.error("在步骤 %d 出现 NaN 损失，停止", step)
```

日志给你时间戳、严重级别和文件输出。当训练运行在凌晨 3 点失败时，你需要日志文件，而不是滚动出屏幕的终端输出。

### 第 4 部分：计时代码段

知道时间花在哪里是优化的第一步。

```python
import time

class Timer:
    def __init__(self, name=""):
        self.name = name

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        elapsed = time.perf_counter() - self.start
        print(f"[{self.name}] {elapsed:.4f}s")

with Timer("数据加载"):
    batch = next(dataloader_iter)

with Timer("前向传播"):
    outputs = model(batch)

with Timer("反向传播"):
    loss.backward()
```

常见发现：数据加载占训练时间的 60%。修复方法是在 DataLoader 中设置 `num_workers > 0`，而不是更快的 GPU。

### 第 5 部分：cProfile 和 line_profiler

当你需要比手动计时器更多的东西时：

```bash
python -m cProfile -s cumtime train.py
```

这显示按累计时间排序的每个函数调用。逐行性能分析：

```bash
pip install line_profiler
```

```python
@profile
def train_step(model, data, target):
    output = model(data)
    loss = F.cross_entropy(output, target)
    loss.backward()
    return loss

# 运行：kernprof -l -v train.py
```

### 第 6 部分：内存分析

#### 使用 tracemalloc 的 CPU 内存

```python
import tracemalloc

tracemalloc.start()

# 你的代码在这里
model = build_model()
data = load_dataset()

snapshot = tracemalloc.take_snapshot()
top_stats = snapshot.statistics("lineno")
for stat in top_stats[:10]:
    print(stat)
```

#### 使用 memory_profiler 的 CPU 内存

```bash
pip install memory_profiler
```

```python
from memory_profiler import profile

@profile
def load_data():
    raw = read_csv("data.csv")       # 注意内存在这里跳跃
    processed = preprocess(raw)       # 以及这里
    return processed
```

运行 `python -m memory_profiler your_script.py` 查看逐行内存使用。

#### 使用 PyTorch 的 GPU 内存

```python
import torch

if torch.cuda.is_available():
    print(torch.cuda.memory_summary())

    print(f"已分配: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"已缓存: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
```

当你遇到 OOM（内存不足）时：

1. 减小批次大小（首先尝试，始终如此）
2. 使用 `torch.cuda.empty_cache()` 释放缓存内存
3. 对于大型中间结果，使用 `del tensor` 后跟 `torch.cuda.empty_cache()`
4. 使用混合精度（`torch.cuda.amp`）将内存使用减半
5. 对于非常深的模型使用梯度检查点

### 第 7 部分：常见 AI bug 及如何捕获

#### 形状不匹配

最常见的 bug。张量具有形状 `[batch, features]`，而模型期望 `[batch, channels, height, width]`。

```python
def check_shapes(model, sample_input):
    print(f"输入: {sample_input.shape}")
    hooks = []

    def make_hook(name):
        def hook(module, inp, out):
            in_shape = inp[0].shape if isinstance(inp, tuple) else inp.shape
            out_shape = out.shape if hasattr(out, "shape") else type(out)
            print(f"  {name}: {in_shape} -> {out_shape}")
        return hook

    for name, module in model.named_modules():
        hooks.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        model(sample_input)

    for h in hooks:
        h.remove()
```

用一个样本批次运行一次。它映射模型中的每个形状转换。

#### NaN 损失

NaN 损失意味着某些东西爆炸了。常见原因：

- 学习率太高
- 自定义损失中的除以零
- 零或负数的对数
- RNN 中的梯度爆炸

```python
def detect_nan(model, loss, step):
    if torch.isnan(loss):
        print(f"在步骤 {step} 出现 NaN 损失")
        for name, param in model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    print(f"  {name} 中有 NaN 梯度")
                if torch.isinf(param.grad).any():
                    print(f"  {name} 中有 Inf 梯度")
        return True
    return False
```

#### 数据泄露

你的模型在测试集上达到 99% 准确率。听起来很棒。这是个 bug。

```python
def check_data_leakage(train_set, test_set, id_column="id"):
    train_ids = set(train_set[id_column].tolist())
    test_ids = set(test_set[id_column].tolist())
    overlap = train_ids & test_ids
    if overlap:
        print(f"数据泄露: {len(overlap)} 个样本同时在训练集和测试集中")
        return True
    return False
```

还要检查时间泄露：使用未来数据预测过去。分割前按时间戳排序。

#### 错误设备

在不同设备（CPU vs GPU）上的张量会导致运行时错误。但有时张量静默地留在 CPU 上，而其他所有东西都在 GPU 上，训练只是运行缓慢。

```python
def check_devices(model, *tensors):
    model_device = next(model.parameters()).device
    print(f"模型设备: {model_device}")
    for i, t in enumerate(tensors):
        if t.device != model_device:
            print(f"  警告: 张量 {i} 在 {t.device} 上，模型在 {model_device} 上")
```

### 第 8 部分：TensorBoard 基础

TensorBoard 向你展示训练过程中随时间发生的事情。

```bash
pip install tensorboard
```

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("runs/experiment_1")

for step in range(num_steps):
    loss = train_step(model, batch)

    writer.add_scalar("loss/train", loss.item(), step)
    writer.add_scalar("lr", optimizer.param_groups[0]["lr"], step)

    if step % 100 == 0:
        for name, param in model.named_parameters():
            writer.add_histogram(f"weights/{name}", param, step)
            if param.grad is not None:
                writer.add_histogram(f"grads/{name}", param.grad, step)

writer.close()
```

启动它：

```bash
tensorboard --logdir=runs
```

要看什么：

- **损失不下降**：学习率太低，或模型架构问题
- **损失剧烈振荡**：学习率太高
- **损失变成 NaN**：数值不稳定（见上面的 NaN 部分）
- **训练损失下降，验证损失上升**：过拟合
- **权重直方图坍缩到零**：梯度消失
- **梯度直方图爆炸**：需要梯度裁剪

### 第 9 部分：VS Code 调试器

对于交互式调试，使用 `launch.json` 配置 VS Code：

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "调试训练",
            "type": "debugpy",
            "request": "launch",
            "program": "${file}",
            "console": "integratedTerminal",
            "justMyCode": false
        }
    ]
}
```

通过点击行号设置断点。使用变量面板检查张量属性。调试控制台允许你在执行过程中运行任意 Python 表达式。

对于单步调试数据预处理流水线很有用，你想看到每个转换。

## 使用

以下是捕获大多数 AI bug 的调试工作流：

1. **训练前**：用样本批次运行 `check_shapes`。验证输入和输出维度符合预期。
2. **前 10 步**：对损失、输出和梯度使用 `debug_print`。确认没有 NaN 且值在合理范围内。
3. **训练期间**：记录损失、学习率和梯度范数。使用 TensorBoard 进行可视化。
4. **出问题时**：在故障点放入 `breakpoint()`。交互式检查张量。
5. **性能方面**：计时数据加载 vs 前向 vs 反向传播。如果接近 OOM 则分析内存。

## 交付物

运行调试工具包脚本：

```bash
python phases/00-setup-and-tooling/12-debugging-and-profiling/code/debug_tools.py
```

参见 `outputs/prompt-debug-ai-code.md`，其中包含帮助诊断 AI 特定 bug 的提示。

## 练习

1. 运行 `debug_tools.py` 并阅读每个部分的输出。修改虚拟模型以引入 NaN（提示：在前向传播中除以零）并观察检测器捕获它。
2. 使用 `cProfile` 分析训练循环并找出最慢的函数。
3. 使用 `tracemalloc` 找出数据加载流水线中哪一行分配最多内存。
4. 为简单的训练运行设置 TensorBoard 并确定模型是否过拟合。
5. 在训练循环中使用 `breakpoint()`。练习从调试器提示符检查张量形状、设备和梯度值。
