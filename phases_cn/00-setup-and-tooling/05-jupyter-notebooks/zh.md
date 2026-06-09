# Jupyter Notebook

> Notebook 是 AI 工程的实验台。你在这里原型验证，然后将有效的内容投入生产。

**类型：** Build
**语言：** Python
**前置条件：** 阶段 0，课程 01
**时间：** ~30分钟

## 学习目标

- 安装并启动 JupyterLab、Jupyter Notebook 或带有 Jupyter 扩展的 VS Code
- 使用魔法命令（`%timeit`、`%%time`、`%matplotlib inline`）进行基准测试和内联可视化
- 区分何时使用 Notebook 与脚本，并应用"在 Notebook 中探索，在脚本中交付"的工作流
- 识别和避免常见的 Notebook 陷阱：乱序执行、隐藏状态和内存泄漏

## 问题

每篇 AI 论文、教程和 Kaggle 竞赛都使用 Jupyter Notebook。它们让你可以分段运行代码、内联查看输出、混合代码和解释，并快速迭代。如果你不使用 Notebook 学习 AI，就像没有草稿纸做数学作业一样。

但 Notebook 确实有陷阱。人们用它们做所有事情，包括它们不擅长的事情。知道何时使用 Notebook、何时使用脚本将为你省去以后的调试噩梦。

## 概念

Notebook 是一个单元格列表。每个单元格要么是代码，要么是文本。

```mermaid
graph TD
    A["**Markdown 单元格**\n# 我的实验\n测试学习率 0.01"] --> B["**代码单元格** ► 运行\nmodel.fit(X, y, lr=0.01)\n---\n输出: loss = 0.342"]
    B --> C["**代码单元格** ► 运行\nplt.plot(losses)\n---\n输出: 内联图表"]
```

内核是一个在后台运行的 Python 进程。当你运行一个单元格时，它将代码发送给内核，内核执行并返回结果。所有单元格共享同一个内核，因此变量在单元格之间持续存在。

```mermaid
graph LR
    A[Notebook UI] <--> B[内核\nPython 进程]
    B --> C[在内存中保持变量]
    B --> D[按你点击的任意顺序运行单元格]
    B --> E[重启时销毁]
```

那个"任意顺序"既是超能力，也是定时炸弹。

## 实践

### 步骤 1：选择你的界面

三种选择，一种格式：

| 界面 | 安装方式 | 适合场景 |
|------|----------|----------|
| JupyterLab | `pip install jupyterlab` 然后 `jupyter lab` | 完整的 IDE 体验，多标签页，文件浏览器，终端 |
| Jupyter Notebook | `pip install notebook` 然后 `jupyter notebook` | 简单，轻量，一次一个 Notebook |
| VS Code | 安装 "Jupyter" 扩展 | 已在你的编辑器中，git 集成，调试 |

三者都读写相同的 `.ipynb` 文件。选择你喜欢的。JupyterLab 在 AI 工作中最常见。

```bash
pip install jupyterlab
jupyter lab
```

### 步骤 2：重要的键盘快捷键

你在两种模式下操作。按 `Escape` 进入命令模式（左侧蓝色条），按 `Enter` 进入编辑模式（绿色条）。

**命令模式（最常用）：**

| 快捷键 | 操作 |
|--------|------|
| `Shift+Enter` | 运行单元格，移动到下一个 |
| `A` | 在上方插入单元格 |
| `B` | 在下方插入单元格 |
| `DD` | 删除单元格 |
| `M` | 转换为 markdown |
| `Y` | 转换为代码 |
| `Z` | 撤销单元格操作 |
| `Ctrl+Shift+H` | 显示所有快捷键 |

**编辑模式：**

| 快捷键 | 操作 |
|--------|------|
| `Tab` | 自动补全 |
| `Shift+Tab` | 显示函数签名 |
| `Ctrl+/` | 切换注释 |

`Shift+Enter` 是你一天会用一千次的快捷键。首先学会它。

### 步骤 3：单元格类型

**代码单元格** 运行 Python 并显示输出：

```python
import numpy as np
data = np.random.randn(1000)
data.mean(), data.std()
```

输出：`(0.0032, 0.9987)`

**Markdown 单元格** 渲染格式化文本。用于记录你正在做什么以及为什么。支持标题、粗体、斜体、LaTeX 数学（`$E = mc^2$`）、表格和图片。

### 步骤 4：魔法命令

这些不是 Python。它们是 Jupyter 特有的命令，以 `%`（行魔法）或 `%%`（单元格魔法）开头。

**计时你的代码：**

```python
%timeit np.random.randn(10000)
```

输出：`45.2 us +/- 1.3 us per loop`

```python
%%time
model.fit(X_train, y_train, epochs=10)
```

输出：`Wall time: 2.34 s`

`%timeit` 多次运行代码并取平均值。`%%time` 运行一次。对微基准测试使用 `%timeit`，对训练运行使用 `%%time`。

**启用内联图表：**

```python
%matplotlib inline
```

每个 `plt.plot()` 或 `plt.show()` 现在直接在 Notebook 中渲染。

**无需离开 Notebook 安装包：**

```python
!pip install scikit-learn
```

`!` 前缀运行任何 shell 命令。

**检查环境变量：**

```python
%env CUDA_VISIBLE_DEVICES
```

### 步骤 5：内联显示富输出

Notebook 自动显示单元格中的最后一个表达式。但你可以控制它：

```python
import pandas as pd

df = pd.DataFrame({
    "模型": ["线性回归", "随机森林", "神经网络"],
    "准确率": [0.72, 0.89, 0.94],
    "训练时间": [0.1, 2.3, 45.6]
})
df
```

这渲染了一个格式化的 HTML 表格，而不是文本转储。图表也一样：

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 4))
plt.plot([1, 2, 3, 4], [1, 4, 2, 3])
plt.title("内联图表")
plt.show()
```

图表直接出现在单元格下方。这就是 Notebook 主导 AI 工作的原因。你可以同时看到数据、图表和代码。

对于图片：

```python
from IPython.display import Image, display
display(Image(filename="architecture.png"))
```

### 步骤 6：Google Colab

Colab 是一个免费的云端 Jupyter Notebook。它提供 GPU、预装库和 Google Drive 集成。无需设置。

1. 访问 [colab.research.google.com](https://colab.research.google.com)
2. 上传本课程中的任何 `.ipynb` 文件
3. 运行时 > 更改运行时类型 > T4 GPU（免费）

Colab 与本地 Jupyter 的区别：
- 文件在会话之间不持久（保存到 Drive 或下载）
- 预装：numpy, pandas, matplotlib, torch, tensorflow, sklearn
- `from google.colab import files` 上传/下载文件
- `from google.colab import drive; drive.mount('/content/drive')` 用于持久存储
- 会话在 90 分钟不活动后超时（免费层）

## 使用

### Notebook 与脚本：何时使用哪种

| 使用 Notebook 的场景 | 使用脚本的场景 |
|----------------------|----------------|
| 探索数据集 | 训练流水线 |
| 模型原型验证 | 可复用工具 |
| 可视化结果 | 任何带 `if __name__` 的代码 |
| 解释你的工作 | 按计划运行的代码 |
| 快速实验 | 生产代码 |
| 课程练习 | 包和库 |

规则：**在 Notebook 中探索，在脚本中交付**。

AI 中的常见工作流：
1. 在 Notebook 中探索数据
2. 在 Notebook 中原型验证你的模型
3. 一旦它工作了，将代码移到 `.py` 文件
4. 将这些 `.py` 文件导入回 Notebook 以进行进一步实验

### 常见陷阱

**乱序执行。** 你运行单元格 5，然后单元格 2，然后单元格 7。Notebook 在你的机器上工作，但当别人从上到下运行时就会崩溃。修复：共享前使用 Kernel > Restart & Run All。

**隐藏状态。** 你删除了一个单元格，但它创建的变量仍在内存中。Notebook 看起来很干净，但依赖于一个幽灵单元格。修复：定期重启内核。

**内存泄漏。** 加载 4GB 数据集，训练模型，加载另一个数据集。什么都没有释放。修复：`del variable_name` 和 `gc.collect()`，或重启内核。

## 交付物

本课程产出：
- `outputs/prompt-notebook-helper.md` 用于调试 Notebook 问题

## 练习

1. 打开 JupyterLab，创建一个 Notebook，使用 `%timeit` 比较列表推导式与 numpy 创建 100,000 个随机数的速度
2. 创建一个包含 markdown 和代码单元格的 Notebook，加载 CSV，显示 DataFrame，并绘制图表。然后运行 Kernel > Restart & Run All 验证它从上到下都能运行
3. 将 `code/notebook_tips.py` 中的代码粘贴到 Colab Notebook 中，使用免费 GPU 运行

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------|----------|
| 内核 | "运行我代码的东西" | 一个独立的 Python 进程，执行单元格并保持变量在内存中 |
| 单元格 | "一个代码块" | Notebook 中可独立运行的单元，可以是代码或 markdown |
| 魔法命令 | "Jupyter 技巧" | 以 `%` 或 `%%` 开头的特殊命令，控制 Notebook 环境 |
| `.ipynb` | "Notebook 文件" | 包含单元格、输出和元数据的 JSON 文件。代表 IPython Notebook |

## 延伸阅读

- [JupyterLab 文档](https://jupyterlab.readthedocs.io/) 获取完整功能集
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) 了解 Colab 特定的限制和功能
- [28 个 Jupyter Notebook 技巧](https://www.dataquest.io/blog/jupyter-notebook-tips-tricks-shortcuts/) 高级用户快捷键
