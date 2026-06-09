# 更新日志

本课程的最新更新内容，按时间倒序排列。

格式参考 [Keep a Changelog](https://keepachangelog.com/)。每条记录注明阶段、课程和变更内容，方便学习者直接查看差异。

## [未发布]

### 新增
- `scripts/scaffold-lesson.sh` — 课程脚手架脚本，可创建 `phases/NN-phase/NN-lesson/` 完整目录结构，并从 `LESSON_TEMPLATE.md` 预填充 `docs/en.md` 骨架。
- `.github/PULL_REQUEST_TEMPLATE.md` — 贡献者检查清单（代码可运行、无代码注释、从零构建优先、每课程原子提交、markdown 链接 ROADMAP 行）。
- `.github/ISSUE_TEMPLATE/bug_report.md` 和 `new_lesson_proposal.md` — 用于 bug 报告和课程提案的结构化模板。
- 本 `CHANGELOG.md` 文件。

## 2026-04 — 阶段 4：计算机视觉 完成

### 新增
- 阶段 4 全部 28 门课程，涵盖图像基础到多模态视觉（VLM、3D、视频、自监督学习）。
- `ROADMAP.md` 中的阶段 4 行已链接为 markdown 链接指向课程目录，使网站能够正确展示。

### 修复
- 阶段 4 跨 15+ 门课程的精度修正：
  - `phase-4/02`：形状计算器指定自适应池化、展平和线性层的 RF/步幅处理。
  - `phase-4/03`：骨干网络选择器描述列出所有覆盖的系列；为 OCR、医疗、工业场景添加了头部指导。
  - `phase-4/04`：分类诊断使用量化阈值针对每种失败模式；`n/a` 用于未定义指标；对少于 3 个类别的情况增加防护。
  - `phase-4/06`：检测指标读取器使用 `AP@0.5`（而非 `mAP@0.5`）；逐类召回率声明为可选；锚点设计器澄清步幅截断和每层单锚点路径。
  - `phase-4/10`：采样器选择器声明 `unet_forward_ms` 作为输入；ControlNet 防护提升为规则 0。
  - `phase-4/14`：ViT 检查器与拒绝规则对齐——端口尝试被审计而非背书。
  - `phase-4/24`：开放词汇堆栈选择器具有显式规则优先级和许可证过滤语义；概念设计器解决步骤-5/规则-80 冲突。
  - `phase-4/25`：VLM 文档中 `_merge` 在占位符不匹配时抛出描述性 `ValueError`；CMER 内部进行归一化。
  - `phase-4/27`：`synthetic_frames` 将 GT 边界框裁剪到帧的高/宽。
  - `phase-4/28`：`rope_3d` 验证维度拆分；从 DiT 块示例中移除了未使用的 `F` 导入。

## 2026-Q1 及更早

### 新增
- 阶段 0（环境搭建与工具）：全部 12 门课程。
- 阶段 1（数学基础）：全部 22 门课程。
- 阶段 2（机器学习基础）：全部 18 门课程。
- 阶段 3（深度学习核心）：涵盖感知机、反向传播、优化器的核心课程。
- 内置 Claude Code 技能：`find-your-level`（分班测试）和 `check-understanding`（逐阶段测验）。
- 网站 aiengineeringfromscratch.com：课程目录、逐课程页面、路线图、277 条术语表。
- 所有 20 个阶段的初始脚手架（`phases/00-*` 到 `phases/19-*`）。
- `LESSON_TEMPLATE.md`、`CONTRIBUTING.md`、`ROADMAP.md`、`README.md`。

[未发布]: https://github.com/rohitg00/ai-engineering-from-scratch/compare/HEAD...HEAD
