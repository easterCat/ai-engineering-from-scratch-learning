# AI Engineering Viewer

AI Engineering from Scratch 课程查看器 - 现代简约玻璃拟态设计

## 功能特性

- 📚 浏览 20 个阶段、473 个课程
- 🌐 支持中英文切换
- 🎨 玻璃拟态 UI 设计，护眼低饱和配色
- 💻 代码语法高亮
- ▶️ 在线运行 Python、JavaScript、Shell 代码
- 🔍 课程搜索功能

## 安装

### 前置要求

- Node.js 18+
- npm

### 安装步骤

```bash
# 进入 desktop 目录
cd desktop

# 安装依赖
npm install

# 启动应用
npm start
```

### 开发模式

```bash
npm run dev
```

### 打包

```bash
npm run build
```

## 使用说明

1. 启动应用后，左侧会自动显示课程列表
2. 点击课程即可查看文档
3. 文档支持中英文切换（工具栏）
4. 代码块可以复制和运行
5. 支持搜索课程

## 技术栈

- Electron 28
- markdown-it (Markdown 渲染)
- Mermaid (图表渲染)

## 项目结构

```
desktop/
├── src/
│   ├── main.js           # Electron 主进程
│   ├── preload.js        # 预加载脚本
│   └── renderer/
│       ├── index.html    # 主窗口
│       ├── styles/       # CSS 样式
│       └── js/           # 前端逻辑
├── lib/
│   └── code-runner.js    # 代码执行器
└── package.json
```

## 设计理念

- 现代简约玻璃拟态设计
- 低饱和柔色护眼配色
- 半透磨砂质感
- 细腻动态光效
- 文档区纯白清晰
- 长时间阅读舒适
