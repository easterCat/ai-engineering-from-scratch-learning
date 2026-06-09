// AI Engineering Viewer - 主应用逻辑

// 全局状态
const state = {
  phases: [],
  currentLesson: null,
  currentLang: 'zh',
  currentCodeFile: null,
  theme: 'light'
}

// DOM 元素缓存
const dom = {}

// 初始化应用
document.addEventListener('DOMContentLoaded', async () => {
  cacheDomElements()
  bindEvents()
  loadTheme()
  
  // 自动加载课程
  await loadCourses()
})

// 缓存 DOM 元素
function cacheDomElements() {
  dom.sidebar = document.getElementById('sidebar')
  dom.sidebarNav = document.getElementById('sidebar-nav')
  dom.emptyState = document.getElementById('empty-state')
  dom.searchInput = document.getElementById('search-input')
  dom.contentToolbar = document.getElementById('content-toolbar')
  dom.langTabs = document.getElementById('lang-tabs')
  dom.docContent = document.getElementById('doc-content')
  dom.welcomeScreen = document.getElementById('welcome-screen')
  dom.codeRunner = document.getElementById('code-runner')
  dom.runnerTabs = document.getElementById('runner-tabs')
  dom.codeDisplay = document.getElementById('code-display')
  dom.outputDisplay = document.getElementById('output-display')
  
  // 按钮
  dom.btnMinimize = document.getElementById('btn-minimize')
  dom.btnMaximize = document.getElementById('btn-maximize')
  dom.btnClose = document.getElementById('btn-close')
  dom.btnCopyCode = document.getElementById('btn-copy-code')
  dom.btnToggleRunner = document.getElementById('btn-toggle-runner')
  dom.btnRunCode = document.getElementById('btn-run-code')
  dom.btnCloseRunner = document.getElementById('btn-close-runner')
  dom.btnClearOutput = document.getElementById('btn-clear-output')
}

// 绑定事件
function bindEvents() {
  // 窗口控制
  dom.btnMinimize?.addEventListener('click', () => window.electronAPI.minimize())
  dom.btnMaximize?.addEventListener('click', () => window.electronAPI.maximize())
  dom.btnClose?.addEventListener('click', () => window.electronAPI.close())
  
  // 搜索
  dom.searchInput?.addEventListener('input', handleSearch)
  
  // 工具栏按钮
  dom.btnCopyCode?.addEventListener('click', handleCopyCode)
  dom.btnToggleRunner?.addEventListener('click', handleToggleRunner)
  dom.btnRunCode?.addEventListener('click', handleRunCode)
  dom.btnCloseRunner?.addEventListener('click', () => {
    dom.codeRunner.style.display = 'none'
    dom.btnToggleRunner.classList.remove('active')
  })
  dom.btnClearOutput?.addEventListener('click', () => {
    dom.outputDisplay.textContent = ''
    dom.outputDisplay.removeAttribute('data-status')
  })
}

// 加载主题
function loadTheme() {
  const savedTheme = localStorage.getItem('theme') || 'light'
  setTheme(savedTheme)
}

// 设置主题
function setTheme(theme) {
  state.theme = theme
  document.documentElement.setAttribute('data-theme', theme)
  localStorage.setItem('theme', theme)
}

// 加载课程
async function loadCourses() {
  try {
    const phases = await window.electronAPI.scanCourses()
    if (!phases) {
      throw new Error('无法扫描课程')
    }
    
    state.phases = phases
    renderSidebar()
    
  } catch (error) {
    console.error('加载课程失败:', error)
    dom.sidebarNav.innerHTML = `
      <div class="empty-state">
        <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" opacity="0.4">
          <circle cx="12" cy="12" r="10"/>
          <path d="M15 9l-6 6M9 9l6 6"/>
        </svg>
        <p>加载失败: ${error.message}</p>
      </div>
    `
  }
}

// 渲染侧边栏
function renderSidebar(filter = '') {
  if (!state.phases || state.phases.length === 0) {
    dom.sidebarNav.innerHTML = `
      <div class="empty-state">
        <p>没有找到课程</p>
      </div>
    `
    return
  }
  
  let html = ''
  const filterLower = filter.toLowerCase()
  
  for (const phase of state.phases) {
    const filteredLessons = phase.lessons.filter(lesson => {
      if (!filter) return true
      return lesson.name.toLowerCase().includes(filterLower) ||
             lesson.id.toLowerCase().includes(filterLower)
    })
    
    if (filteredLessons.length === 0) continue
    
    html += `
      <div class="phase-group">
        <div class="phase-header" data-phase="${phase.id}">
          <span class="phase-header-icon">
            <svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor">
              <path d="M2 4l4 4 4-4"/>
            </svg>
          </span>
          <span>${phase.name}</span>
          <span style="margin-left: auto; opacity: 0.5">${filteredLessons.length}</span>
        </div>
        <div class="phase-lessons">
    `
    
    for (const lesson of filteredLessons) {
      const isActive = state.currentLesson?.id === lesson.id
      const displayName = filter 
        ? highlightMatch(lesson.name, filter)
        : lesson.name
      
      html += `
        <div class="lesson-item ${isActive ? 'active' : ''}" 
             data-phase="${phase.id}" 
             data-lesson="${lesson.id}">
          <span class="lesson-item-icon"></span>
          <span>${displayName}</span>
        </div>
      `
    }
    
    html += `
        </div>
      </div>
    `
  }
  
  if (!html) {
    html = '<div class="no-results">没有找到匹配的课程</div>'
  }
  
  dom.sidebarNav.innerHTML = html
  bindLessonEvents()
}

// 绑定课程点击事件
function bindLessonEvents() {
  document.querySelectorAll('.phase-header').forEach(header => {
    header.addEventListener('click', () => {
      header.classList.toggle('collapsed')
    })
  })
  
  document.querySelectorAll('.lesson-item').forEach(item => {
    item.addEventListener('click', () => {
      const phaseId = item.dataset.phase
      const lessonId = item.dataset.lesson
      selectLesson(phaseId, lessonId)
    })
  })
}

// 选择课程
async function selectLesson(phaseId, lessonId) {
  const phase = state.phases.find(p => p.id === phaseId)
  if (!phase) return
  
  const lesson = phase.lessons.find(l => l.id === lessonId)
  if (!lesson) return
  
  state.currentLesson = lesson
  
  // 更新侧边栏激活状态
  document.querySelectorAll('.lesson-item').forEach(item => {
    item.classList.toggle('active', 
      item.dataset.phase === phaseId && item.dataset.lesson === lessonId
    )
  })
  
  // 显示工具栏
  dom.contentToolbar.style.display = 'flex'
  
  // 渲染语言标签
  renderLangTabs(lesson)
  
  // 加载文档
  await loadDocument(lesson)
  
  // 加载代码文件
  loadCodeFiles(lesson)
}

// 渲染语言标签
function renderLangTabs(lesson) {
  const langs = Object.keys(lesson.docs)
  let html = ''
  
  for (const lang of langs) {
    const isActive = lang === state.currentLang
    const label = lang === 'zh' ? '中文' : lang === 'en' ? 'English' : lang.toUpperCase()
    html += `<button class="lang-tab ${isActive ? 'active' : ''}" data-lang="${lang}">${label}</button>`
  }
  
  dom.langTabs.innerHTML = html
  
  dom.langTabs.querySelectorAll('.lang-tab').forEach(tab => {
    tab.addEventListener('click', () => {
      state.currentLang = tab.dataset.lang
      dom.langTabs.querySelectorAll('.lang-tab').forEach(t => t.classList.remove('active'))
      tab.classList.add('active')
      loadDocument(state.currentLesson)
    })
  })
}

// 加载文档
async function loadDocument(lesson) {
  const docPath = lesson.docs[state.currentLang] || lesson.docs[Object.keys(lesson.docs)[0]]
  if (!docPath) {
    dom.docContent.innerHTML = '<div class="welcome-screen"><p>没有找到文档</p></div>'
    return
  }
  
  try {
    const content = await window.electronAPI.readFile(docPath)
    if (content === null) {
      throw new Error('无法读取文件')
    }
    
    const html = await renderMarkdown(content)
    
    dom.docContent.innerHTML = `<div class="doc-body">${html}</div>`
    
    // 渲染 Mermaid 图表
    renderMermaidDiagrams()
    
    // 滚动到顶部
    dom.docContent.scrollTop = 0
    
  } catch (error) {
    console.error('加载文档失败:', error)
    dom.docContent.innerHTML = `
      <div class="welcome-screen">
        <p>加载文档失败: ${error.message}</p>
      </div>
    `
  }
}

// 渲染 Markdown
async function renderMarkdown(content) {
  if (window.markdownit) {
    const md = window.markdownit({
      html: true,
      linkify: true,
      typographer: true,
      highlight: function (str, lang) {
        return `<div class="code-block-wrapper"><div class="code-block-header"><span class="code-block-lang">${lang || 'text'}</span><div class="code-block-actions"><button class="code-block-btn" onclick="copyCodeBlock(this)"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg> 复制</button></div></div><div class="code-block-content"><pre><code class="language-${lang || 'text'}">${escapeHtml(str)}</code></pre></div></div>`
      }
    })
    
    return md.render(content)
  }
  
  return simpleMarkdownRender(content)
}

// 简单的 Markdown 渲染（备用）
function simpleMarkdownRender(content) {
  let html = content
    .replace(/^### (.+)$/gm, '<h3>$1</h3>')
    .replace(/^## (.+)$/gm, '<h2>$1</h2>')
    .replace(/^# (.+)$/gm, '<h1>$1</h1>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g, '<em>$1</em>')
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2">$1</a>')
    .replace(/^- (.+)$/gm, '<li>$1</li>')
    .replace(/^> (.+)$/gm, '<blockquote><p>$1</p></blockquote>')
    .replace(/```(\w*)\n([\s\S]*?)```/g, (match, lang, code) => {
      return `<div class="code-block-wrapper"><div class="code-block-header"><span class="code-block-lang">${lang || 'text'}</span></div><div class="code-block-content"><pre><code class="language-${lang || 'text'}">${escapeHtml(code.trim())}</code></pre></div></div>`
    })
    .replace(/\n\n/g, '</p><p>')
    .replace(/\n/g, '<br>')
  
  if (!html.startsWith('<')) {
    html = `<p>${html}</p>`
  }
  
  return html
}

// 渲染 Mermaid 图表
async function renderMermaidDiagrams() {
  if (!window.mermaid) return
  
  const mermaidBlocks = document.querySelectorAll('code.language-mermaid')
  
  for (const block of mermaidBlocks) {
    const container = block.closest('.code-block-wrapper')
    if (!container) continue
    
    const code = block.textContent
    const div = document.createElement('div')
    div.className = 'mermaid'
    div.textContent = code
    
    container.replaceWith(div)
  }
  
  try {
    await window.mermaid.run()
  } catch (e) {
    console.warn('Mermaid 渲染失败:', e)
  }
}

// 加载代码文件
function loadCodeFiles(lesson) {
  if (!lesson.code || lesson.code.length === 0) {
    dom.codeRunner.style.display = 'none'
    dom.btnToggleRunner.style.display = 'none'
    return
  }
  
  dom.btnToggleRunner.style.display = 'inline-flex'
  
  let html = ''
  for (let i = 0; i < lesson.code.length; i++) {
    const code = lesson.code[i]
    const isActive = i === 0
    const langColor = getLanguageColor(code.lang)
    html += `
      <button class="runner-tab ${isActive ? 'active' : ''}" data-index="${i}">
        <span class="runner-tab-dot" style="background: ${langColor}"></span>
        <span>${code.name}</span>
      </button>
    `
  }
  
  dom.runnerTabs.innerHTML = html
  
  dom.runnerTabs.querySelectorAll('.runner-tab').forEach(tab => {
    tab.addEventListener('click', () => {
      const index = parseInt(tab.dataset.index)
      selectCodeFile(index)
    })
  })
  
  selectCodeFile(0)
}

// 选择代码文件
async function selectCodeFile(index) {
  if (!state.currentLesson?.code?.[index]) return
  
  state.currentCodeFile = index
  const code = state.currentLesson.code[index]
  
  dom.runnerTabs.querySelectorAll('.runner-tab').forEach((tab, i) => {
    tab.classList.toggle('active', i === index)
  })
  
  try {
    const content = await window.electronAPI.readFile(code.path)
    if (content !== null) {
      dom.codeDisplay.textContent = content
      dom.codeDisplay.className = `language-${code.lang}`
    }
  } catch (error) {
    console.error('加载代码失败:', error)
    dom.codeDisplay.textContent = '// 无法加载代码文件'
  }
}

// 搜索处理
function handleSearch(e) {
  const filter = e.target.value.trim()
  renderSidebar(filter)
}

// 复制代码
function handleCopyCode() {
  const code = dom.codeDisplay.textContent
  if (code) {
    navigator.clipboard.writeText(code).then(() => {
      const btn = dom.btnCopyCode
      btn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20 6L9 17l-5-5"/></svg>`
      setTimeout(() => {
        btn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>`
      }, 2000)
    })
  }
}

// 切换代码运行器
function handleToggleRunner() {
  const isVisible = dom.codeRunner.style.display !== 'none'
  dom.codeRunner.style.display = isVisible ? 'none' : 'flex'
  dom.btnToggleRunner.classList.toggle('active', !isVisible)
}

// 运行代码
async function handleRunCode() {
  if (!state.currentLesson?.code?.[state.currentCodeFile]) return
  
  const code = state.currentLesson.code[state.currentCodeFile]
  const content = dom.codeDisplay.textContent
  
  dom.outputDisplay.textContent = '正在运行...'
  dom.outputDisplay.setAttribute('data-status', 'running')
  dom.btnRunCode.disabled = true
  
  try {
    const result = await window.electronAPI.runCode(content, code.lang)
    
    dom.outputDisplay.textContent = result.output || '(无输出)'
    dom.outputDisplay.setAttribute('data-status', result.success ? 'success' : 'error')
    
  } catch (error) {
    dom.outputDisplay.textContent = `运行错误: ${error.message}`
    dom.outputDisplay.setAttribute('data-status', 'error')
  } finally {
    dom.btnRunCode.disabled = false
  }
}

// 获取语言颜色
function getLanguageColor(lang) {
  const colors = {
    python: '#3776ab',
    javascript: '#f7df1e',
    typescript: '#3178c6',
    rust: '#dea584',
    julia: '#9558b2',
    bash: '#4eaa25',
    shell: '#4eaa25',
    json: '#292929',
    yaml: '#cb171e',
    html: '#e34c26',
    css: '#563d7c'
  }
  return colors[lang] || '#6b717a'
}

// HTML 转义
function escapeHtml(str) {
  const div = document.createElement('div')
  div.textContent = str
  return div.innerHTML
}

// 高亮匹配文本
function highlightMatch(text, query) {
  if (!query) return text
  const regex = new RegExp(`(${query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})`, 'gi')
  return text.replace(regex, '<mark>$1</mark>')
}

// 复制代码块（全局函数）
window.copyCodeBlock = function(btn) {
  const codeBlock = btn.closest('.code-block-wrapper')
  const code = codeBlock.querySelector('code')
  
  navigator.clipboard.writeText(code.textContent).then(() => {
    btn.classList.add('copied')
    btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20 6L9 17l-5-5"/></svg> 已复制`
    setTimeout(() => {
      btn.classList.remove('copied')
      btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg> 复制`
    }, 2000)
  })
}
