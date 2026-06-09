const { app, BrowserWindow, ipcMain, dialog } = require('electron')
const path = require('path')
const fs = require('fs')
const codeRunner = require('../lib/code-runner')

// 项目根目录（desktop 的上级目录）
const projectRoot = path.join(__dirname, '..', '..')

function createWindow () {
  const mainWindow = new BrowserWindow({
    width: 1400,
    height: 900,
    minWidth: 1000,
    minHeight: 700,
    frame: false,
    titleBarStyle: 'hidden',
    backgroundColor: '#f0f2f5',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false
    }
  })

  mainWindow.loadFile(path.join(__dirname, 'renderer', 'index.html'))
  
  // 开发模式打开 DevTools
  if (process.argv.includes('--dev')) {
    mainWindow.webContents.openDevTools()
  }
}

app.whenReady().then(() => {
  createWindow()

  app.on('activate', function () {
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
  })
})

app.on('window-all-closed', function () {
  if (process.platform !== 'darwin') app.quit()
})

// 获取项目路径
ipcMain.handle('get-project-path', () => {
  return projectRoot
})

// 扫描课程结构
ipcMain.handle('scan-courses', async () => {
  try {
    const phasesDir = path.join(projectRoot, 'phases')
    const phasesCnDir = path.join(projectRoot, 'phases_cn')
    
    if (!fs.existsSync(phasesDir)) {
      throw new Error('未找到 phases 目录，请确保程序在正确的位置')
    }

    const phases = []
    const phaseEntries = fs.readdirSync(phasesDir).sort()

    for (const phaseEntry of phaseEntries) {
      const phasePath = path.join(phasesDir, phaseEntry)
      const stat = fs.statSync(phasePath)
      
      if (!stat.isDirectory()) continue

      // 读取阶段 README
      const readmePath = path.join(phasePath, 'README.md')
      let phaseName = phaseEntry
      if (fs.existsSync(readmePath)) {
        const readme = fs.readFileSync(readmePath, 'utf-8')
        const titleMatch = readme.match(/^#\s+(.+)$/m)
        if (titleMatch) phaseName = titleMatch[1]
      }

      // 扫描课程
      const lessons = []
      const lessonEntries = fs.readdirSync(phasePath).sort()

      for (const lessonEntry of lessonEntries) {
        const lessonPath = path.join(phasePath, lessonEntry)
        const lessonStat = fs.statSync(lessonPath)
        
        if (!lessonStat.isDirectory()) continue

        const docsDir = path.join(lessonPath, 'docs')
        const codeDir = path.join(lessonPath, 'code')
        
        const lesson = {
          id: lessonEntry,
          name: lessonEntry.replace(/^(\d+)-(.*)$/, (_, num, rest) => {
            const title = rest.replace(/-/g, ' ').replace(/\b\w/g, c => c.toUpperCase())
            return `${num} - ${title}`
          }),
          docs: {},
          code: []
        }

        // 扫描英文文档
        if (fs.existsSync(docsDir)) {
          const docFiles = fs.readdirSync(docsDir)
          for (const doc of docFiles) {
            if (doc.endsWith('.md')) {
              const lang = doc.replace('.md', '')
              lesson.docs[lang] = path.join(docsDir, doc)
            }
          }
        }

        // 扫描中文文档
        const cnLessonPath = path.join(phasesCnDir, phaseEntry, lessonEntry)
        if (fs.existsSync(cnLessonPath)) {
          // 中文版本可能直接在根目录
          const cnDirectDoc = path.join(cnLessonPath, 'zh.md')
          if (fs.existsSync(cnDirectDoc)) {
            lesson.docs['zh'] = cnDirectDoc
          }
          
          // 或者在 docs 子目录
          const cnDocsDir = path.join(cnLessonPath, 'docs')
          if (fs.existsSync(cnDocsDir)) {
            const cnDocFiles = fs.readdirSync(cnDocsDir)
            for (const doc of cnDocFiles) {
              if (doc.endsWith('.md')) {
                const lang = doc.replace('.md', '')
                lesson.docs[lang] = path.join(cnDocsDir, doc)
              }
            }
          }
        }

        // 扫描代码文件
        if (fs.existsSync(codeDir)) {
          const codeFiles = fs.readdirSync(codeDir)
          for (const code of codeFiles) {
            const codePath = path.join(codeDir, code)
            const codeStat = fs.statSync(codePath)
            if (codeStat.isFile() && !code.startsWith('.')) {
              lesson.code.push({
                name: code,
                path: codePath,
                lang: getLanguageFromExt(code)
              })
            }
          }
        }

        // 只添加有文档的课程
        if (Object.keys(lesson.docs).length > 0) {
          lessons.push(lesson)
        }
      }

      if (lessons.length > 0) {
        phases.push({
          id: phaseEntry,
          name: phaseName,
          lessons
        })
      }
    }

    return phases
  } catch (error) {
    console.error('扫描课程失败:', error)
    throw error
  }
})

// 读取文件内容
ipcMain.handle('read-file', async (event, filePath) => {
  try {
    return fs.readFileSync(filePath, 'utf-8')
  } catch (error) {
    console.error('读取文件失败:', error)
    return null
  }
})

// 执行代码
ipcMain.handle('run-code', async (event, { code, lang }) => {
  try {
    return await codeRunner.run(code, lang)
  } catch (error) {
    return {
      success: false,
      output: '',
      error: error.message
    }
  }
})

// 获取语言类型
function getLanguageFromExt (filename) {
  const ext = path.extname(filename).toLowerCase()
  const langMap = {
    '.py': 'python',
    '.js': 'javascript',
    '.ts': 'typescript',
    '.rs': 'rust',
    '.jl': 'julia',
    '.sh': 'bash',
    '.bash': 'bash',
    '.json': 'json',
    '.yaml': 'yaml',
    '.yml': 'yaml',
    '.toml': 'toml',
    '.html': 'html',
    '.css': 'css',
    '.c': 'c',
    '.cpp': 'cpp',
    '.java': 'java',
    '.go': 'go',
    '.rb': 'ruby'
  }
  return langMap[ext] || 'text'
}

// 窗口控制
ipcMain.handle('window-minimize', (event) => {
  BrowserWindow.fromWebContents(event.sender)?.minimize()
})

ipcMain.handle('window-maximize', (event) => {
  const win = BrowserWindow.fromWebContents(event.sender)
  if (win) {
    win.isMaximized() ? win.unmaximize() : win.maximize()
  }
})

ipcMain.handle('window-close', (event) => {
  BrowserWindow.fromWebContents(event.sender)?.close()
})
