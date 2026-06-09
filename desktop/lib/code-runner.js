// 代码执行器

const { spawn } = require('child_process')
const path = require('path')
const fs = require('fs')
const os = require('os')

class CodeRunner {
  constructor () {
    this.tempDir = path.join(os.tmpdir(), 'ai-engineering-viewer')
    this.ensureTempDir()
  }

  ensureTempDir () {
    if (!fs.existsSync(this.tempDir)) {
      fs.mkdirSync(this.tempDir, { recursive: true })
    }
  }

  // 运行代码
  async run (code, lang, options = {}) {
    switch (lang) {
      case 'python':
        return this.runPython(code, options)
      case 'javascript':
      case 'js':
        return this.runJavaScript(code, options)
      case 'typescript':
      case 'ts':
        return this.runTypeScript(code, options)
      case 'bash':
      case 'shell':
      case 'sh':
        return this.runShell(code, options)
      case 'rust':
        return this.runRust(code, options)
      default:
        return {
          success: false,
          output: `不支持运行 ${lang} 代码`,
          error: null
        }
    }
  }

  // 运行 Python
  async runPython (code, options = {}) {
    const tempFile = path.join(this.tempDir, `run_${Date.now()}.py`)
    fs.writeFileSync(tempFile, code, 'utf-8')

    return this.execute('python', [tempFile], options)
      .finally(() => this.cleanup(tempFile))
  }

  // 运行 JavaScript
  async runJavaScript (code, options = {}) {
    const tempFile = path.join(this.tempDir, `run_${Date.now()}.js`)
    fs.writeFileSync(tempFile, code, 'utf-8')

    return this.execute('node', [tempFile], options)
      .finally(() => this.cleanup(tempFile))
  }

  // 运行 TypeScript
  async runTypeScript (code, options = {}) {
    const tempFile = path.join(this.tempDir, `run_${Date.now()}.ts`)
    fs.writeFileSync(tempFile, code, 'utf-8')

    return this.execute('npx', ['tsx', tempFile], options)
      .finally(() => this.cleanup(tempFile))
  }

  // 运行 Shell
  async runShell (code, options = {}) {
    const isWindows = process.platform === 'win32'
    const shell = isWindows ? 'powershell' : 'bash'
    const args = isWindows ? ['-Command', code] : ['-c', code]

    return this.execute(shell, args, options)
  }

  // 运行 Rust
  async runRust (code, options = {}) {
    const tempFile = path.join(this.tempDir, `run_${Date.now()}.rs`)
    const tempBin = path.join(this.tempDir, `run_${Date.now()}.exe`)
    fs.writeFileSync(tempFile, code, 'utf-8')

    try {
      const compileResult = await this.execute('rustc', [tempFile, '-o', tempBin], options)
      if (!compileResult.success) {
        return compileResult
      }
      return this.execute(tempBin, [], options)
    } finally {
      this.cleanup(tempFile)
      this.cleanup(tempBin)
    }
  }

  // 执行命令
  execute (command, args, options = {}) {
    return new Promise((resolve) => {
      const timeout = options.timeout || 30000
      let output = ''
      let errorOutput = ''
      let killed = false

      const proc = spawn(command, args, {
        cwd: options.cwd || this.tempDir,
        env: { ...process.env, ...options.env },
        shell: true,
        windowsHide: true
      })

      const timer = setTimeout(() => {
        killed = true
        proc.kill('SIGTERM')
      }, timeout)

      proc.stdout.on('data', (data) => {
        output += data.toString()
      })

      proc.stderr.on('data', (data) => {
        errorOutput += data.toString()
      })

      proc.on('close', (code) => {
        clearTimeout(timer)

        if (killed) {
          resolve({
            success: false,
            output: output,
            error: `执行超时（${timeout / 1000}秒）`,
            exitCode: null
          })
        } else {
          resolve({
            success: code === 0,
            output: output || errorOutput,
            error: code !== 0 ? errorOutput : null,
            exitCode: code
          })
        }
      })

      proc.on('error', (err) => {
        clearTimeout(timer)
        resolve({
          success: false,
          output: output,
          error: err.message,
          exitCode: null
        })
      })
    })
  }

  cleanup (filePath) {
    try {
      if (fs.existsSync(filePath)) {
        fs.unlinkSync(filePath)
      }
    } catch (e) {
      // 忽略清理错误
    }
  }
}

module.exports = new CodeRunner()
