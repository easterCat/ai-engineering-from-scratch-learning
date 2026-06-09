const { contextBridge, ipcRenderer } = require('electron')

contextBridge.exposeInMainWorld('electronAPI', {
  // 获取项目路径
  getProjectPath: () => ipcRenderer.invoke('get-project-path'),
  
  // 课程扫描
  scanCourses: () => ipcRenderer.invoke('scan-courses'),
  
  // 文件读取
  readFile: (filePath) => ipcRenderer.invoke('read-file', filePath),
  
  // 代码执行
  runCode: (code, lang) => ipcRenderer.invoke('run-code', { code, lang }),
  
  // 窗口控制
  minimize: () => ipcRenderer.invoke('window-minimize'),
  maximize: () => ipcRenderer.invoke('window-maximize'),
  close: () => ipcRenderer.invoke('window-close')
})
