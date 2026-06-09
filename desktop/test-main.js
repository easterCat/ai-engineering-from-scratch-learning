console.log('process.type:', process.type);
console.log('defaultApp:', process.defaultApp);
console.log('resourcesPath:', process.resourcesPath);
console.log('mainModule:', process.mainModule?.filename);
console.log('versions.electron:', process.versions.electron);
// Try to directly access Electron's internal module
try {
  const electronModule = process._linkedBinding('electron_common_features');
  console.log('electron binding:', typeof electronModule);
} catch(e) {
  console.log('no electron binding:', e.message);
}
// Check Module._cache for electron
const Module = require('module');
const electronKey = Object.keys(Module._cache).filter(k => k.includes('electron'));
console.log('cached electron modules:', electronKey);
