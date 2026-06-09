@echo off
echo ========================================
echo   AI Engineering Viewer 启动脚本
echo ========================================
echo.

:: 检查 node_modules 是否存在
if not exist "node_modules" (
    echo 正在安装依赖...
    call npm install
    echo.
)

echo 启动应用...
call npm start

pause
