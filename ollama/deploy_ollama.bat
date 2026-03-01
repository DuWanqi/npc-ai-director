@echo off
REM NPC AI 导演系统 - Ollama 本地部署脚本
REM Windows 版本

echo ========================================
echo NPC AI 导演系统 - Ollama 部署
echo ========================================
echo.

REM 检查 Ollama 是否已安装
where ollama >nul 2>nul
if %errorlevel% neq 0 (
    echo [错误] 未检测到 Ollama，请先安装 Ollama
    echo 下载地址: https://ollama.ai/download
    pause
    exit /b 1
)

echo [1/3] Ollama 已安装
echo.

REM 检查 GGUF 模型文件是否存在
if not exist "npc_gguf_model\unsloth.Qwen2.5-1.5B-Instruct.gguf" (
    echo [错误] 未找到 GGUF 模型文件
    echo 请确保 npc_gguf_model 目录存在且包含 .gguf 文件
    pause
    exit /b 1
)

echo [2/3] 找到 GGUF 模型文件
echo.

REM 创建 Ollama 模型
echo [3/3] 创建 Ollama 模型...
ollama create npc-director -f Modelfile

if %errorlevel% neq 0 (
    echo [错误] 模型创建失败
    pause
    exit /b 1
)

echo.
echo ========================================
echo 部署成功！
echo ========================================
echo.
echo 使用方法:
echo   启动模型: ollama run npc-director
echo   测试 API:  curl http://localhost:11434/api/generate -d "{\"model\":\"npc-director\",\"prompt\":\"你好\"}"
echo.
pause
