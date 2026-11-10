@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title ForgeCAD Studio — 2025/2026 Local GPU (8GB RTX 4060 & 16-24GB Server) CAD & 3D Model Downloader

echo ============================================================================
echo   ForgeCAD Studio — 2025/2026 CAD, Multi-View, Pixal3D & SegviGen Downloader
echo   Supports 16-24GB+ Hackathon GPUs + 8GB RTX 4060 + Gated HF Models
echo ============================================================================
echo.
echo Select which model weights you want to download to your rig:
echo.
echo   --- [A] Local Ollama Models (Requires Ollama installed) ---
echo   [1] Pull Qwen3 8B (qwen3:8b - ~5.2 GB VRAM - Newest 2025/2026 Reasoning + Code)
echo   [2] Pull DeepSeek-R1 8B (deepseek-r1:8b - ~4.9 GB VRAM - 3D Spatial Math Reasoning)
echo   [3] Pull Qwen2.5-Coder 7B (qwen2.5-coder:7b - ~4.7 GB VRAM - Fast CadQuery Specialist)
echo   [4] Pull Gemma 3 4B Multimodal (gemma3:4b - ~3.4 GB VRAM - Fast Image + Text)
echo   [5] Pull Llama 3.2 Vision 11B (llama3.2-vision:11b - ~6.5 GB VRAM - Blueprint VLM)
echo   [6] Pull ALL Recommended Ollama Models (qwen3:8b + deepseek-r1:8b + qwen2.5-coder:7b)
echo.
echo   --- [B] v3.0 6-Stage Pipeline Models (4-View -> Pixal3D -> SegviGen -> CAD-Recode) ---
echo   [7] Download Tencent Pixal3D (TencentARC/Pixal3D - SIGGRAPH 2026 4-View to 3D)
echo   [8] Download SegviGen (fenghora/SegviGen - SIGGRAPH 2026 3D Part Segmentation)
echo   [9] Download MV-Adapter (huanngzh/mv-adapter - ICCV 2025 Prompt/Image to 4-View)
echo   [10] Download Tencent Hunyuan3D-2mv (tencent/Hunyuan3D-2mv - Multi-View 3D DiT)
echo   [11] Download CAD-Recode v1.5 (filapro/cad-recode-v1.5 - PointCloud to CadQuery)
echo   [12] Download Autodesk Zero-To-CAD Qwen3-VL 2B (ADSKAILab/Zero-To-CAD-Qwen3-VL-2B)
echo   [13] Download CAD-Coder (gudo7208/CAD-Coder - NeurIPS 2025 GRPO Text-to-CadQuery)
echo   [14] Download Custom / Gated Hugging Face Repo (e.g. google/gemma-3-12b-it with HF_TOKEN)
echo.
set /p CHOICE="Enter option number (1-14): "

if "%CHOICE%"=="1" (
    ollama pull qwen3:8b
    goto :done
)
if "%CHOICE%"=="2" (
    ollama pull deepseek-r1:8b
    goto :done
)
if "%CHOICE%"=="3" (
    ollama pull qwen2.5-coder:7b
    goto :done
)
if "%CHOICE%"=="4" (
    ollama pull gemma3:4b
    goto :done
)
if "%CHOICE%"=="5" (
    ollama pull llama3.2-vision:11b
    goto :done
)
if "%CHOICE%"=="6" (
    ollama pull qwen3:8b
    ollama pull deepseek-r1:8b
    ollama pull qwen2.5-coder:7b
    goto :done
)

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found. Please run Launch_ForgeCAD_Studio.bat first.
    pause
    exit /b 1
)

if "%CHOICE%"=="7" (
    set "HF_REPO=TencentARC/Pixal3D"
    goto :dl_hf
)
if "%CHOICE%"=="8" (
    set "HF_REPO=fenghora/SegviGen"
    goto :dl_hf
)
if "%CHOICE%"=="9" (
    set "HF_REPO=huanngzh/mv-adapter"
    goto :dl_hf
)
if "%CHOICE%"=="10" (
    set "HF_REPO=tencent/Hunyuan3D-2mv"
    goto :dl_hf
)
if "%CHOICE%"=="11" (
    set "HF_REPO=filapro/cad-recode-v1.5"
    goto :dl_hf
)
if "%CHOICE%"=="12" (
    set "HF_REPO=ADSKAILab/Zero-To-CAD-Qwen3-VL-2B"
    goto :dl_hf
)
if "%CHOICE%"=="13" (
    set "HF_REPO=gudo7208/CAD-Coder"
    goto :dl_hf
)
if "%CHOICE%"=="14" (
    set /p HF_REPO="Enter Hugging Face Repo ID (e.g. google/gemma-3-12b-it): "
    set /p USER_HF_TOKEN="Enter your HF_TOKEN (hf_... from huggingface.co/settings/tokens): "
    goto :dl_hf
)

:dl_hf
echo.
echo Downloading Hugging Face repository: %HF_REPO% into .\models\ ...
".venv\Scripts\python.exe" -c "from forgecad.agent.free_llm_providers import FreeAndLocalLLMManager; m = FreeAndLocalLLMManager(); res = m.download_cad_model_weights('huggingface', '%HF_REPO%', hf_token='%USER_HF_TOKEN%' or None, models_dir='models'); print(res.get('message') or res.get('error'))"

:done
echo.
echo ============================================================================
echo   Finished! You can now select your downloaded model inside ForgeCAD Studio.
echo ============================================================================
pause
