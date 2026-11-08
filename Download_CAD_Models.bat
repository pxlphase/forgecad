@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title ForgeCAD Studio v2.1 — 2025/2026 Local GPU & Hugging Face CAD Model Downloader

echo ============================================================================
echo   ForgeCAD Studio v2.1 — 2025/2026 CAD & Vision Model Weight Downloader
echo   Optimized for NVIDIA RTX 4060 (8GB VRAM) + Server GPUs + Gated HF Models
echo ============================================================================
echo.
echo Select which model weights you want to download to your rig:
echo.
echo   --- [A] Local RTX 4060 (8GB VRAM) Ollama Models (Requires Ollama installed) ---
echo   [1] Pull Qwen3 8B (qwen3:8b - ~5.2 GB VRAM - Newest 2025/2026 Reasoning + Code)
echo   [2] Pull DeepSeek-R1 8B (deepseek-r1:8b - ~4.9 GB VRAM - 3D Spatial Math Reasoning)
echo   [3] Pull Qwen2.5-Coder 7B (qwen2.5-coder:7b - ~4.7 GB VRAM - Fast CadQuery Specialist)
echo   [4] Pull Gemma 3 4B Multimodal (gemma3:4b - ~3.4 GB VRAM - Fast Image + Text)
echo   [5] Pull Llama 3.2 Vision 11B (llama3.2-vision:11b - ~7.2 GB VRAM - Blueprint VLM)
echo   [6] Pull ALL Recommended RTX 4060 Ollama Models (qwen3:8b + qwen2.5-coder:7b + gemma3:4b)
echo.
echo   --- [B] Specialized 2025/2026 Hugging Face CAD Weights (Saved to .\models\) ---
echo   [7] Download Autodesk Zero-To-CAD Qwen3-VL 2B (ADSKAILab/Zero-To-CAD-Qwen3-VL-2B - 2026)
echo   [8] Download CAD-Recode v1.5 (filapro/cad-recode-v1.5 - ICCV 2025 CadQuery Model)
echo   [9] Download CAD-Coder (gudo7208/CAD-Coder - NeurIPS 2025 GRPO Text-to-CadQuery)
echo   [10] Download Custom / Gated Hugging Face Repo (e.g. google/gemma-3-12b-it with HF_TOKEN)
echo.
set /p CHOICE="Enter option number (1-10): "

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
    ollama pull qwen2.5-coder:7b
    ollama pull gemma3:4b
    goto :done
)

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found. Please run Launch_ForgeCAD_Studio.bat first.
    pause
    exit /b 1
)

if "%CHOICE%"=="7" (
    set "HF_REPO=ADSKAILab/Zero-To-CAD-Qwen3-VL-2B"
    goto :dl_hf
)
if "%CHOICE%"=="8" (
    set "HF_REPO=filapro/cad-recode-v1.5"
    goto :dl_hf
)
if "%CHOICE%"=="9" (
    set "HF_REPO=gudo7208/CAD-Coder"
    goto :dl_hf
)
if "%CHOICE%"=="10" (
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
