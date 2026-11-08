@echo off
title ForgeCAD — 10-Part Hidden-Target Benchmark Runner
cd /d "%~dp0"

call .venv\Scripts\activate.bat
echo Running 10-Part Hidden-Target Benchmark Suite...
.venv\Scripts\forgecad.exe benchmark --out-dir .\benchmark_results

echo Opening Benchmark HTML Dashboard...
start "" ".\benchmark_results\benchmark_dashboard.html"
pause
