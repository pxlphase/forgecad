@echo off
title Create ForgeCAD Desktop Shortcut
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\ForgeCAD Studio.lnk'); $s.TargetPath = '%~dp0Start_ForgeCAD_App.bat'; $s.WorkingDirectory = '%~dp0'; $s.IconLocation = 'shell32.dll,21'; $s.Description = 'Launch ForgeCAD Standalone Studio'; $s.Save()"

echo ============================================================================
echo   Created "ForgeCAD Studio" shortcut on your Windows Desktop!
echo   You can now double-click "ForgeCAD Studio" on your Desktop anytime.
echo ============================================================================
pause
