@echo off
REM 打包 Windows 版：產出 dist\StretchGame\StretchGame.exe（在 Windows 上執行）
REM 用法：在專案根目錄、已啟用 Python 環境的命令列執行 packaging\build_windows.bat
cd /d "%~dp0\.."
python -m PyInstaller --version >nul 2>&1 || python -m pip install -r requirements-build.txt
python -m PyInstaller --clean --noconfirm packaging\stretch_game.spec || exit /b 1
echo.
echo 完成：dist\StretchGame\StretchGame.exe（整個 dist\StretchGame 資料夾一起複製給別人）
