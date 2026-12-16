#!/usr/bin/env bash
# 打包 macOS 版：產出 dist/StretchGame.app（在 macOS 上執行）
# 用法：bash packaging/build_mac.sh            （預設用目前的 python）
#       PYTHON=~/miniconda3/envs/stream/bin/python bash packaging/build_mac.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
"$PY" -m PyInstaller --version >/dev/null 2>&1 || "$PY" -m pip install -r requirements-build.txt
"$PY" -m PyInstaller --clean --noconfirm packaging/stretch_game.spec
echo
echo "完成：dist/StretchGame.app"
echo "第一次開啟若被 Gatekeeper 擋下：在 Finder 對 App 按右鍵 → 打開。"
