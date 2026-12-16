# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包設定：產出 dist/StretchGame（Windows：StretchGame.exe 所在資料夾；macOS：StretchGame.app）。

用法（在專案根目錄）：
    pyinstaller --clean --noconfirm packaging/stretch_game.spec
或直接跑 packaging/build_mac.sh / packaging/build_windows.bat。

- onedir：mediapipe / sklearn / xgboost 很大，onefile 每次啟動都要解壓，開很慢。
- 打包後輸出（CSV、影片、settings.json）寫到「文件/StretchGame」（config.USER_DIR）。
- 只帶執行時需要的模型：骨架模型 + ML（rf）+ 混合（xgb）。tools/ 不打包。
- 設 STRETCH_CONSOLE=1 再打包會保留終端機視窗（看錯誤訊息用）。
"""
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).resolve().parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

APP_NAME = "StretchGame"
CONSOLE = os.environ.get("STRETCH_CONSOLE") == "1"


def _model(path):
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"缺少模型檔：{p}（見 docs/OPERATION_GUIDE.md 1.3）")
    return (str(p), "models")


datas = [
    _model(config.MODEL_PATH),
    _model(config.ML_MODEL_PATH),
    _model(config.HYBRID_MODEL_PATH),
    (str(ROOT / "assets" / "fonts"), "assets/fonts"),
]
datas += collect_data_files("mediapipe")
datas += collect_data_files("xgboost")     # VERSION 等資料檔（xgboost 載入時會讀）
binaries = collect_dynamic_libs("mediapipe")
# xgboost 的原生函式庫：pip 版在套件內的 xgboost/lib/，conda 版在環境的 lib/（PyInstaller 找不到）。
# 一律放到 xgboost/lib/，那是 xgboost 執行時會找的位置。
from xgboost.libpath import find_lib_path  # noqa: E402
binaries += [(p, "xgboost/lib") for p in find_lib_path()]

hiddenimports = [
    "classifiers.rule", "classifiers.ml", "classifiers.hybrid",
    "app", "menu_ui", "menu_settings", "review", "replay",
    "joblib",
    "sklearn.ensemble", "sklearn.ensemble._forest", "sklearn.tree", "sklearn.tree._classes",
    "sklearn.linear_model", "sklearn.preprocessing", "sklearn.pipeline",
    "xgboost", "xgboost.sklearn",
]

excludes = [
    "tensorflow", "tensorboard", "keras", "torch", "torchvision", "sktime",
    "matplotlib", "pandas", "IPython", "jupyter", "notebook", "pytest", "tkinter",
]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    console=CONSOLE,
    disable_windowed_traceback=False,
    argv_emulation=False,
    upx=False,
)

coll = COLLECT(exe, a.binaries, a.datas, name=APP_NAME, upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        bundle_identifier="tw.stretchgame.app",
        info_plist={
            "CFBundleDisplayName": "Stretch Game",
            "CFBundleShortVersionString": "1.0.0",
            "NSCameraUsageDescription": "Stretch Game 需要使用鏡頭偵測你的伸展動作。",
            "NSHighResolutionCapable": True,
        },
    )
