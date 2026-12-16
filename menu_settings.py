"""選單設定：玩家代號、分類器、記錄 / 錄影 / 鏡像 / 略過取景檢查。

存成 config.SETTINGS_PATH（JSON），下次開啟選單沿用。
to_args() 把設定轉成和 `python main.py --mode ...` 相同欄位的 argparse.Namespace，
cli_command() 產生對應的終端機指令（顯示在選單底部）。
"""
import json
from argparse import Namespace
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import config

CLASSIFIERS = ("rule", "ml", "hybrid")
NAME_SLOTS = 4
NAME_CHARSET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def clean_player(name: str) -> str:
    """只留英數字、轉大寫、最多 NAME_SLOTS 個字（OpenCV 視窗無法輸入中文）。"""
    return "".join(c for c in str(name).upper() if c.isascii() and c.isalnum())[:NAME_SLOTS]


@dataclass
class Settings:
    player: str = ""
    classifier: str = config.CLASSIFIER
    log: bool = True              # 記錄成績（排行與回顧需要）
    save_video: bool = True       # 錄影（可在回顧重播；需開啟記錄）
    mirror: bool = config.MIRROR_DISPLAY
    skip_framing: bool = False

    def normalized(self) -> "Settings":
        s = Settings(**asdict(self))
        s.player = clean_player(s.player)
        if s.classifier not in CLASSIFIERS:
            s.classifier = config.CLASSIFIER
        s.save_video = bool(s.save_video and s.log)
        return s

    # ------------------------------------------------------------------ #
    def to_args(self, mode: str) -> Namespace:
        """和 main.parse_args() 同欄位；embedded=True 表示從選單啟動（結束後回選單）。"""
        s = self.normalized()
        return Namespace(
            mode=mode, video=None, log=s.log, player=s.player,
            skip_framing_check=s.skip_framing, save_video=s.save_video,
            classifier=s.classifier, model=None, mirror=s.mirror, embedded=True,
        )

    def cli_command(self, mode: str) -> str:
        s = self.normalized()
        parts = ["python main.py", f"--mode {mode}"]
        if mode in ("classify", "game") and s.classifier != config.CLASSIFIER:
            parts.append(f"--classifier {s.classifier}")
        if mode == "game" and s.player:
            parts.append(f"--player {s.player}")
        if s.log:
            parts.append("--log")
        if mode == "game" and s.save_video:
            parts.append("--save-video")
        if mode in ("classify", "game") and s.skip_framing:
            parts.append("--skip-framing-check")
        if s.mirror != config.MIRROR_DISPLAY:
            parts.append("--no-mirror" if not s.mirror else "")
        return " ".join(p for p in parts if p)


def load(path: Path | None = None) -> Settings:
    path = Path(path or config.SETTINGS_PATH)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Settings()
    names = {f.name for f in fields(Settings)}
    return Settings(**{k: v for k, v in data.items() if k in names}).normalized()


def save(settings: Settings, path: Path | None = None) -> None:
    path = Path(path or config.SETTINGS_PATH)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(settings.normalized()), ensure_ascii=False, indent=2),
                        encoding="utf-8")
    except OSError as e:
        print(f"[menu] 設定存檔失敗：{e}")
