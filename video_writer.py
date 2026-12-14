"""依實際時間戳寫影片（錄製工具與遊戲共用）。"""


class TimedVideoWriter:
    """依實際時間戳寫影片：固定 fps，影格之間的空檔重複上一張補滿，影片時間＝真實時間。

    舊做法用校正時的實測 FPS、一幀寫一張：錄製途中相機降幀（光線變暗時常見）影片就會變快
    （S4：校正時 15.3 FPS、錄製中約 9 FPS → 播放快約 1.6 倍，抽查時間對不上真實時間）。
    fps 要不低於相機 FPS，否則來得太密的影格會往後排、影片略慢（影格不會丟）。
    write() 回傳該影格在影片中的幀編號（frames.csv 的 video_frame）。
    """

    def __init__(self, writer, fps: float):
        self.writer, self.fps = writer, float(fps)
        self.t0: int | None = None
        self.n = 0              # 已寫入的幀數
        self.prev = None

    def write(self, frame, ts_ms: int) -> int:
        if self.t0 is None:
            self.t0 = ts_ms
        start = max(self.n, int(round((ts_ms - self.t0) * self.fps / 1000)))
        while self.n < start:               # 上一張一直顯示到這一張的時間點
            self.writer.write(self.prev)
            self.n += 1
        self.writer.write(frame)
        self.prev = frame
        self.n += 1
        return self.n - 1

    def release(self):
        self.writer.release()
