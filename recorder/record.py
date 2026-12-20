"""Record gameplay: game-window video + raw keyboard/mouse, on one clock.

Usage (Windows, run from the project root):
    python -m recorder.record --window "游戏窗口标题的一部分" --task walk_a_to_b

Hotkeys (global, not written to the data):
    F9   start / stop a segment
    F10  mark the current segment as failed (default: success)
    Ctrl+C in this console to quit

Each segment is written to data/recordings/<task>/<YYYYmmdd_HHMMSS>/:
    video.mp4    constant-rate video of the window's client area
    frames.csv   frame_idx, t_ns, focused, cursor_x, cursor_y  (real capture times)
    input.jsonl  one raw input event per line, t_ns on the same clock as frames.csv
    meta.json    task, success, window, size, fps, codec, user-supplied notes
"""
import argparse
import json
import os
import queue
import threading
import time
from datetime import datetime
from fractions import Fraction

from . import window
from .rawinput import RawInputListener

VK_F9, VK_F10 = 0x78, 0x79
HOTKEYS = {VK_F9, VK_F10}


ENCODERS = (("h264_nvenc", {"preset": "p4", "cq": "23"}),   # was cq 19; training uses <= 896x504, ~40% smaller files
            ("libx264", {"preset": "veryfast", "crf": "18"}))


def _pick_encoder(width, height, fps):
    """First H.264 encoder that really opens on this machine (NVENC if the GPU allows)."""
    import av
    for codec, opts in ENCODERS:
        try:
            ctx = av.CodecContext.create(codec, "w")
            ctx.width, ctx.height, ctx.pix_fmt = width, height, "yuv420p"
            ctx.time_base = Fraction(1, fps)
            ctx.framerate = Fraction(fps, 1)
            ctx.options = dict(opts)
            ctx.open()
            del ctx
            return codec, opts
        except Exception:
            continue
    raise RuntimeError("没有可用的 H.264 编码器（h264_nvenc / libx264）")


class VideoWriter(threading.Thread):
    """Encodes frames on its own thread so capture never waits on the encoder."""

    def __init__(self, path, width, height, fps):
        super().__init__(name="encoder", daemon=True)
        import av
        self.q = queue.Queue(maxsize=fps * 4)
        self.container = av.open(path, "w")
        self.codec, opts = _pick_encoder(width, height, fps)
        s = self.container.add_stream(self.codec, rate=fps)
        s.codec_context.width, s.codec_context.height = width, height
        s.codec_context.pix_fmt = "yuv420p"
        s.time_base = Fraction(1, fps)
        s.codec_context.options = dict(opts)
        self.stream = s
        self.dropped = 0

    def put(self, idx, arr):
        try:
            self.q.put_nowait((idx, arr))
        except queue.Full:
            self.dropped += 1

    def close(self):
        self.q.put(None)
        self.join()
        for p in self.stream.encode():
            self.container.mux(p)
        self.container.close()

    def run(self):
        import av
        while True:
            item = self.q.get()
            if item is None:
                return
            idx, arr = item
            f = av.VideoFrame.from_ndarray(arr, format="rgb24")
            f.pts = idx
            for p in self.stream.encode(f):
                self.container.mux(p)


class GpuCapture:
    """Window capture + encode entirely on the GPU: ffmpeg ddagrab (D3D11 desktop duplication) hands D3D11
    textures straight to h264_nvenc, which also does the RGB->YUV conversion. Frames never come to system
    memory (the dxcam path read every 2560x1600 frame back, converted colours twice on the CPU and uploaded
    it again: ~25 ms CPU per frame at 30 fps). Same container/codec/options/size/fps; no cursor drawn."""

    def __init__(self, path, rect, fps, output_idx=0):
        import av
        import av.filter
        l, t, r, b = rect
        w, h = r - l, b - t
        self.graph = av.filter.Graph()
        src = self.graph.add("ddagrab", f"output_idx={output_idx}:framerate={fps}:draw_mouse=0:"
                                        f"video_size={w}x{h}:offset_x={l}:offset_y={t}")
        self.sink = self.graph.add("buffersink")
        src.link_to(self.sink)
        self.graph.configure()
        self.container = av.open(path, "w")
        self.codec = "h264_nvenc"
        s = self.container.add_stream(self.codec, rate=fps)
        s.codec_context.width, s.codec_context.height = w, h
        s.codec_context.pix_fmt = "d3d11"
        s.time_base = Fraction(1, fps)
        self.tb = Fraction(1, fps)
        s.codec_context.options = dict(ENCODERS[0][1])
        self.stream = s
        self.dropped = 0
        self._busy = (BlockingIOError, getattr(av.error, "BlockingIOError", BlockingIOError))

    def grab_encode(self, idx):
        """Wait for the next captured frame (ddagrab paces to fps, duplicating unchanged frames) and encode it."""
        while True:
            try:
                f = self.sink.pull()
                break
            except self._busy:
                time.sleep(0.002)
        t_ns = time.perf_counter_ns()          # same moment as the dxcam path: right after the frame arrives
        f.pts = idx
        f.time_base = self.tb                  # ddagrab frames carry their own time base -> pts all 0 without this
        for p in self.stream.encode(f):
            self.container.mux(p)
        return t_ns

    def close(self):
        for p in self.stream.encode():
            self.container.mux(p)
        self.container.close()
        # free the ddagrab graph now: it holds the desktop duplication, and a second one in the same
        # process fails (the 2nd segment of a session used to fall back to dxcam)
        import gc
        self.sink = self.graph = self.stream = self.container = None
        gc.collect()


class Segment:
    def __init__(self, args, hwnd, title, rect, gpu=False):
        self.started = datetime.now()
        self.dir = os.path.join(args.out, args.task, self.started.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.dir, exist_ok=True)
        l, t, r, b = rect
        self.w, self.h = (r - l) & ~1, (b - t) & ~1  # H.264 needs even sizes
        self.rect = (l, t, l + self.w, t + self.h)
        if gpu:
            self.writer = GpuCapture(os.path.join(self.dir, "video.mp4"), self.rect, args.fps)
        else:
            self.writer = VideoWriter(os.path.join(self.dir, "video.mp4"), self.w, self.h, args.fps)
            self.writer.start()
        self.gpu = gpu
        self.frames = open(os.path.join(self.dir, "frames.csv"), "w", encoding="utf-8")
        self.frames.write("frame_idx,t_ns,focused,cursor_x,cursor_y\n")
        self.inputs = open(os.path.join(self.dir, "input.jsonl"), "w", encoding="utf-8")
        self.lock = threading.Lock()
        self.idx = 0
        self.success = True
        self.meta = {
            "task": args.task, "window_title": title, "client_rect": self.rect,
            "width": self.w, "height": self.h, "fps": args.fps,
            "codec": self.writer.codec, "capture": "ddagrab_gpu" if gpu else "dxcam", "clock": "time.perf_counter_ns",
            "game_version": args.game_version, "quality": args.quality,
            "mouse_sensitivity": args.mouse_sensitivity, "notes": args.notes,
            "started_at": self.started.isoformat(timespec="seconds"),
        }

    def add_frame(self, t_ns, arr, focused, cursor):
        if not self.gpu:
            self.writer.put(self.idx, arr)
        self.frames.write(f"{self.idx},{t_ns},{int(focused)},{cursor[0]},{cursor[1]}\n")
        self.idx += 1

    def add_event(self, ev):
        with self.lock:
            self.inputs.write(json.dumps(ev, separators=(",", ":")) + "\n")

    def close(self):
        self.writer.close()
        self.frames.close()
        with self.lock:
            self.inputs.close()
        self.meta.update(success=self.success, frames=self.idx,
                         encoder_dropped=self.writer.dropped,
                         duration_s=round((datetime.now() - self.started).total_seconds(), 2))
        with open(os.path.join(self.dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)
        return self.dir


def main():
    ap = argparse.ArgumentParser(description="录制游戏画面 + 键鼠输入")
    ap.add_argument("--window", help="游戏窗口标题的一部分")
    ap.add_argument("--task", default="untitled", help="任务名，用于分目录")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default=os.path.join("data", "recordings"))
    ap.add_argument("--game-version", default="")
    ap.add_argument("--quality", default="", help="画质档位，记入 meta")
    ap.add_argument("--mouse-sensitivity", default="", help="游戏内鼠标灵敏度，记入 meta")
    ap.add_argument("--notes", default="")
    ap.add_argument("--list-windows", action="store_true")
    ap.add_argument("--capture", choices=["gpu", "dxcam"], default="gpu",
                    help="gpu = 显卡截屏直接送显卡编码（画面不经过内存，默认）；dxcam = 旧路径")
    args = ap.parse_args()

    if args.list_windows:
        for _, t in window.list_windows():
            print(t)
        return
    if not args.window:
        ap.error("需要 --window")

    hwnd, title = window.find_window(args.window)
    print(f"窗口：{title}")
    if window.window_is_elevated(hwnd) and not window.is_self_admin():
        raise SystemExit("游戏以管理员权限运行，录制器也必须以管理员权限运行，"
                         "否则 Windows 不会把游戏里的按键（包括 F9）交给录制器。"
                         "请在管理员终端里重新运行。")

    state = {"seg": None, "toggle": False}
    state_lock = threading.Lock()

    def on_event(ev):
        if ev["type"] == "key" and ev["vk"] in HOTKEYS:
            if ev["down"]:
                if ev["vk"] == VK_F9:
                    state["toggle"] = True
                elif ev["vk"] == VK_F10:
                    with state_lock:
                        if state["seg"]:
                            state["seg"].success = False
                            state["seg"].add_event({"t": ev["t"], "type": "mark", "key": "F10"})   # keep WHEN (input.jsonl)
                            print("  已标记为失败")
            return
        with state_lock:
            seg = state["seg"]
        if seg:
            seg.add_event(ev)

    listener = RawInputListener(on_event)
    listener.start()
    camera = None

    def get_camera():
        nonlocal camera
        if camera is None:
            import dxcam
            camera = dxcam.create(output_color="RGB")
        return camera

    import ctypes
    scr_w, scr_h = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    use_gpu = args.capture == "gpu"
    print(f"截屏：{'显卡直通（ddagrab → NVENC）' if use_gpu else 'dxcam（CPU）'}")
    print("按 F9 开始/停止一段录制，F10 标记失败，Ctrl+C 退出。")

    try:
        while True:
            if not state["toggle"]:
                time.sleep(0.01)
                continue
            state["toggle"] = False
            l, t, r, b = window.client_rect(hwnd)
            sw, sh = (scr_w, scr_h) if use_gpu else (get_camera().width, get_camera().height)
            if l < 0 or t < 0 or r > sw or b > sh:
                print(f"窗口客户区 {(l, t, r, b)} 不完全在主显示器 {sw}x{sh} 内，"
                      "请把游戏窗口移到主显示器并完整露出。")
                continue
            seg = None
            if use_gpu:
                try:
                    seg = Segment(args, hwnd, title, (l, t, r, b), gpu=True)
                except Exception as e:
                    print(f"显卡直通截屏启动失败（{e!r}），本段改用 dxcam")
                    seg = None
            if seg is None:
                seg = Segment(args, hwnd, title, (l, t, r, b))
                get_camera().start(region=seg.rect, target_fps=args.fps, video_mode=True)
            with state_lock:
                state["seg"] = seg
            print(f"● 录制中 {seg.w}x{seg.h} @ {args.fps}fps → {seg.dir}")
            while not state["toggle"]:
                if seg.gpu:
                    t = seg.writer.grab_encode(seg.idx); arr = None
                else:
                    arr = camera.get_latest_frame()
                    t = time.perf_counter_ns()
                seg.add_frame(t, arr, window.foreground() == hwnd, window.cursor_pos())
            state["toggle"] = False
            with state_lock:
                state["seg"] = None
            if not seg.gpu:
                camera.stop()
            out = seg.close()
            print(f"■ 已保存 {seg.idx} 帧，{'成功' if seg.success else '失败'}，编码丢帧 {seg.writer.dropped} → {out}")
    except KeyboardInterrupt:
        pass
    finally:
        with state_lock:
            seg = state["seg"]
            state["seg"] = None
        if seg:
            if not seg.gpu:
                camera.stop()
            print(f"■ 已保存 → {seg.close()}")
        listener.stop()


if __name__ == "__main__":
    main()
