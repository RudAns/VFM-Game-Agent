"""Local control panel: start/stop the recorder, auto_fish and agent.play from a browser page.

    .venv\\Scripts\\python tools\\panel\\server.py [--port 8790] [--dev] [--no-browser]

Listens on 127.0.0.1 only. Every start spawns a fresh child process (so code/model changes are
picked up — "hot reload" = stop + start), in its own process group and hidden console, cwd = project root, with
stdout+stderr captured to a ring buffer and to logs\\panel_<name>_<ts>.log.
Stop = Ctrl+Break (graceful: auto_fish/play release keys, recorder saves its segment), then
`taskkill /T /F` on whatever is left of the process tree, then a check that nvidia-smi no longer
lists any of those pids. Closing the panel (Ctrl+C, closing its console window, the "关闭面板"
button, or interpreter exit) stops every child the same way.
Stdlib only.
"""
import argparse
import atexit
import collections
import ctypes
import glob
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from ctypes import wintypes
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOGS = os.path.join(ROOT, "logs")
VENV_PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
PY = VENV_PY if os.path.exists(VENV_PY) else sys.executable
RUNNER = os.path.join(HERE, "run_module.py")
EVAL = os.path.join(ROOT, "tools", "eval_autofish.py")
NO_WINDOW = 0x08000000   # CREATE_NO_WINDOW for helper tools (nvidia-smi, taskkill, eval)

AUTOFISH_MODELS = ["policy_fish_hybrid_g8.pt", "fish_head_dino.pt", "aim_head_dino.pt",
                   "patrol_head_dino.pt", "catch_judge.pt"]
ROD_MODEL = os.path.join("models", "bite_rod.pt")
RECORDER_CAPTURE = "gpu"     # gpu = 显卡截屏直通编码（2026-12-18）；退回旧路径改成 "dxcam"
LINE_MODEL = os.path.join("models", "line_head_col13.pt")   # col13 = col12 + 实跑拉高视角红线（2026-12-18）；退回: line_head_col12.pt

# name -> static config
TARGETS = {
    "recorder": dict(label="录制器", module="recorder.record", code=["recorder/*.py"],
                     log_glob=None, grace=10.0),
    "auto_fish": dict(label="auto_fish 自动钓鱼", module="agent.auto_fish", code=["agent/*.py"],
                      log_glob="logs/autofish_*.jsonl", grace=4.0),
    "play": dict(label="端到端策略 agent.play", module="agent.play", code=["agent/*.py"],
                 log_glob="logs/play_*.jsonl", grace=4.0, dev=True),   # 端到端路线已搁置，面板默认不显示
    "fake": dict(label="测试用假目标（dev）", module="tools.panel.fake_target",
                 code=["tools/panel/fake_target.py"], log_glob="logs/panelfake_*.jsonl", grace=4.0, dev=True),
}

DEV = False


def now():
    return time.time()


def fmt_ts(t):
    return datetime.fromtimestamp(t).strftime("%H:%M:%S") if t else ""


# --------------------------------------------------------------------------- Windows process helpers

class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
_k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
_k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
_k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
_k32.CloseHandle.argtypes = [wintypes.HANDLE]


def process_table():
    """{pid: (ppid, exe_name)} for every process on the machine."""
    snap = _k32.CreateToolhelp32Snapshot(0x2, 0)   # TH32CS_SNAPPROCESS
    out = {}
    if not snap or snap == wintypes.HANDLE(-1).value:
        return out
    try:
        e = PROCESSENTRY32W()
        e.dwSize = ctypes.sizeof(e)
        ok = _k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            out[e.th32ProcessID] = (e.th32ParentProcessID, e.szExeFile)
            ok = _k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        _k32.CloseHandle(snap)
    return out


def tree_of(pid, table=None):
    """{pid: exe_name} for pid and all its descendants."""
    table = table if table is not None else process_table()
    if pid not in table:
        return {}
    kids = collections.defaultdict(list)
    for p, (pp, _) in table.items():
        if p != pp:
            kids[pp].append(p)
    out, todo = {}, [pid]
    while todo:
        p = todo.pop()
        if p in out or p not in table:
            continue
        out[p] = table[p][1]
        todo.extend(kids.get(p, []))
    return out


def taskkill(pid, tree=True):
    cmd = ["taskkill", "/PID", str(pid), "/F"] + (["/T"] if tree else [])
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=15, creationflags=NO_WINDOW)
        return r.returncode == 0
    except Exception:
        return False


def send_break(pid):
    """Ctrl+Break to the child's process group. Children live in their own hidden console
    (CREATE_NO_WINDOW), so a detached helper attaches to it and raises the event there."""
    try:
        r = subprocess.run([PY, "-I", "-S", os.path.join(HERE, "send_break.py"), str(pid)],
                           capture_output=True, timeout=10, creationflags=0x00000008)   # DETACHED_PROCESS
        return r.returncode == 0
    except Exception:
        return False


def is_admin():
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


# --------------------------------------------------------------------------- GPU

class GPU:
    def __init__(self):
        self.lock = threading.Lock()
        self.used = self.total = None
        self.apps = []          # [(pid, used_mb or None)]
        self.err = ""
        self.t = 0.0

    @staticmethod
    def _smi(args):
        r = subprocess.run(["nvidia-smi"] + args, capture_output=True, timeout=10, creationflags=NO_WINDOW)
        return r.stdout.decode("utf-8", "replace")

    def query_apps(self):
        apps = []
        for line in self._smi(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                mem = int(parts[1]) if parts[1].isdigit() else None
                apps.append((int(parts[0]), mem))
        return apps

    def refresh(self):
        try:
            out = self._smi(["--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"])
            first = out.strip().splitlines()[0]
            used, total = [int(float(x)) for x in first.split(",")[:2]]
            apps = self.query_apps()
            with self.lock:
                self.used, self.total, self.apps, self.err, self.t = used, total, apps, "", now()
        except Exception as e:  # no nvidia-smi / driver hiccup
            with self.lock:
                self.err, self.t = f"nvidia-smi 失败: {e}", now()

    def loop(self):
        while True:
            self.refresh()
            time.sleep(2.0)

    def snapshot(self):
        with self.lock:
            return dict(used=self.used, total=self.total, apps=list(self.apps), err=self.err, t=self.t)


gpu = GPU()


# --------------------------------------------------------------------------- step log + eval

class StepLog:
    """Incrementally tails the newest jsonl step log written by the current run."""

    def __init__(self, pattern, since):
        self.pattern, self.since = pattern, since
        self.path, self.off, self.partial = None, 0, b""
        self.steps = 0
        self._reset_stats()
        self.ts = collections.deque(maxlen=51)
        self.ms = collections.deque(maxlen=50)
        self.last_mode = None

    def _reset_stats(self):
        self.casts = self.catches = 0
        self.has_counts = False
        self.active_s = 0.0
        self.escapes = self.rapids = self.dialogs = 0
        self.mode_s = collections.Counter()
        self.cast_list = []          # [cast_no, t_start, caught]
        self.prev_t = None
        self.prev_rapid = False
        self.first_t = None

    def _row(self, r):
        t = r["t"]
        mode = r.get("mode")
        if self.first_t is None:
            self.first_t = t
        if self.prev_t is not None and 0 < t - self.prev_t < 2.0:   # gaps >= 2 s = paused (F8)
            self.active_s += t - self.prev_t
            self.mode_s[self.last_mode or mode] += t - self.prev_t
        self.prev_t = t
        if mode == "escape" and self.last_mode != "escape":
            self.escapes += 1
        rap = bool(r.get("rapid"))
        if rap and not self.prev_rapid:
            self.rapids += 1
        self.prev_rapid = rap
        if "casts" in r:
            self.has_counts = True
            c, k = int(r["casts"]), int(r["catches"])
            while self.casts < c:
                self.casts += 1
                self.cast_list.append([self.casts, t, False])
            if k > self.catches and self.cast_list:
                self.cast_list[-1][2] = True
            self.catches = k

    def _find(self):
        cands = []
        for p in glob.glob(os.path.join(ROOT, self.pattern)):
            try:
                m = os.path.getmtime(p)
            except OSError:
                continue
            if m >= self.since - 2:
                cands.append((m, p))
        return max(cands)[1] if cands else None

    def update(self):
        if not self.pattern:
            return
        newest = self._find()
        if newest and newest != self.path:
            self.path, self.off, self.partial = newest, 0, b""
            self.steps, self.last_mode = 0, None
            self.ts.clear(); self.ms.clear()
            self._reset_stats()
        if not self.path:
            return
        try:
            with open(self.path, "rb") as f:
                f.seek(self.off)
                data = f.read()
                self.off = f.tell()
        except OSError:
            return
        data = self.partial + data
        lines = data.split(b"\n")
        self.partial = lines.pop()
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("ev") == "dialog":
                self.dialogs += 1
            if "ev" in r or "t" not in r:
                continue
            self.steps += 1
            self._row(r)
            self.ts.append(r["t"])
            if "ms_step" in r:
                self.ms.append(r["ms_step"])
            self.last_mode = r.get("mode", self.last_mode)

    def stats(self):
        d = dict(path=os.path.relpath(self.path, ROOT) if self.path else None, steps=self.steps,
                 mode=self.last_mode, ms_between=None, ms_step=None, last_step_age=None)
        if len(self.ts) >= 2:
            gaps = sorted(1000 * (b - a) for a, b in zip(list(self.ts)[:-1], list(self.ts)[1:]))
            d["ms_between"] = round(gaps[len(gaps) // 2])
        if self.ms:
            s = sorted(self.ms)
            d["ms_step"] = round(s[len(s) // 2])
        if self.ts:
            d["last_step_age"] = round(now() - self.ts[-1], 1)
        a = self.active_s
        d.update(casts=self.casts if self.has_counts else None, catches=self.catches if self.has_counts else None,
                 active_s=round(a), escapes=self.escapes, rapids=self.rapids, dialogs=self.dialogs,
                 per10=round(self.catches / a * 600, 1) if self.has_counts and a > 60 else None,
                 rate=round(100 * self.catches / self.casts) if self.has_counts and self.casts else None,
                 modes={k: round(v) for k, v in self.mode_s.items()},
                 recent=[[n, round(t - (self.first_t or t)), c] for n, t, c in self.cast_list[-12:]])
        return d


_hist_cache = {}


def run_history(limit=8):
    """Summaries of the newest auto_fish step logs (only logs that carry casts/catches counts)."""
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "logs", "autofish_*.jsonl")), key=os.path.getmtime, reverse=True)[:limit * 3]:
        try:
            mt = os.path.getmtime(p)
        except OSError:
            continue
        hit = _hist_cache.get(p)
        if not hit or hit[0] != mt:
            sl = StepLog(None, 0)
            try:
                with open(p, "rb") as f:
                    for ln in f:
                        try:
                            r = json.loads(ln)
                        except ValueError:
                            continue
                        if "ev" in r or "t" not in r:
                            continue
                        sl._row(r); sl.last_mode = r.get("mode", sl.last_mode)
            except OSError:
                continue
            hit = (mt, dict(name=os.path.basename(p)[9:24], active_s=round(sl.active_s), casts=sl.casts,
                            catches=sl.catches, has=sl.has_counts, escapes=sl.escapes,
                            per10=round(sl.catches / sl.active_s * 600, 1) if sl.active_s > 60 else None))
            _hist_cache[p] = hit
        if hit[1]["has"] and hit[1]["active_s"] > 60:
            out.append(hit[1])
        if len(out) >= limit:
            break
    return out


def recorder_state(c):
    """Is the recorder process currently writing a segment (F9)? Parsed from its console output."""
    if not c or not c.running():
        return dict(recording=False, segments=0, since=None)
    rec, segs, since = False, 0, None
    for ln in c.tail(400):
        if "● 录制中" in ln:
            rec = True
        elif "■ 已保存" in ln:
            rec = False; segs += 1
    return dict(recording=rec, segments=segs)


class EvalCache:
    """Runs tools/eval_autofish.py on a log at most every 10 s (only if the log changed)."""
    MIN_INTERVAL = 10.0

    def __init__(self):
        self.lock = threading.Lock()
        self.path = None
        self.t = 0.0
        self.mtime = None
        self.running = False
        self.result = None   # dict(text, casts, catches, t, path)
        self.runs = 0        # how many times eval actually ran (for tests)

    def maybe_run(self, path):
        if not path:
            return
        try:
            mt = os.path.getmtime(path)
        except OSError:
            return
        with self.lock:
            if self.running:
                return
            if path == self.path and (now() - self.t < self.MIN_INTERVAL or mt == self.mtime):
                return
            self.running, self.path, self.t, self.mtime = True, path, now(), mt
        threading.Thread(target=self._run, args=(path,), daemon=True).start()

    def _run(self, path):
        res = None
        try:
            env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
            r = subprocess.run([PY, EVAL, path], cwd=ROOT, capture_output=True, timeout=60,
                               env=env, creationflags=NO_WINDOW)
            text = r.stdout.decode("utf-8", "replace").replace("\r", "").rstrip()
            err = r.stderr.decode("utf-8", "replace").strip()
            casts = catches = None
            base = os.path.basename(path)
            for line in text.splitlines():
                if line.startswith(base):
                    tok = line[len(base):].split()
                    # autofish row: dur found casts aborted bites catches ...; play row: dur - casts ...
                    try:
                        casts = int(tok[2])
                        if tok[1] != "-":
                            catches = int(tok[5])
                    except (IndexError, ValueError):
                        pass
            res = dict(text=text or err[-800:], casts=casts, catches=catches, t=now(), path=path)
        except Exception as e:
            res = dict(text=f"eval 失败: {e}", casts=None, catches=None, t=now(), path=path)
        with self.lock:
            self.result, self.running = res, False
            self.runs += 1

    def get(self):
        with self.lock:
            r = dict(self.result) if self.result else None
            if r:
                r["age"] = round(now() - r["t"], 1)
                r["path"] = os.path.relpath(r["path"], ROOT)
                r["runs"] = self.runs
            return r


# --------------------------------------------------------------------------- child processes

class Child:
    def __init__(self, name, cmd, models, params):
        self.name, self.cmd, self.models, self.params = name, cmd, models, params
        cfg = TARGETS[name]
        self.lines = collections.deque(maxlen=500)
        self.lines_lock = threading.Lock()
        os.makedirs(LOGS, exist_ok=True)
        self.start_time = now()
        self.logpath = os.path.join(LOGS, f"panel_{name}_{datetime.now():%Y%m%d_%H%M%S}.log")
        self.logf = open(self.logpath, "ab")
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        self.logf.write(("$ " + subprocess.list2cmdline(cmd) + "\n").encode("utf-8"))
        self.popen = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | NO_WINDOW)
        self.pid = self.popen.pid
        self.exit_code = None
        self.end_time = None
        self.stopping = False
        self.stop_msg = ""
        self.steplog = StepLog(cfg["log_glob"], self.start_time)
        self.evalc = EvalCache()
        self.known_tree = {self.pid: "python.exe"}
        self.phase, self.ready_time = "启动 Python", None
        threading.Thread(target=self._reader, daemon=True).start()

    def _add(self, text):
        with self.lines_lock:
            self.lines.append(text)
        # start-up progress parsed from the console (auto_fish loads DINOv2 then V-JEPA 2, then the game window)
        if self.ready_time is None:
            if "/223" in text:
                self.phase = "加载 DINOv2"
            elif "/587" in text:
                self.phase = "加载 V-JEPA 2"
            elif text.startswith("窗口："):
                self.phase = "连接游戏窗口"
            elif text.startswith("预处理："):
                self.phase = "准备显卡"
            if "已就绪" in text and "F8" in text or "按 F9 开始" in text:
                self.ready_time = now()
                load_times_set(self.name, round(self.ready_time - self.start_time, 1))

    def _reader(self):
        buf = b""
        out = self.popen.stdout
        while True:
            try:
                chunk = out.read1(4096)
            except (OSError, ValueError):
                break
            if not chunk:
                break
            try:
                self.logf.write(chunk); self.logf.flush()
            except (OSError, ValueError):
                pass
            buf += chunk
            parts = re.split(rb"\r\n|\n|\r", buf)
            buf = parts.pop()
            for p in parts:
                if p.strip():
                    self._add(p.decode("utf-8", "replace"))
        if buf.strip():
            self._add(buf.decode("utf-8", "replace"))
        code = self.popen.wait()
        self.exit_code, self.end_time = code, now()
        self._add(f"[panel] 进程已退出，退出码 {code}")
        try:
            self.logf.write(f"\n[panel] exit code {code}\n".encode("utf-8")); self.logf.close()
        except (OSError, ValueError):
            pass

    def running(self):
        return self.popen.poll() is None

    def tail(self, n=40):
        with self.lines_lock:
            return list(self.lines)[-n:]


_LOADT = os.path.join(LOGS, "panel_load_times.json")


def load_times():
    try:
        return json.load(open(_LOADT, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load_times_set(name, sec):
    d = load_times(); d[name] = sec
    try:
        json.dump(d, open(_LOADT, "w", encoding="utf-8"))
    except OSError:
        pass


children = {}          # name -> Child (latest run, kept after exit for status)
children_lock = threading.Lock()
messages = collections.deque(maxlen=30)   # (t, text) panel event log


def note(text):
    messages.append((now(), text))
    print(f"[{fmt_ts(now())}] {text}", flush=True)


def list_policies():
    return sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "models", "policy*.pt")))


def split_extra(s):
    toks = shlex.split(s or "", posix=False)
    return [t[1:-1] if len(t) >= 2 and t[0] == t[-1] == '"' else t for t in toks]


def build_cmd(name, p):
    window = (p.get("window") or "").strip() or "星布谷地"
    args, models = [], []
    if name == "recorder":
        task = (p.get("task") or "").strip() or "autobase"
        if not re.fullmatch(r"[\w\-一-鿿]+", task):
            raise ValueError("任务名只能包含字母、数字、下划线、横线或中文")
        args = ["--window", window, "--task", task, "--capture", RECORDER_CAPTURE]
    elif name == "auto_fish":
        args = ["--window", window]
        models = [os.path.join("models", m) for m in AUTOFISH_MODELS]
        if p.get("variant") in ("learned", "learned_line"):
            args += ["--rod-model", ROD_MODEL]
            models.append(ROD_MODEL)
        if p.get("variant") == "learned_line":
            args += ["--line-model", LINE_MODEL, "--min-fish-y", "0.31", "--release-dist", "0.05",
                     "--bite-head", os.path.join("models", "bite_head.pt"),
                     "--rod-head", os.path.join("models", "rod_head.pt"),
                     "--eat-head", os.path.join("models", "eat_head.pt"),
                     "--catch-head", os.path.join("models", "catch_head.pt"),   # 计数 = 鱼名弹窗（2026-12-18）
                     "--fish-hr", os.path.join("models", "fish_head_hr_v5.pt"),
                     "--aim-gain-x", "2400", "--aim-gain-y", "2300", "--aim-cap-x", "650", "--aim-cap-y", "500",
                     "--release-steps", "2"]
            models.append(LINE_MODEL)
        args += split_extra(p.get("extra"))
    elif name == "play":
        pol = (p.get("policy") or "").strip()
        if pol not in list_policies():
            raise ValueError(f"策略文件不存在: {pol or '（未选择）'}")
        args = ["--window", window, "--policy", pol]
        models = [pol]
        args += split_extra(p.get("extra"))
    elif name == "fake":
        if not DEV:
            raise ValueError("fake 目标只在 --dev 模式下可用")
        args = split_extra(p.get("extra"))
    else:
        raise ValueError(f"未知目标 {name}")
    cmd = [PY, "-u", RUNNER, TARGETS[name]["module"]] + args
    return cmd, models


def code_newest(name, models):
    best = (0.0, None)
    pats = list(TARGETS[name]["code"]) + list(models)
    for pat in pats:
        for f in glob.glob(os.path.join(ROOT, pat)):
            try:
                m = os.path.getmtime(f)
            except OSError:
                continue
            if m > best[0]:
                best = (m, os.path.relpath(f, ROOT))
    return best


def start(name, params):
    if name not in TARGETS or (TARGETS[name].get("dev") and not DEV):
        raise ValueError(f"未知目标 {name}")
    with children_lock:
        c = children.get(name)
        if c and c.running():
            raise ValueError(f"{TARGETS[name]['label']} 已在运行（pid {c.pid}），请先停止")
        cmd, models = build_cmd(name, params)
        c = Child(name, cmd, models, params)
        children[name] = c
    note(f"已启动 {TARGETS[name]['label']}，pid {c.pid}")
    return f"已启动 {TARGETS[name]['label']}（pid {c.pid}）"


def gpu_held(pids, tries=4):
    """pids from the given set still listed by nvidia-smi compute-apps (retry a few times: release lags)."""
    held = set()
    for i in range(tries):
        try:
            held = {p for p, _ in gpu.query_apps()} & set(pids)
        except Exception:
            return None
        if not held:
            return set()
        time.sleep(0.7)
    return held


def stop(name, grace=None, check_gpu=True):
    with children_lock:
        c = children.get(name)
    label = TARGETS.get(name, {}).get("label", name)
    if not c or not c.running():
        return f"{label} 没有在运行"
    c.stopping = True
    grace = TARGETS[name]["grace"] if grace is None else grace
    tree = tree_of(c.pid) or {c.pid: "python.exe"}
    c.known_tree.update(tree)
    steps = []
    if send_break(c.pid):
        steps.append("已发送 Ctrl+Break")
    else:
        steps.append("Ctrl+Break 发送失败")
    try:
        c.popen.wait(timeout=grace)
        steps.append(f"进程已自行退出（退出码 {c.popen.returncode}）")
    except subprocess.TimeoutExpired:
        steps.append(f"{grace:.0f} 秒内未退出，强制结束进程树")
        taskkill(c.pid, tree=True)
    # leftovers (grandchildren orphaned by a graceful exit, or anything taskkill /T missed)
    table = process_table()
    killed = []
    for pid, exe in tree.items():
        if pid != c.pid and pid in table and table[pid][1] == exe:
            taskkill(pid, tree=True)
            killed.append(pid)
    if killed:
        steps.append(f"清理残留子进程 {killed}")
    try:
        c.popen.wait(timeout=5)
    except subprocess.TimeoutExpired:
        taskkill(c.pid, tree=True)
    table = process_table()
    alive = [p for p, exe in tree.items() if p in table and table[p][1] == exe]
    if alive:
        steps.append(f"警告：仍有进程未结束 {alive}")
    else:
        steps.append(f"进程树已全部结束（{len(tree)} 个进程）")
    if check_gpu:
        held = gpu_held(tree.keys())
        if held is None:
            steps.append("无法查询显存")
        elif held:
            steps.append(f"显存仍被占用：pid {sorted(held)}")
        else:
            steps.append("显存已释放")
    msg = f"{label}：" + "；".join(steps)
    c.stop_msg = msg
    note(msg)
    return msg


def stop_many(names, grace=None, check_gpu=True):
    res = {}

    def one(n):
        res[n] = stop(n, grace=grace, check_gpu=check_gpu)

    ths = [threading.Thread(target=one, args=(n,)) for n in names]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return [res[n] for n in names]


def stop_all(grace=None, check_gpu=True):
    return stop_many([n for n in TARGETS], grace=grace, check_gpu=check_gpu)


_shutdown_once = threading.Lock()
_shutdown_done = False


def shutdown_children(grace=None, reason=""):
    """Stop every child; safe to call from several exit paths."""
    global _shutdown_done
    with _shutdown_once:
        if _shutdown_done:
            return
        running = [n for n, c in list(children.items()) if c.running()]
        if running:
            note(f"面板退出（{reason}），停止子进程：{running}")
            stop_many(running, grace=grace, check_gpu=False)
        # last resort
        for c in list(children.values()):
            if c.running():
                taskkill(c.pid, tree=True)
        _shutdown_done = True


# --------------------------------------------------------------------------- status

def target_status(name):
    cfg = TARGETS[name]
    c = children.get(name)
    d = dict(name=name, label=cfg["label"], running=False, pid=None, exit_code=None, start=None,
             uptime=None, cmd=None, tail=[], stale=False, stop_msg="", steplog=None, eval=None,
             gpu_pids=[], logfile=None, params=None)
    models = c.models if c else []
    mt, mf = code_newest(name, models)
    d["code_mtime"], d["code_file"], d["code_time"] = mt, mf, fmt_ts(mt)
    if not c:
        return d
    run = c.running()
    d.update(running=run, pid=c.pid, exit_code=None if run else c.popen.returncode,
             start=fmt_ts(c.start_time), start_ts=c.start_time,
             uptime=round((now() if run else (c.end_time or now())) - c.start_time),
             cmd=subprocess.list2cmdline(c.cmd[3:]), tail=c.tail(40), stopping=c.stopping and run,
             stop_msg=c.stop_msg, logfile=os.path.relpath(c.logpath, ROOT), params=c.params)
    d["stale"] = run and mt > c.start_time
    d["ready"] = c.ready_time is not None
    d["phase"] = c.phase
    d["load_s"] = round((c.ready_time or now()) - c.start_time, 1)
    d["load_prev"] = load_times().get(name)
    if cfg["log_glob"]:
        if run or c.steplog.path is None or c.end_time and now() - c.end_time < 5:
            c.steplog.update()
        d["steplog"] = c.steplog.stats()
        if c.steplog.path:
            c.evalc.maybe_run(c.steplog.path)
        d["eval"] = c.evalc.get()
    if name == "recorder":
        d["rec"] = recorder_state(c)
    if run:
        tree = tree_of(c.pid)
        c.known_tree.update(tree)
        g = {p for p, _ in gpu.snapshot()["apps"]}
        d["gpu_pids"] = sorted(g & set(tree))
        d["tree"] = sorted(tree)
    return d


def status():
    names = [n for n in TARGETS if DEV or not TARGETS[n].get("dev")]
    return dict(
        now=fmt_ts(now()), admin=is_admin(), dev=DEV, root=ROOT,
        gpu=gpu.snapshot(), policies=list_policies(),
        targets={n: target_status(n) for n in names},
        history=run_history(),
        messages=[(fmt_ts(t), m) for t, m in list(messages)][-12:],
    )


# --------------------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    server_version = "JepaPanel/1"

    def log_message(self, fmt, *args):
        pass

    def _host_ok(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("127.0.0.1", "localhost")

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, {"error": "bad host"})
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if path == "/api/status":
            return self._send(200, status())
        self._send(404, {"error": "not found"})

    def do_POST(self):
        # JSON-only + Host check: a random web page cannot drive the panel (CORS preflight / rebinding)
        if not self._host_ok() or "application/json" not in (self.headers.get("Content-Type") or ""):
            return self._send(403, {"error": "forbidden"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._send(400, {"error": "bad json"})
        path = self.path.split("?")[0]
        try:
            if path == "/api/start":
                msg = start(body.get("target"), body.get("params") or {})
            elif path == "/api/stop":
                msg = stop(body.get("target"))
            elif path == "/api/combo_start":
                p = body.get("params") or {}
                msgs = [start("recorder", p.get("recorder") or {})]
                try:
                    msgs.append(start("auto_fish", p.get("auto_fish") or {}))
                except ValueError as e:
                    msgs.append(str(e))
                msg = "；".join(msgs)
            elif path == "/api/combo_stop":
                # auto_fish first (release keys), recorder after (saves the segment)
                msg = "\n".join([stop("auto_fish"), stop("recorder")])
            elif path == "/api/stop_all":
                msgs = [m for m in stop_all() if "没有在运行" not in m]
                held = gpu_held([p for c in children.values() for p in c.known_tree], tries=2)
                tail = "显存：本面板启动的进程均已不再占用显存" if held == set() else f"显存仍被占用：{sorted(held or [])}"
                msg = "\n".join(msgs + [tail]) if msgs else "没有正在运行的进程。" + tail
            elif path == "/api/shutdown":
                threading.Thread(target=_shutdown_server, daemon=True).start()
                msg = "面板正在关闭，所有子进程将被停止。可以关闭此页面。"
            else:
                return self._send(404, {"error": "not found"})
            return self._send(200, {"ok": True, "msg": msg})
        except ValueError as e:
            return self._send(400, {"ok": False, "msg": str(e)})
        except Exception as e:
            return self._send(500, {"ok": False, "msg": f"内部错误: {e!r}"})


httpd = None


def _shutdown_server():
    shutdown_children(reason="关闭面板按钮")
    time.sleep(0.3)
    if httpd:
        httpd.shutdown()


# console close / logoff / shutdown: Windows gives ~5 s before it terminates the panel. Children have
# their own hidden consoles, so they are NOT hit by this event; we stop them here (Ctrl+Break, short
# grace, then tree kill) so auto_fish/play still get to release held keys.
_HandlerRoutine = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)


def _console_ctrl(ev):
    if ev in (2, 5, 6):   # CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT
        shutdown_children(grace=2.5, reason="控制台关闭")
        return True
    return False          # Ctrl+C / Ctrl+Break -> Python's own handlers (KeyboardInterrupt)


_ctrl_ref = _HandlerRoutine(_console_ctrl)


class Server(ThreadingHTTPServer):
    allow_reuse_address = False      # on Windows SO_REUSEADDR would let a 2nd panel bind the same port
    daemon_threads = True

    def server_bind(self):
        import socket
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    global DEV, httpd
    ap = argparse.ArgumentParser(description="JEPA 本地控制面板")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--dev", action="store_true", help="显示测试用假目标")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    DEV = a.dev
    os.chdir(ROOT)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    _k32.SetConsoleCtrlHandler(_ctrl_ref, True)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    atexit.register(shutdown_children, 2.5, "atexit")
    threading.Thread(target=gpu.loop, daemon=True).start()
    url = f"http://127.0.0.1:{a.port}"
    try:
        httpd = Server(("127.0.0.1", a.port), Handler)
    except OSError as e:
        print(f"端口 {a.port} 已被占用（{e}）：面板可能已经在运行，直接打开 {url}", flush=True)
        if not a.no_browser:
            webbrowser.open(url)
        time.sleep(3)
        return
    httpd.daemon_threads = True
    print(f"控制面板已启动：{url}  （管理员：{'是' if is_admin() else '否'}）", flush=True)
    print("关闭本窗口或按 Ctrl+C 会停止所有由面板启动的进程。", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        print("收到 Ctrl+C，正在停止所有子进程…", flush=True)
    finally:
        shutdown_children(reason="面板退出")
        httpd.server_close()
        print("面板已退出。", flush=True)


if __name__ == "__main__":
    main()
