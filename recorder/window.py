"""Find the game window and its client area in physical screen pixels."""
import ctypes
import ctypes.wintypes as wt

user32 = ctypes.WinDLL("user32", use_last_error=True)

try:  # physical pixels on high-DPI screens
    ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)
except Exception:
    user32.SetProcessDPIAware()

_EnumProc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)


def list_windows():
    out = []

    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                out.append((hwnd, buf.value))
        return True

    user32.EnumWindows(_EnumProc(cb), 0)
    return out


def _own_windows():
    """The recorder's own console and windows: their titles can contain the search text."""
    import os
    own = set()
    con = ctypes.windll.kernel32.GetConsoleWindow()
    if con:
        own.add(con)
    me = os.getpid()
    for h, _ in list_windows():
        pid = wt.DWORD()
        user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
        if pid.value == me:
            own.add(h)
    return own


def find_window(title_part):
    own = _own_windows()
    hits = [(h, t) for h, t in list_windows()
            if title_part.lower() in t.lower() and h not in own
            and not any(k in t for k in ("python", "recorder.record", "cmd.exe", "PowerShell"))]
    if not hits:
        raise SystemExit(f"没有找到标题包含「{title_part}」的窗口。用 --list-windows 查看所有窗口。")
    if len(hits) > 1:
        names = "\n  ".join(t for _, t in hits)
        print(f"有多个窗口匹配，使用第一个：\n  {names}")
    return hits[0]


def client_rect(hwnd):
    """(left, top, right, bottom) of the client area in screen coordinates."""
    r = wt.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(r))
    p = wt.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(p))
    return (p.x, p.y, p.x + r.right, p.y + r.bottom)


def foreground():
    return user32.GetForegroundWindow()


def cursor_pos():
    p = wt.POINT()
    user32.GetCursorPos(ctypes.byref(p))
    return p.x, p.y


def is_self_admin():
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def window_is_elevated(hwnd):
    """True if the window's process runs elevated, or we are not allowed to tell (same result)."""
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wt.HANDLE
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    hproc = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not hproc:
        return True
    try:
        token = wt.HANDLE()
        if not advapi32.OpenProcessToken(hproc, 0x0008, ctypes.byref(token)):  # TOKEN_QUERY
            return True
        try:
            elevated, size = wt.DWORD(), wt.DWORD()
            ok = advapi32.GetTokenInformation(token, 20, ctypes.byref(elevated),  # TokenElevation
                                              ctypes.sizeof(elevated), ctypes.byref(size))
            return bool(elevated.value) if ok else True
        finally:
            kernel32.CloseHandle(token)
    finally:
        kernel32.CloseHandle(hproc)
