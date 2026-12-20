"""Windows Raw Input listener (keyboard + mouse), no third-party deps.

Raw Input gives relative mouse motion (dx, dy) even when the game locks or hides
the cursor, which a normal mouse hook cannot. Every event is stamped with
time.perf_counter_ns(), the same clock the frame capture uses.
"""
import ctypes
import ctypes.wintypes as wt
import threading
import time

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

WM_INPUT = 0x00FF
WM_QUIT = 0x0012
RIM_TYPEMOUSE = 0
RIM_TYPEKEYBOARD = 1
RIDEV_INPUTSINK = 0x00000100
RID_INPUT = 0x10000003
HWND_MESSAGE = wt.HWND(-3)

RI_KEY_BREAK = 0x01
RI_KEY_E0 = 0x02
MOUSE_MOVE_ABSOLUTE = 0x01

# (down_flag, up_flag, name)
_BUTTONS = [
    (0x0001, 0x0002, "left"),
    (0x0004, 0x0008, "right"),
    (0x0010, 0x0020, "middle"),
    (0x0040, 0x0080, "x1"),
    (0x0100, 0x0200, "x2"),
]
RI_MOUSE_WHEEL = 0x0400
RI_MOUSE_HWHEEL = 0x0800


class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [("usUsagePage", wt.USHORT), ("usUsage", wt.USHORT),
                ("dwFlags", wt.DWORD), ("hwndTarget", wt.HWND)]


class RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [("dwType", wt.DWORD), ("dwSize", wt.DWORD),
                ("hDevice", wt.HANDLE), ("wParam", wt.WPARAM)]


class RAWMOUSE(ctypes.Structure):
    # usFlags, then a 4-byte-aligned union {ulButtons | usButtonFlags, usButtonData}
    _fields_ = [("usFlags", wt.USHORT), ("ulButtons", wt.ULONG),
                ("ulRawButtons", wt.ULONG), ("lLastX", wt.LONG),
                ("lLastY", wt.LONG), ("ulExtraInformation", wt.ULONG)]


class RAWKEYBOARD(ctypes.Structure):
    _fields_ = [("MakeCode", wt.USHORT), ("Flags", wt.USHORT),
                ("Reserved", wt.USHORT), ("VKey", wt.USHORT),
                ("Message", wt.UINT), ("ExtraInformation", wt.ULONG)]


class _RAWDATA(ctypes.Union):
    _fields_ = [("mouse", RAWMOUSE), ("keyboard", RAWKEYBOARD)]


class RAWINPUT(ctypes.Structure):
    _fields_ = [("header", RAWINPUTHEADER), ("data", _RAWDATA)]


user32.CreateWindowExW.restype = wt.HWND
user32.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID]
user32.GetRawInputData.argtypes = [wt.HANDLE, wt.UINT, wt.LPVOID,
                                   ctypes.POINTER(wt.UINT), wt.UINT]
user32.GetRawInputData.restype = wt.UINT
user32.RegisterRawInputDevices.argtypes = [ctypes.POINTER(RAWINPUTDEVICE), wt.UINT, wt.UINT]
user32.RegisterRawInputDevices.restype = wt.BOOL


def _signed16(v):
    v &= 0xFFFF
    return v - 0x10000 if v & 0x8000 else v


class RawInputListener:
    """Calls on_event(dict) from a background thread for every key / mouse event.

    Event dicts:
      {"t": ns, "type": "key", "vk": int, "scan": int, "e0": bool, "down": bool}
      {"t": ns, "type": "move", "dx": int, "dy": int, "abs": bool}
      {"t": ns, "type": "btn", "button": "left", "down": bool}
      {"t": ns, "type": "wheel", "delta": int, "horizontal": bool}
    Key auto-repeat is dropped: only real down/up transitions are reported.
    """

    def __init__(self, on_event):
        self.on_event = on_event
        self._thread = None
        self._thread_id = None
        self._ready = threading.Event()
        self._held = set()
        self.error = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name="rawinput", daemon=True)
        self._thread.start()
        self._ready.wait(5)
        if self.error:
            raise RuntimeError(self.error)

    def stop(self):
        if self._thread_id:
            user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
        if self._thread:
            self._thread.join(2)

    def _run(self):
        self._thread_id = kernel32.GetCurrentThreadId()
        hwnd = user32.CreateWindowExW(0, "STATIC", "rawinput-sink", 0, 0, 0, 0, 0,
                                      HWND_MESSAGE, None, None, None)
        if not hwnd:
            self.error = f"CreateWindowExW failed: {ctypes.get_last_error()}"
            self._ready.set()
            return
        devs = (RAWINPUTDEVICE * 2)(
            RAWINPUTDEVICE(0x01, 0x02, RIDEV_INPUTSINK, hwnd),  # mouse
            RAWINPUTDEVICE(0x01, 0x06, RIDEV_INPUTSINK, hwnd),  # keyboard
        )
        if not user32.RegisterRawInputDevices(devs, 2, ctypes.sizeof(RAWINPUTDEVICE)):
            self.error = f"RegisterRawInputDevices failed: {ctypes.get_last_error()}"
            self._ready.set()
            return
        self._ready.set()

        msg = wt.MSG()
        buf = ctypes.create_string_buffer(1024)
        hdr_size = ctypes.sizeof(RAWINPUTHEADER)
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_INPUT:
                t = time.perf_counter_ns()
                size = wt.UINT(len(buf))
                n = user32.GetRawInputData(msg.lParam, RID_INPUT, buf, ctypes.byref(size), hdr_size)
                if n not in (0, 0xFFFFFFFF):
                    self._handle(t, RAWINPUT.from_buffer_copy(buf.raw[:ctypes.sizeof(RAWINPUT)]))
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        user32.DestroyWindow(hwnd)

    def _handle(self, t, ri):
        if ri.header.dwType == RIM_TYPEKEYBOARD:
            kb = ri.data.keyboard
            if kb.VKey == 0xFF:  # fake key from E1/E0 sequences
                return
            down = not (kb.Flags & RI_KEY_BREAK)
            key = (kb.VKey, bool(kb.Flags & RI_KEY_E0))
            if down and key in self._held:
                return  # auto-repeat
            if down:
                self._held.add(key)
            else:
                self._held.discard(key)
            self.on_event({"t": t, "type": "key", "vk": kb.VKey, "scan": kb.MakeCode,
                           "e0": bool(kb.Flags & RI_KEY_E0), "down": down})
        elif ri.header.dwType == RIM_TYPEMOUSE:
            m = ri.data.mouse
            flags = m.ulButtons & 0xFFFF
            data = _signed16(m.ulButtons >> 16)
            if m.lLastX or m.lLastY:
                self.on_event({"t": t, "type": "move", "dx": m.lLastX, "dy": m.lLastY,
                               "abs": bool(m.usFlags & MOUSE_MOVE_ABSOLUTE)})
            for down_f, up_f, name in _BUTTONS:
                if flags & down_f:
                    self.on_event({"t": t, "type": "btn", "button": name, "down": True})
                if flags & up_f:
                    self.on_event({"t": t, "type": "btn", "button": name, "down": False})
            if flags & RI_MOUSE_WHEEL:
                self.on_event({"t": t, "type": "wheel", "delta": data, "horizontal": False})
            if flags & RI_MOUSE_HWHEEL:
                self.on_event({"t": t, "type": "wheel", "delta": data, "horizontal": True})
