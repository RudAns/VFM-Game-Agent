"""Send Ctrl+Break to a process group that lives in another (hidden) console.

    python send_break.py <pid>      (exit 0 = sent)

Panel children run with CREATE_NO_WINDOW, i.e. in their own hidden console, so that closing the
panel's console window does not hit them with CTRL_CLOSE (which kills a Python process before it
can release held keys). GenerateConsoleCtrlEvent only reaches processes on the caller's console,
so this helper (started detached, without a console) attaches to the child's console and sends
the event there.
"""
import ctypes
import sys
from ctypes import wintypes


def main():
    pid = int(sys.argv[1])
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.FreeConsole()
    if not k.AttachConsole(pid):
        sys.exit(2)
    handler = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)(lambda ev: True)   # don't kill ourselves
    k.SetConsoleCtrlHandler(handler, True)
    ok = k.GenerateConsoleCtrlEvent(1, pid)   # CTRL_BREAK_EVENT to the group whose leader is pid
    k.FreeConsole()
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
