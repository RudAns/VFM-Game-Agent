"""Launcher used by the control panel: run `python -m <module> args...` with a SIGBREAK handler.

The panel stops children with Ctrl+Break (CTRL_BREAK_EVENT). agent.auto_fish / agent.play install
their own SIGBREAK -> KeyboardInterrupt handler, but recorder.record only catches KeyboardInterrupt,
so without this wrapper Ctrl+Break would kill it before it saves the open segment. Installing the
handler here (before the module runs) gives every target the same graceful "Ctrl+C" path without
touching the target's own code.

    python tools/panel/run_module.py recorder.record --window ... --task ...
"""
import os
import runpy
import signal
import sys


def _raise_kbi(*_):
    raise KeyboardInterrupt()


def main():
    if len(sys.argv) < 2:
        raise SystemExit("用法: run_module.py <module> [args...]")
    mod = sys.argv[1]
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if sys.path and os.path.abspath(sys.path[0]) == os.path.dirname(os.path.abspath(__file__)):
        sys.path[0] = root
    else:
        sys.path.insert(0, root)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _raise_kbi)
    sys.argv = [mod] + sys.argv[2:]
    try:
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
    except KeyboardInterrupt:
        print("[panel] 收到停止信号，已退出")


if __name__ == "__main__":
    main()
