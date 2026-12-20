"""Dev-only fake target for testing the control panel without the game.

Prints a line every 0.3 s, writes a step log logs/panelfake_<ts>.jsonl in the auto_fish format
(t / mode / ms_step / buttons / p_catch), spawns a grandchild process (a sleeping python) so tree
kill can be verified, and handles SIGBREAK -> KeyboardInterrupt like auto_fish / play do.
Sends no input, captures nothing, touches no GPU.
"""
import json
import os
import random
import signal
import subprocess
import sys
import time
from datetime import datetime


def main():
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    ignore_break = "--ignore-break" in sys.argv   # simulate a hung child -> panel must taskkill
    if ignore_break and hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    # grandchild ignores Ctrl+Break (same process group), so only the panel's tree kill removes it
    gc = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGBREAK, signal.SIG_IGN); "
                           "time.sleep(3600)"])
    print(f"fake target pid={os.getpid()} grandchild pid={gc.pid}", flush=True)
    os.makedirs("logs", exist_ok=True)
    path = os.path.join("logs", f"panelfake_{datetime.now():%Y%m%d_%H%M%S}.jsonl")
    log = open(path, "w", encoding="utf-8")
    print(f"日志 → {path}", flush=True)
    modes = ["patrol"] * 6 + ["align"] * 3 + ["cast"] * 2 + ["reel"] * 10
    n = 0
    try:
        while True:
            m = modes[n % len(modes)]
            k = n % len(modes)
            rec = {"t": time.time(), "mode": m, "ms_step": random.randint(180, 260),
                   "buttons": [1] if m == "reel" else [], "rapid": False,
                   "p_catch": 0.9 if (m == "reel" and k >= len(modes) - 3) else 0.1}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            n += 1
            if n % 3 == 0:
                print(f"  {n} 步 [{m}] 中文输出测试", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        print("fake target: 已优雅退出（Ctrl+Break 生效）", flush=True)
        # deliberately leave the grandchild running: the panel's tree kill must remove it


if __name__ == "__main__":
    main()
