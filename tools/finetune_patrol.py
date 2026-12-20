"""Fine-tune the coastline PatrolHead on new coast-walking recordings (sea on the right = CCW).

    python tools/finetune_patrol.py data/recordings/coast/<seg>/processed_5hz_256 [...] --out models/patrol_head_dino_v6.pt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.vision_nav import DinoBackbone, train_patrol_head  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("processed", nargs="+")
ap.add_argument("--init", default=os.path.join("models", "patrol_head_dino.pt"))
ap.add_argument("--out", default=os.path.join("models", "patrol_head_dino_v6.pt"))
ap.add_argument("--flip", action="store_true", help="录像是顺时针（海在左边）时加上，翻成逆时针")
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--lr", type=float, default=3e-4)
a = ap.parse_args()
dino = DinoBackbone(cache_dir="models")
init = torch.load(a.init, map_location="cpu", weights_only=False)["state"]
train_patrol_head(dino, [(d, a.flip) for d in a.processed], a.out, epochs=a.epochs, init_state=init, lr=a.lr)
