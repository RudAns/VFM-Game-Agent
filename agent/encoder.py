"""Frozen V-JEPA 2 encoder: a short clip of small frames -> pooled features.

Used offline (agent.extract) and live (agent.play) with the same code, so the policy
sees identical features in training and in play.
"""
import numpy as np
import torch

HF_REPO = "facebook/vjepa2-vitl-fpc64-256"
CLIP = 8          # frames per clip (at 5 Hz = 1.6 s of context); must be even (tubelet = 2)
GRID = 8          # default spatial grid kept after pooling: GRID x GRID cells (was 4)
CROP_BOX = (0.25, 0.15, 0.75, 0.65)  # normalized (x1, y1, x2, y2): forward water / fish / fishing line (2x zoom, 4x area)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_frame(img, size=256, box=CROP_BOX):
    """Crop normalized (x1, y1, x2, y2) fovea ROI from an RGB image and resize to size x size."""
    import cv2
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    crop = img[int(h * y1):int(h * y2), int(w * x1):int(w * x2)]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


class Encoder:
    def __init__(self, repo=HF_REPO, device=None, cache_dir=None, grid=GRID, temporal="mean"):
        self.grid = grid
        self.temporal = temporal  # "mean" (legacy) or "last" (global mean + latest tubelet mean & spatial grid)
        from transformers import AutoModel
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(repo, dtype=self.dtype, cache_dir=cache_dir,
                                               attn_implementation="sdpa").to(self.device).eval()
        self.dim = self.model.config.hidden_size
        self.cuda_graph = False   # set True (auto_fish) to replay the ViT as one CUDA graph: same kernels, same output
        self._graphs = {}

    def _vision(self, x):
        """get_vision_features; with cuda_graph, one captured graph per input shape. The graph runs the very same
        kernels as eager mode (output is bit-identical); it only removes ~80 ms of CPU kernel-launch overhead."""
        if not (self.cuda_graph and x.is_cuda):
            return self.model.get_vision_features(pixel_values_videos=x)
        key = tuple(x.shape)
        if key not in self._graphs:
            static_in = x.clone()
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self.model.get_vision_features(pixel_values_videos=static_in)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_out = self.model.get_vision_features(pixel_values_videos=static_in)
            self._graphs[key] = (g, static_in, static_out)
        g, static_in, static_out = self._graphs[key]
        static_in.copy_(x)
        g.replay()
        return static_out.clone()

    @torch.no_grad()
    def __call__(self, clips):
        """clips: uint8 [B, CLIP, 256, 256, 3] -> float16 [B, T_out, dim].
        temporal='mean': [mean_all, grid_mean] (1 + grid*grid tokens).
        temporal='last': [mean_all, mean_last, grid_last] (2 + grid*grid tokens), preserving
        instantaneous spatial/color detail (red/white line, moving fish) without 1.6s temporal blur."""
        as_tensor = torch.is_tensor(clips)          # GPU path (auto_fish --gpu-prep): clips already on the GPU
        x = (clips if as_tensor else torch.from_numpy(clips)).to(self.device)
        x = x.float().div_(255)
        x = (x - torch.tensor(MEAN, device=self.device)) / torch.tensor(STD, device=self.device)
        x = x.permute(0, 1, 4, 2, 3).to(self.dtype)          # B, T, C, H, W
        out = self._vision(x)
        tok = out.last_hidden_state if hasattr(out, "last_hidden_state") else out  # B, N, D
        B, N, D = tok.shape
        side = clips.shape[2] // 16                           # 16 patches per side at 256 px
        t = N // (side * side)
        tok = tok.float().reshape(B, t, side, side, D)
        mean = tok.mean(dim=(1, 2, 3)).unsqueeze(1)           # B, 1, D
        if self.temporal == "last":
            last_mean = tok[:, -1].mean(dim=(1, 2)).unsqueeze(1)   # B, 1, D
            grid = tok[:, -1].permute(0, 3, 1, 2)                  # B, D, side, side
            grid = torch.nn.functional.adaptive_avg_pool2d(grid, self.grid)
            grid = grid.flatten(2).transpose(1, 2)                 # B, GRID*GRID, D
            out = torch.cat([mean, last_mean, grid], 1).half()
            return out if as_tensor else out.cpu().numpy()
        grid = tok.mean(dim=1).permute(0, 3, 1, 2)            # B, D, side, side
        grid = torch.nn.functional.adaptive_avg_pool2d(grid, self.grid)
        grid = grid.flatten(2).transpose(1, 2)                # B, GRID*GRID, D
        out = torch.cat([mean, grid], 1).half()
        return out if as_tensor else out.cpu().numpy()

    @torch.no_grad()
    def encode_dual(self, global_clips, crop_clips):
        """Run global and high-res crop streams in one batched GPU forward pass.
        Returns float16 [B, 2 * T_out, dim]."""
        B = len(global_clips)
        if torch.is_tensor(global_clips):
            f = self(torch.cat([global_clips, crop_clips], 0))
            return torch.cat([f[:B], f[B:]], 1)
        both = np.concatenate([global_clips, crop_clips], axis=0)
        f = self(both)
        return np.concatenate([f[:B], f[B:]], axis=1)


def clip_indices(i, n_before=CLIP):
    """Frame indices for the clip ending at step i (repeats frame 0 at the very start)."""
    return [max(0, j) for j in range(i - n_before + 1, i + 1)]
