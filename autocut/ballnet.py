"""Our own ball model (BallNet), used only to fill TrackNet's gaps on the far half of the court.

TrackNet often loses the small far ball (the serve from the far baseline in particular). At every ball sample
where TrackNet has no detection, BallNet looks at the same frames (t, t-1, t-2) and its peak is used if it is
in the far half (above the net line in the image). TrackNet's own detections are never changed.

Trained on human ball clicks from court1 (4 chunks, weights/ballnet.pt); the experiment, its pass bar and its
results are in out/ballnet/README.txt.
"""
import hashlib
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import calibrate as cal
from .signals import CACHE_DIR

WEIGHTS = os.path.join(cal.ROOT, "weights", "ballnet.pt")
MAX_CROP = 1024  # rows given to the model: the ball area, bottom-aligned, a multiple of 16, at most this many


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class BallNet(nn.Module):
    """Small U-Net. 9 x H x W (frames t, t-1, t-2) -> 1 x H/2 x W/2 ball heatmap logits."""

    def __init__(self, ch=(24, 32, 64, 96, 128)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(9, ch[0], 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(ch[0]),
                                  nn.ReLU(inplace=True), block(ch[0], ch[0]))
        self.down = nn.ModuleList(block(a, b) for a, b in zip(ch, ch[1:]))
        self.up = nn.ModuleList(block(b + a, a) for a, b in zip(ch, ch[1:]))
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        x = self.stem(x / 255.0 - 0.5)
        skips = [x]
        for d in self.down:
            x = d(F.max_pool2d(x, 2))
            skips.append(x)
        skips.pop()
        for u in reversed(self.up):
            s = skips.pop()
            x = u(torch.cat([F.interpolate(x, size=s.shape[-2:], mode="nearest"), s], 1))
        return self.head(x)


def geometry(calib, mask):
    """(first row, rows, net line y) for this camera: the crop covers the ball area; far = above the net line."""
    h = mask.shape[0]
    top = int(np.where(mask.any(1))[0].min())
    rows = min(MAX_CROP, int(np.ceil((h - top) / 16)) * 16)
    far = np.array(cal.regions(np.array(calib["homography"]), _cfg())["far"])
    return h - rows, rows, float(np.floor(far[2:, 1].mean()))  # whole px, as trained and tested (court1: 485)


def _cfg():
    from .config import Config
    return Config()


def peak(heat, mask_half, thr, y0):
    """heat: half-res sigmoid map of the crop -> (x, y, score) in native px, or None if below thr."""
    h = heat * mask_half
    iy, ix = np.unravel_index(int(np.argmax(h)), h.shape)
    s = float(h[iy, ix])
    if s < thr:
        return None
    a, b, c, d = max(0, iy - 1), iy + 2, max(0, ix - 1), ix + 2
    win = h[a:b, c:d]
    yy, xx = np.mgrid[a:b, c:d]
    cx, cy = (win * xx).sum() / win.sum(), (win * yy).sum() / win.sum()
    return cx * 2 + 0.5, cy * 2 + 0.5 + y0, s


def load_model(device):
    ck = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    m = BallNet()
    m.load_state_dict(ck["state"])
    return m.to(device).eval(), float(ck["thr"])


def fill_far(video, ball, calib, mask, device=None, bs=4):
    """TrackNet ball signal (bt, bx, by, bpeak) -> the same with its empty samples filled by BallNet, far half
    only. Returns (combined signal, samples filled, samples that were empty)."""
    from .court.detect import pick_device
    device = device or pick_device()
    model, thr = load_model(device)
    y0, rows, net_y = geometry(calib, mask)
    w = mask.shape[1]
    mask_half = cv2.resize(mask[y0:y0 + rows], (w // 2, rows // 2), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames_of = {int(round(t * fps)): k for k, t in enumerate(ball["bt"]) if np.isnan(ball["bx"][k])}
    need = {g for f in frames_of for g in (f, f - 1, f - 2)}
    out = {k: np.array(v, float).copy() for k, v in ball.items()}
    buf, pend, i, added = {}, [], 0, 0

    def flush():
        nonlocal added
        x = np.stack([np.concatenate([buf[f], buf[f - 1], buf[f - 2]], 2).transpose(2, 0, 1) for f in pend])
        with torch.no_grad():
            h = torch.sigmoid(model(torch.from_numpy(x.astype(np.float32)).to(device))).cpu().numpy()[:, 0]
        for f, hm in zip(pend, h):
            d = peak(hm, mask_half, thr, y0)
            if d is not None and d[1] < net_y:
                k = frames_of[f]
                out["bx"][k], out["by"][k], out["bpeak"][k] = d[0], d[1], 255 * d[2]
                added += 1
        pend.clear()
        for g in [g for g in buf if g < i - 2]:
            del buf[g]

    last = max(frames_of) if frames_of else -1
    while i <= last:
        if i not in need:
            if not cap.grab():
                break
        else:
            ok, img = cap.read()
            if not ok:
                break
            buf[i] = img[y0:y0 + rows]
            if i in frames_of and i >= 2:
                pend.append(i)
                if len(pend) == bs:
                    flush()
        i += 1
    if pend:
        flush()
    cap.release()
    return out, added, len(frames_of)


def combined_cache_path(video, cfg, calib):
    st = os.stat(video)
    with open(WEIGHTS, "rb") as f:
        wh = hashlib.sha1(f.read()).hexdigest()[:8]
    key = (f"{os.path.abspath(video)}|{st.st_size}|{st.st_mtime}|ball|{cfg.ball_stride}|{cfg.ball_heat_thr}"
           f"|ballnet {wh}|{calib['homography']}|net floor")
    stem = os.path.splitext(os.path.basename(video))[0]
    return os.path.join(CACHE_DIR, f"{stem}_{hashlib.sha1(key.encode()).hexdigest()[:10]}_ball_combined.npz")


def combined_ball(video, calib, mask, cfg, log=print, use_cache=True):
    """TrackNet ball + BallNet on TrackNet's far-half gaps, cached on disk."""
    from .signals import extract_ball
    path = combined_cache_path(video, cfg, calib)
    if use_cache and os.path.exists(path):
        log(f"ball (combined): cached ({os.path.basename(path)})")
        z = np.load(path)
        return {k: z[k] for k in z.files}
    tracknet = extract_ball(video, cfg, log)
    log("ball: filling far-half gaps with our ball model ...")
    out, added, empty = fill_far(video, tracknet, calib, mask)
    log(f"ball: TrackNet had no ball in {empty} samples; our model filled {added}")
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(path, **out)
    return out
