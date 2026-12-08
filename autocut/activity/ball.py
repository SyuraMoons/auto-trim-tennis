"""Ball positions from a pretrained TrackNet ball model, sampled every `ball_stride` frames.

The network takes 3 consecutive frames (current, previous, the one before) at 640x360 and outputs a 256-level
heatmap per pixel. It is the same architecture as the court network (`Track`), with 9 input channels.

Weights: weights/ball_tracknet.pt, from yastrebksv/TrackNet (README link). That repository has no licence file,
so the weights are NOT cleared for product use and are not committed here.
"""
import os

import cv2
import numpy as np
import torch

from ..calibrate import ROOT, regions
from ..court.detect import pick_device
from ..court.track_net import Track

BALL_WEIGHTS = os.path.join(ROOT, "weights", "ball_tracknet.pt")
NET_W, NET_H = 640, 360


def heat_peak(heat, thr):
    """Strongest blob of an (H, W) uint8 heatmap: (x, y, peak) in heatmap pixels, or None."""
    _, b = cv2.threshold(heat, thr, 255, cv2.THRESH_BINARY)
    n, lab, st, cen = cv2.connectedComponentsWithStats(b)
    if n <= 1:
        return None
    peaks = [int(heat[lab == i].max()) for i in range(1, n)]
    best = max(range(1, n), key=lambda i: (peaks[i - 1], st[i, cv2.CC_STAT_AREA]))
    return float(cen[best][0]), float(cen[best][1]), peaks[best - 1]


class BallTracker:
    def __init__(self, weights=BALL_WEIGHTS, device=None):
        if not os.path.exists(weights):
            raise FileNotFoundError(
                f"ball weights not found at {weights}. Download them from the yastrebksv/TrackNet README "
                "(licence not cleared for product use) and save them there.")
        self.device = device or pick_device()
        self.half = self.device != "cpu"
        model = Track(input_channels=9, out_channels=256)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model = model.to(self.device).eval()
        self.model = model.half() if self.half else model

    @torch.no_grad()
    def detect(self, triplets, thr):
        """triplets: list of [frame_t, frame_t-1, frame_t-2], each NET_W x NET_H float32 in 0..1.
        Returns one (x, y, peak) or None per triplet, in network pixels."""
        x = torch.from_numpy(np.stack([np.concatenate(t, 2).transpose(2, 0, 1) for t in triplets])).to(self.device)
        out = self.model(x.half() if self.half else x)
        heats = out.argmax(1).to(torch.uint8).cpu().numpy()
        return [heat_peak(h, thr) for h in heats]


def ball_signal(video, cfg, log=print, batch=4):
    """Returns dict: bt (s), bx, by (native px, NaN if no ball), bpeak (0..255)."""
    tracker = BallTracker()
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w0, h0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    sx, sy = w0 / NET_W, h0 / NET_H
    buf, pend, rows = [], [], []

    def flush():
        for (t, _), d in zip(pend, tracker.detect([p[1] for p in pend], cfg.ball_heat_thr)):
            rows.append((t, d[0] * sx, d[1] * sy, d[2]) if d else (t, np.nan, np.nan, 0))
        pend.clear()

    i = 0
    try:
        while True:
            # frames that can't end up in a triplet are only grabbed, not decoded
            if i % cfg.ball_stride not in (0, cfg.ball_stride - 1, cfg.ball_stride - 2) and i >= 2:
                if not cap.grab():
                    break
                i += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            buf = (buf + [(i, cv2.resize(frame, (NET_W, NET_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255)])[-3:]
            if i >= 2 and i % cfg.ball_stride == 0 and [b[0] for b in buf] == [i - 2, i - 1, i]:
                pend.append((i / fps, [buf[2][1], buf[1][1], buf[0][1]]))
                if len(pend) == batch:
                    flush()
            i += 1
        if pend:
            flush()
    finally:
        cap.release()
    r = np.array(rows, float).reshape(-1, 4)
    return {"bt": r[:, 0], "bx": r[:, 1], "by": r[:, 2], "bpeak": r[:, 3]}


def ball_area_mask(calib, cfg):
    """Image mask (native px) of where a ball in play can appear: the play area plus the air above it."""
    play = regions(np.array(calib["homography"]), cfg)["play"]
    hull = cv2.convexHull(np.vstack([play, play - [0, cfg.ball_air_px]]).astype(np.int32))
    w, h = calib["frame_size"]
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [hull], 1)
    return m
