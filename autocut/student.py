"""The play/dead "student": a small learned model that cuts dead time the rules keep.

Per sample (2 per second): frozen ConvNeXt-Tiny image features of the centre court (ImageNet weights, from
torchvision) plus the cheap signals the app already has (hand features, ball density, serve setup), each
averaged over blocks around the sample -> a gradient-boosted classifier -> probability of play. The combined
method keeps only what both the rules and this model keep.

Trained on human-checked labels of 8 court1 chunks (keep = rally + warm-up); the experiment, its selection rule
and its results are in out/student/phase3_combined.py and the memory notes.

  python -m autocut.student train --court-id court1-pos1 VIDEO [VIDEO ...]   # -> models/combined_student.joblib
"""
import argparse
import hashlib
import os
from dataclasses import replace

import cv2
import numpy as np

from . import calibrate as cal
from .config import Config

FPS = 2.0
IN_W, IN_H = 480, 288  # last feature map 15x9
CACHE = os.path.join(cal.ROOT, "cache", "student")
MODEL = os.path.join(cal.ROOT, "models", "combined_student.joblib")
# chosen by leave-one-chunk-out on the training chunks (out/student/phase3_combined.py)
SETTINGS = {"variant": "B", "clf": "hgb", "block_s": 2.0}
SEGMENTS = {"seg_on": 0.3, "seg_off": 0.3, "seg_min_s": 0.5, "smooth": 1}


# ---------- image features ----------

def cache_path(video):
    st = os.stat(video)
    key = f"{os.path.abspath(video)}|{st.st_size}|{st.st_mtime}|convnext_tiny|{FPS}|{IN_W}x{IN_H}|grid3"
    stem = os.path.basename(os.path.dirname(video)).split("-")[-1].rstrip(":") + "_" + \
        os.path.splitext(os.path.basename(video))[0]
    return os.path.join(CACHE, f"{stem}_{hashlib.sha1(key.encode()).hexdigest()[:10]}.npz")


class Featurizer:
    def __init__(self, calib, cfg=None, device=None):
        import torch
        import torchvision
        from .court.detect import pick_device
        cfg = cfg or Config()
        self.torch = torch
        self.device = device or pick_device()
        w = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        self.model = torchvision.models.convnext_tiny(weights=w).features.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        w0, h0 = calib["frame_size"]
        play = cal.regions(np.array(calib["homography"]), cfg)["play"]
        m = np.zeros((h0, w0), np.uint8)
        for dy in range(0, cfg.person_headroom_px + 1, 5):
            cv2.fillPoly(m, [(play - [0, dy]).astype(np.int32)], 1)
        ys, xs = np.where(m > 0)
        self.box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        x0, y0, x1, y1 = self.box
        self.mask = m[y0:y1, x0:x1].astype(bool)

    def prep(self, frame):
        x0, y0, x1, y1 = self.box
        img = frame[y0:y1, x0:x1].copy()
        img[~self.mask] = 124  # outside the centre court: grey
        img = cv2.resize(img, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def embed(self, imgs):
        torch = self.torch
        with torch.no_grad():
            x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div(255)
            x = ((x - self.mean) / self.std).to(self.device)
            p = self.model(x)  # (B, 768, h, w)
            cls = p.mean((2, 3))
            grid = torch.nn.functional.adaptive_avg_pool2d(p, 3).flatten(2).permute(0, 2, 1)  # (B, 9, 768)
            return torch.cat([cls[:, None], grid], 1).cpu().numpy().astype(np.float16)


def image_features(video, calib, log=print, batch=16):
    """(times, features (n, 10, 768) float16) at 2 frames per second, cached on disk."""
    from .video import iter_frames
    path = cache_path(video)
    if os.path.exists(path):
        log(f"image features: cached ({os.path.basename(path)})")
        z = np.load(path)
        return z["t"], z["f"]
    log("image features ...")
    fz = Featurizer(calib)
    ts, feats, buf = [], [], []
    for t, frame in iter_frames(video, FPS):
        ts.append(t)
        buf.append(fz.prep(frame))
        if len(buf) == batch:
            feats.append(fz.embed(buf))
            buf = []
    if buf:
        feats.append(fz.embed(buf))
    t, f = np.array(ts), np.concatenate(feats)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, t=t, f=f)
    return t, f


def inputs(video, calib, sig, rules_debug, duration, log=print):
    """What the student sees for one video: {"t", "f", "extra"}. rules_debug: the rules' debug output."""
    from .features import build as hand_features
    t, f = image_features(video, calib, log)
    grid, H, _ = hand_features(sig, duration)
    H = np.array([np.interp(t, grid, np.nan_to_num(H[:, j])) for j in range(H.shape[1])]).T
    extra = np.column_stack([H, np.interp(t, rules_debug["bt"], rules_debug["density"]),
                             np.interp(t, sig["pt"], rules_debug["setup"].astype(float))])
    return {"t": t, "f": f.astype(np.float32), "extra": extra, "dur": duration}


# ---------- the model ----------

def windowed(z, block):
    """Per sample: means of z over 5 blocks around it (-2b..-b, -b..0, centre, 0..b, b..2b) + mean |change| over
    the +-b window (motion)."""
    n, k = len(z), max(1, int(round(block * FPS)))
    c = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(z, 0)])
    d = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(np.abs(np.diff(z, axis=0, prepend=z[:1])), 0)])

    def mean(cs, a, b):
        a = np.clip(a, 0, n - 1)                      # at the video's edges fall back to the nearest sample
        b = np.maximum(np.clip(b, 0, n), a + 1)
        return (cs[b] - cs[a]) / (b - a)[:, None]

    i = np.arange(n)
    parts = [mean(c, i - 2 * k, i - k), mean(c, i - k, i), z, mean(c, i + 1, i + 1 + k),
             mean(c, i + 1 + k, i + 1 + 2 * k), mean(d, i - k, i + 1 + k)]
    return np.hstack(parts)


class Student:
    def __init__(self, variant="B", clf="hgb", block_s=2.0, n_pca=32):
        self.variant, self.clf_name, self.block, self.n_pca = variant, clf, block_s, n_pca

    def _x(self, ch):
        z = self.pca.transform(self.sc_img.transform(ch["f"].reshape(len(ch["f"]), -1)))
        x = windowed(z, self.block)
        if self.variant == "B":
            x = np.hstack([x, windowed(self.sc_ex.transform(ch["extra"]), self.block)])
        return x

    def fit(self, chunks):
        """chunks: dicts from inputs() plus "y" (1 = play, per sample)."""
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from .model import classifier as hgb
        F = np.vstack([c["f"].reshape(len(c["f"]), -1) for c in chunks])
        self.sc_img = StandardScaler().fit(F)
        self.pca = PCA(self.n_pca, random_state=0).fit(self.sc_img.transform(F))
        if self.variant == "B":
            self.sc_ex = StandardScaler().fit(np.vstack([c["extra"] for c in chunks]))
        X = np.vstack([self._x(c) for c in chunks])
        Y = np.concatenate([c["y"] for c in chunks])
        self.sc_x = StandardScaler().fit(X)
        self.clf = LogisticRegression(C=0.05, max_iter=3000) if self.clf_name == "lr" else hgb()
        self.clf.fit(self.sc_x.transform(X), Y)
        return self

    def prob(self, ch):
        return self.clf.predict_proba(self.sc_x.transform(self._x(ch)))[:, 1]


def segments_of(ch, p, seg=SEGMENTS):
    from .model import smooth
    from .segment import segments
    c = replace(Config(), seg_on=seg["seg_on"], seg_off=seg["seg_off"], seg_min_s=seg["seg_min_s"])
    return segments(ch["t"], smooth(p, seg["smooth"]), ch["dur"], c)


def intersect(a, b):
    from .segment import merge
    out = []
    for s, e in a:
        for s2, e2 in b:
            lo, hi = max(s, s2), min(e, e2)
            if hi > lo:
                out.append((lo, hi))
    return merge(out)


def save(model, trained_on, path=MODEL):
    import joblib
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({"student": model, "settings": SETTINGS, "segments": SEGMENTS, "trained_on": trained_on}, path)


def load(path=MODEL):
    import joblib
    if not os.path.exists(path):
        raise SystemExit(f"no student model at {path}; train it with `python -m autocut.student train`")
    return joblib.load(path)


# ---------- training ----------

def training_chunk(video, calib, labels_csv, log=print):
    from .activity.ball import ball_area_mask
    from .ballnet import combined_ball
    from .label import load_labels
    from .rules import rule_segments
    from .segment import merge
    from .signals import extract
    from .video import probe
    cfg = Config()
    duration = probe(video).duration
    mask = ball_area_mask(calib, cfg)
    sig = extract(video, calib, cfg, log)
    ball = combined_ball(video, calib, mask, cfg, log)
    _, dbg = rule_segments(sig, ball, mask, duration, cfg, calib["homography"])
    ch = inputs(video, calib, sig, dbg, duration, log)
    y = np.zeros(len(ch["t"]), int)
    for s, e in merge(load_labels(labels_csv, "rally") + load_labels(labels_csv, "warmup")):
        y[(ch["t"] >= s) & (ch["t"] <= e)] = 1
    ch["y"] = y
    return ch


TRAINING_SET = os.path.join(cal.ROOT, "labels", "training_set.csv")


def read_set(path):
    """video,court_id rows -> [(video path, court id)]. Paths may start with ~ or be relative to the repo."""
    import csv
    out = []
    with open(path) as f:
        for r in csv.DictReader(row for row in f if row.strip() and not row.startswith("#")):
            v = os.path.expanduser(r["video"].strip())
            out.append((v if os.path.isabs(v) else os.path.join(cal.ROOT, v), r["court_id"].strip()))
    return out


def main(argv=None):
    from .label import labels_path, video_stem
    p = argparse.ArgumentParser(prog="python -m autocut.student")
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="fit the student on labelled videos (labels/<video>.csv)")
    tr.add_argument("videos", nargs="*", help="videos of one court (with --court-id)")
    tr.add_argument("--court-id", help="court of the videos given on the command line")
    tr.add_argument("--set", help=f"a CSV of video,court_id rows, e.g. labels/training_set.csv: every "
                                   "labelled video, from any court, so new labels add to the old ones")
    tr.add_argument("--out", default=MODEL)
    a = p.parse_args(argv)
    pairs = read_set(a.set) if a.set else []
    if a.videos:
        if not a.court_id:
            p.error("videos on the command line need --court-id")
        pairs += [(v, a.court_id) for v in a.videos]
    if not pairs:
        p.error("give --set or videos with --court-id")
    chunks, calibs = [], {}
    for v, court in pairs:
        print(f"== {video_stem(v)} ({court})", flush=True)
        calib = calibs.setdefault(court, cal.load(court))
        chunks.append(training_chunk(v, calib, labels_path(v)))
    from autocut import student as this  # not __main__.Student, so `autocut run` can load the saved model
    model = this.Student(**SETTINGS).fit(chunks)
    save(model, [video_stem(v) for v, _ in pairs], a.out)
    print(f"student saved: {a.out}")


if __name__ == "__main__":
    main()
