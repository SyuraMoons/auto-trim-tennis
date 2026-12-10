"""Ball click tool: step through short clips of a video and click the ball -> labels/ball/<video>.csv.

The labels are for training our own ball model, so nothing from the pretrained (licence not cleared) ball
tracker is shown as a guess. Its cached track is only used to choose *where* to label: rally moments where
it sees no ball are picked more often.

Interpolation: between two clicked frames both marked "ball here" (at most `MAX_INTERP` frames apart) the
position is filled in on a straight line; between two "no ball" (or two "unsure") frames that state is filled
in. Filled frames are saved with src=interp, clicked ones with src=click.

CSV columns: frame, t, x, y (native px, empty if no ball), vis (0 none, 1 visible, 2 hidden/unsure), src.
"""
import csv
import json
import os

import cv2
import numpy as np

from .calibrate import ROOT
from .label import video_stem

NONE, VISIBLE, UNSURE = 0, 1, 2
MAX_INTERP = 15          # frames; longer gaps are left unlabelled (a ball path is not straight for long)
CLIP_S = 2.0
VIEW_W = 1280
MAG_SRC, MAG_ZOOM = 40, 5  # magnifier: 40x40 native px shown 5x
HELP = [
    "CLICK ball here   N no ball   O hidden/unsure   X clear frame   U undo   SPACE play/pause clip",
    "A whole clip = no ball (rest clips; only if nothing but N is marked in it)",
    ", / . frame   [ / ] clip   G next empty frame   M motion view   Z far-half zoom   Q save + quit",
]


def ball_labels_path(video):
    return os.path.join(ROOT, "labels", "ball", f"{video_stem(video)}.csv")


# ---------------------------------------------------------------- clips

def pick_clips(duration, fps, rallies, warmups=(), miss_share=None, n=20, rally_share=0.7, serve_share=0.3,
               clip_s=CLIP_S, seed=0, serve_window=(0.5, 3.5), short_s=5.0, short_weight=3.0):
    """Clip start frames, sorted. About `rally_share` of the clips lie inside rallies, the rest in dead time
    (outside rallies and warm-up, 1 s away from them).

    Of the rally clips, `serve_share` (of all clips) start `serve_window` seconds after a rally's start: a rally
    label starts at the serve setup, so these clips hold the toss and the serve, where the old tracker is blind.
    The other rally clips come from later in the rallies. Rallies shorter than `short_s` (aces, faults, quick
    errors) are weighted `short_weight` times.
    miss_share(s, e) -> share of ball samples with no detection; when given, rally clips are also weighted
    1 + 3 * that share (leave it out for a test video, so the test is not tilted against the old tracker).
    Without rally labels clips are spread evenly."""
    rng = np.random.default_rng(seed)
    starts = np.arange(0.0, max(0.0, duration - clip_s), 0.5)
    play = list(rallies) + list(warmups)
    host = [next(((s, e) for s, e in rallies if s <= c and c + clip_s <= e), None) for c in starts]
    in_rally = np.array([h is not None for h in host], bool)
    in_serve = np.array([h is not None and serve_window[0] <= c - h[0] <= serve_window[1]
                         for c, h in zip(starts, host)], bool)
    in_dead = np.array([all(c + clip_s < s - 1.0 or c > e + 1.0 for s, e in play) for c in starts], bool)
    if not len(rallies):
        in_rally = in_serve = np.zeros(len(starts), bool)
        in_dead, rally_share, serve_share = np.ones(len(starts), bool), 0.0, 0.0

    weights = np.array([0.0 if h is None else short_weight if h[1] - h[0] < short_s else 1.0 for h in host])
    if miss_share is not None:
        weights *= np.array([1.0 + 3.0 * miss_share(c, c + clip_s) for c in starts])

    chosen = []

    def take(mask, k, w=None):
        idx = np.where(mask)[0]
        if not len(idx) or k <= 0:
            return
        w = np.ones(len(idx)) if w is None else w[idx]
        got = 0
        for i in rng.choice(idx, size=len(idx), replace=False, p=w / w.sum()):
            if all(abs(starts[i] - c) >= clip_s for c in chosen):
                chosen.append(starts[i])
                got += 1
                if got == k:
                    return

    k_serve = int(round(n * min(serve_share, rally_share)))
    take(in_serve, k_serve, weights)
    take(in_rally & ~in_serve, int(round(n * rally_share)) - len(chosen), weights)
    take(in_dead, n - len(chosen))
    return sorted(int(round(c * fps)) for c in chosen)


def _miss_share_from_cache(video):
    from .config import Config
    from .signals import ball_cache_path
    path = ball_cache_path(video, Config())
    if not os.path.exists(path):
        return None
    z = np.load(path)
    bt, miss = z["bt"], np.isnan(z["bx"])

    def share(s, e):
        m = miss[(bt >= s) & (bt < e)]
        return float(m.mean()) if len(m) else 0.0
    return share


# ---------------------------------------------------------------- labels

def interpolate(clicks, frames):
    """clicks: {frame: (x, y, vis)}; frames: the clip's frame numbers. Returns {frame: (x, y, vis, src)}."""
    out = {f: (*clicks[f], "click") for f in frames if f in clicks}
    keys = sorted(f for f in frames if f in clicks)
    for a, b in zip(keys, keys[1:]):
        (xa, ya, va), (xb, yb, vb) = clicks[a], clicks[b]
        if va != vb or (va == VISIBLE and b - a > MAX_INTERP):
            continue
        for f in range(a + 1, b):
            r = (f - a) / (b - a)
            out[f] = (xa + r * (xb - xa), ya + r * (yb - ya), va, "interp") if va == VISIBLE \
                else (np.nan, np.nan, va, "interp")
    return out


def load_ball_labels(path):
    """-> {frame: (x, y, vis, src)} (only clicked frames are needed to rebuild the rest)."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {int(r["frame"]): (float(r["x"]) if r["x"] else np.nan, float(r["y"]) if r["y"] else np.nan,
                                  int(r["vis"]), r["src"]) for r in csv.DictReader(f)}


def save_ball_labels(path, labels, fps):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "x", "y", "vis", "src"])
        for fr in sorted(labels):
            x, y, v, src = labels[fr]
            ok = v == VISIBLE
            w.writerow([fr, f"{fr / fps:.3f}", f"{x:.1f}" if ok else "", f"{y:.1f}" if ok else "", v, src])
    os.replace(tmp, path)


# ---------------------------------------------------------------- UI

def _load_clip(cap, start, n):
    """Frames start-2 .. start+n-1 (the 2 before feed the motion view)."""
    first = max(0, start - 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames = {}
    for i in range(first, start + n):
        ok, f = cap.read()
        if not ok:
            break
        frames[i] = f
    return frames


def _far_box(calib, size, air_px=250, margin=120):
    """Native-px crop (x0, y0, x1, y1) from above the far baseline to just past the net."""
    from .court.reference import CourtReference
    H = np.array(calib["homography"])
    ref = CourtReference()
    pts = [ref.baseline_top[0], ref.baseline_top[1], ref.net[0], ref.net[1]]
    p = np.array([(H @ [x, y, 1.0])[:2] / (H @ [x, y, 1.0])[2] for x, y in pts])
    w, h = size
    x0, x1 = max(0, int(p[:, 0].min() - margin)), min(w, int(p[:, 0].max() + margin))
    y0, y1 = max(0, int(p[:, 1].min() - air_px)), min(h, int(p[:, 1].max() + margin))
    return x0, y0, x1, y1


def run(video, rally_labels=None, out=None, n_clips=20, court_id=None, seed=0, test=False):
    """test=True: a ball *test* video; clips are picked without looking at where the old tracker misses."""
    from .label import labels_path, load_labels
    path = out or ball_labels_path(video)
    clips_path = os.path.splitext(path)[0] + ".clips.json"
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    clip_n = int(round(CLIP_S * fps))

    if os.path.exists(clips_path):
        with open(clips_path) as f:
            starts = json.load(f)["starts"]
    else:
        lp = rally_labels or next((p for p in (os.path.join(ROOT, "labels", f"{video_stem(video)}.csv"),
                                               labels_path(video)) if os.path.exists(p)), None)
        rallies = load_labels(lp, "rally") if lp else []
        warm = load_labels(lp, "warmup") if lp else []
        print(f"rally labels: {lp or 'none (clips spread evenly)'}")
        miss = None if test else _miss_share_from_cache(video)
        starts = pick_clips(n_frames / fps, fps, rallies, warm, miss, n_clips, seed=seed)
        os.makedirs(os.path.dirname(clips_path), exist_ok=True)
        with open(clips_path, "w") as f:
            json.dump({"video": os.path.relpath(video, ROOT), "fps": fps, "clip_frames": clip_n, "starts": starts,
                       "rally_labels": lp and os.path.relpath(lp, ROOT), "test": test}, f, indent=1)
    if not starts:
        raise SystemExit("no clips to label")

    labels = load_ball_labels(path)
    clicks = {f: v[:3] for f, v in labels.items() if v[3] == "click"}
    far = None
    if court_id:
        from . import calibrate as cal
        far = _far_box(cal.load(court_id), (W, H))

    def clip_frames(c):
        return list(range(starts[c], min(n_frames, starts[c] + clip_n)))

    def rebuild():
        labels.clear()
        for c in range(len(starts)):
            labels.update(interpolate(clicks, clip_frames(c)))

    rebuild()
    # resume at the first clip that still has unlabelled frames
    ci = next((c for c in range(len(starts)) if not all(f in labels for f in clip_frames(c))), 0)
    frames, fi = _load_clip(cap, starts[ci], clip_n), 0
    motion, zoom, playing, undo, mouse = False, False, False, [], [None]
    win = "autocut label-ball"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    def geometry():
        """(x0, y0, scale) mapping native px -> view px."""
        if zoom and far:
            x0, y0, x1, y1 = far
            return x0, y0, VIEW_W / (x1 - x0)
        return 0, 0, VIEW_W / W

    def on_mouse(ev, x, y, flags, _):
        x0, y0, s = geometry()
        nx, ny = x0 + x / s, y0 + y / s
        mouse[0] = (nx, ny)
        if ev == cv2.EVENT_LBUTTONDOWN:
            set_click((nx, ny, VISIBLE))

    def set_click(v):
        fr = clip_frames(ci)[fi]
        undo.append((fr, clicks.get(fr)))
        if v is None:
            clicks.pop(fr, None)
        else:
            clicks[fr] = v
        for f in clip_frames(ci):
            labels.pop(f, None)
        labels.update(interpolate(clicks, clip_frames(ci)))

    cv2.setMouseCallback(win, on_mouse)

    while True:
        fl = clip_frames(ci)
        fr = fl[fi]
        img = frames.get(fr)
        if img is None:
            img = np.zeros((H, W, 3), np.uint8)
        if motion and fr - 2 in frames:
            d = cv2.absdiff(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.cvtColor(frames[fr - 2], cv2.COLOR_BGR2GRAY))
            img = cv2.cvtColor(cv2.convertScaleAbs(d, alpha=4.0), cv2.COLOR_GRAY2BGR)
        x0, y0, s = geometry()
        crop = img[y0:, x0:] if not (zoom and far) else img[far[1]:far[3], far[0]:far[2]]
        view = cv2.resize(crop, (VIEW_W, round(crop.shape[0] * s)), interpolation=cv2.INTER_LINEAR)

        def to_view(x, y):
            return int(round((x - x0) * s)), int(round((y - y0) * s))

        # trail of the previous few labelled positions, then this frame's label
        for f in range(fr - 6, fr):
            v = labels.get(f)
            if v and v[2] == VISIBLE:
                cv2.circle(view, to_view(v[0], v[1]), 2, (255, 160, 0), -1)
        cur = labels.get(fr)
        if cur and cur[2] == VISIBLE:
            col = (0, 255, 0) if cur[3] == "click" else (0, 220, 255)
            cv2.circle(view, to_view(cur[0], cur[1]), max(6, int(4 * s)), col, 1)

        # magnifier next to the mouse
        if mouse[0] is not None:
            mx, my = mouse[0]
            r = MAG_SRC // 2
            ax, ay = int(np.clip(mx - r, 0, W - MAG_SRC)), int(np.clip(my - r, 0, H - MAG_SRC))
            mag = cv2.resize(img[ay:ay + MAG_SRC, ax:ax + MAG_SRC], (MAG_SRC * MAG_ZOOM,) * 2,
                             interpolation=cv2.INTER_NEAREST)
            c = (int((mx - ax) * MAG_ZOOM), int((my - ay) * MAG_ZOOM))
            cv2.line(mag, (c[0] - 8, c[1]), (c[0] + 8, c[1]), (0, 0, 255), 1)
            cv2.line(mag, (c[0], c[1] - 8), (c[0], c[1] + 8), (0, 0, 255), 1)
            vx, vy = to_view(mx, my)
            m = mag.shape[0]
            px = vx + 30 if vx + 30 + m < view.shape[1] else vx - 30 - m
            py = int(np.clip(vy - m // 2, 0, max(0, view.shape[0] - m)))
            if 0 <= px and py + m <= view.shape[0]:
                view[py:py + m, px:px + m] = mag
                cv2.rectangle(view, (px, py), (px + m - 1, py + m - 1), (255, 255, 255), 1)

        # status
        done = sum(f in labels for f in fl)
        state = {None: "-", NONE: "no ball", VISIBLE: "ball", UNSURE: "unsure"}[cur[2] if cur else None]
        src = f" ({cur[3]})" if cur else ""
        n_done = sum(all(f in labels for f in clip_frames(c)) for c in range(len(starts)))
        bar = view.copy()
        cv2.rectangle(bar, (0, 0), (view.shape[1], 82), (0, 0, 0), -1)
        view = cv2.addWeighted(bar, 0.6, view, 0.4, 0)
        status = (f"clip {ci + 1}/{len(starts)}  frame {fi + 1}/{len(fl)}  t={fr / fps:.2f}s   "
                  f"this frame: {state}{src}   clip labelled {done}/{len(fl)}   clips complete {n_done}"
                  + ("   MOTION" if motion else "") + ("   FAR ZOOM" if zoom and far else ""))
        cv2.putText(view, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        for i, line in enumerate(HELP):
            cv2.putText(view, line, (10, 48 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1)
        # frame strip: green clicked, yellow filled, grey none, red unsure, dark unlabelled
        h = view.shape[0]
        cw = view.shape[1] / len(fl)
        for i, f in enumerate(fl):
            v = labels.get(f)
            col = (50, 50, 50) if v is None else (0, 0, 220) if v[2] == UNSURE else (130, 130, 130) if v[2] == NONE \
                else (0, 200, 0) if v[3] == "click" else (0, 220, 255)
            cv2.rectangle(view, (int(i * cw), h - 12), (int((i + 1) * cw) - 1, h), col, -1)
        cv2.rectangle(view, (int(fi * cw), h - 18), (int((fi + 1) * cw) - 1, h), (255, 255, 255), 1)
        cv2.imshow(win, view)

        key = cv2.waitKeyEx(int(2000 / fps) if playing else 30)
        ch = chr(key & 0xFF).lower() if 0 <= key < 256 else ""
        if playing and key == -1:
            fi = (fi + 1) % len(fl)
            continue
        if key == -1:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue
        new_clip = None
        if ch == "q":
            break
        elif ch == " ":
            playing = not playing
        elif ch == "n":
            set_click((np.nan, np.nan, NONE))
        elif ch == "o":
            set_click((np.nan, np.nan, UNSURE))
        elif ch == "x":
            set_click(None)
        elif ch == "a" and all(clicks[f][2] == NONE for f in fl if f in clicks):
            for f in (fl[0], fl[-1]):
                undo.append((f, clicks.get(f)))
                clicks[f] = (np.nan, np.nan, NONE)
            labels.update(interpolate(clicks, fl))
        elif ch == "u" and undo:
            f, prev = undo.pop()
            if prev is None:
                clicks.pop(f, None)
            else:
                clicks[f] = prev
            rebuild()
        elif ch == "m":
            motion = not motion
        elif ch == "z":
            zoom = not zoom
        elif ch == ",":
            fi = max(0, fi - 1)
        elif ch == ".":
            fi = min(len(fl) - 1, fi + 1)
        elif ch == "g":
            gap = next((i for i in list(range(fi + 1, len(fl))) + list(range(fi + 1)) if fl[i] not in labels), None)
            if gap is not None:
                fi = gap
            else:
                new_clip = next((c for c in list(range(ci + 1, len(starts))) + list(range(ci))
                                 if not all(f in labels for f in clip_frames(c))), None)
        elif ch == "[":
            new_clip = max(0, ci - 1)
        elif ch == "]":
            new_clip = min(len(starts) - 1, ci + 1)
        if new_clip is not None and new_clip != ci:
            save_ball_labels(path, labels, fps)
            ci, fi, playing = new_clip, 0, False
            frames = _load_clip(cap, starts[ci], clip_n)
    save_ball_labels(path, labels, fps)
    cap.release()
    cv2.destroyAllWindows()
    n_vis = sum(v[2] == VISIBLE for v in labels.values())
    print(f"{len(labels)} frames labelled ({n_vis} with the ball) saved to {path}")
