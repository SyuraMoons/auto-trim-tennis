"""Rule-based segmenter: needs only the court calibration, no training on the venue.

1. Rallies: a moving ball inside the ball area is seen often (density over `ball_win_s`, with hysteresis).
2. Pre-serve: each rally start is extended back while the serve setup holds: someone standing still at each
   baseline (server and receiver), up to `preserve_max_s`.
   A ball span is dropped when it holds fewer than `ball_fast_min` shot-speed balls (balls rolled or fed back
   to the server between points move slower than rally shots), unless a serve setup of `setup_protect_s` or
   more leads into it (a real point the tracker barely saw).
3. A serve setup lasting `setup_alone_s` or more is kept even when no ball is seen (a point the ball tracker
   missed completely: aces, faults, quick errors). Setup dropouts up to `preserve_gap_s` are bridged first, as in
   step 2: the person detector loses a still player for a sample every few seconds.
4. Pad, then merge close segments.

Court coordinates are metres, origin at the court centre, +y towards the near baseline (see activity/persons.py).
"""
import numpy as np
from scipy.ndimage import uniform_filter1d

from .court.reference import CourtReference, UNITS_PER_M
from .segment import merge, runs
from .signals import people_lists

ref = CourtReference()
BASELINE_M = (ref.baseline_bottom[0][1] - ref.net[0][1]) / UNITS_PER_M  # 11.885


def moving_ball(sig, mask, cfg):
    """Per ball sample: a ball inside the ball area that is not sitting still (still = a resting ball, a light)."""
    bt, bx, by = sig["bt"], sig["bx"], sig["by"]
    h, w = mask.shape
    ok = ~np.isnan(bx)
    xi = np.clip(np.nan_to_num(bx).astype(int), 0, w - 1)
    yi = np.clip(np.nan_to_num(by).astype(int), 0, h - 1)
    inside = ok & (mask[yi, xi] > 0)
    keep = inside.copy()
    step = float(np.median(np.diff(bt))) if len(bt) > 1 else 1.0
    lo, hi = max(1, int(np.ceil(0.25 / step))), max(1, int(np.floor(1.0 / step)))
    for k in range(lo, hi + 1):
        for a, b in ((slice(k, None), slice(None, -k)), (slice(None, -k), slice(k, None))):
            same = inside[a] & inside[b] & (np.hypot(bx[a] - bx[b], by[a] - by[b]) < cfg.ball_static_px)
            keep[a] &= ~same
    return keep


def ball_speed(sig, homography):
    """Per ball sample: speed in m/s, from the ground-plane projection of the nearest detections within 0.6 s.
    A ball in the air projects too far away, so this is rough; NaN when no neighbour is detected."""
    bt, bx, by = sig["bt"], sig["bx"], sig["by"]
    p = np.linalg.inv(np.asarray(homography, float)) @ np.vstack([np.nan_to_num(bx), np.nan_to_num(by), np.ones(len(bt))])
    cx, cy = p[:2] / p[2] / UNITS_PER_M
    ok = ~np.isnan(bx)
    v = np.full(len(bt), np.nan)
    for k in (1, 2):
        for a, b in ((slice(k, None), slice(None, -k)), (slice(None, -k), slice(k, None))):
            dt = np.abs(bt[a] - bt[b])
            good = ok[a] & ok[b] & (dt <= 0.6) & (dt > 0)
            sp = np.where(good, np.hypot(cx[a] - cx[b], cy[a] - cy[b]) / np.where(dt > 0, dt, 1), np.nan)
            v[a] = np.fmax(v[a], sp)
    return v


def rally_spans(sig, mask, cfg):
    bt = sig["bt"]
    if len(bt) < 2:
        return [], bt, np.zeros(len(bt))
    step = float(np.median(np.diff(bt)))
    dens = uniform_filter1d(moving_ball(sig, mask, cfg).astype(float), max(1, int(round(cfg.ball_win_s / step))))
    on, active = np.zeros(len(bt), bool), False
    for i, d in enumerate(dens):
        active = d >= cfg.ball_on if not active else d >= cfg.ball_off
        on[i] = active
    return [(s, e) for s, e in runs(bt, on) if e - s >= cfg.ball_min_s], bt, dens


def _clutter_cells(people, cfg):
    """0.5 m cells occupied in more than `clutter_share` of samples: benches, bags, a seated spectator."""
    counts = {}
    for ps in people:
        for c in {(round(x * 2), round(y * 2)) for x, y in ps}:
            counts[c] = counts.get(c, 0) + 1
    n = max(1, len(people))
    bad = {c for c, k in counts.items() if k / n > cfg.clutter_share}
    return {(cx + dx, cy + dy) for cx, cy in bad for dx in (-1, 0, 1) for dy in (-1, 0, 1)}


def players(sig, cfg):
    """Per person sample: positions of likely players (clutter and far-off-court people dropped)."""
    people = people_lists(sig)
    bad = _clutter_cells(people, cfg)
    return [[(x, y) for x, y in ps if abs(x) <= cfg.player_max_x_m and (round(x * 2), round(y * 2)) not in bad]
            for ps in people]


def serve_setup(sig, cfg):
    """Per person sample: someone standing still near each baseline (server and receiver)."""
    pt, pl = sig["pt"], players(sig, cfg)
    if len(pt) < 2:
        return np.zeros(len(pt), bool)
    lag = max(1, int(round(1.0 / float(np.median(np.diff(pt))))))
    band = cfg.baseline_band_m

    def still_at(i, near):
        for x, y in pl[i]:
            if abs(abs(y) - BASELINE_M) <= band and (y > 0) == near:
                prev = pl[i - lag] if i >= lag else []
                if any(np.hypot(x - px, y - py) < cfg.still_m for px, py in prev):
                    return True
        return False

    return np.array([still_at(i, True) and still_at(i, False) for i in range(len(pt))])


def extend_over_setup(spans, pt, setup, cfg):
    """Move each rally start back over a contiguous serve setup that runs into it."""
    out = []
    for s, e in spans:
        start, last_ok = s, s
        for i in np.where(pt < s)[0][::-1]:
            if s - pt[i] > cfg.preserve_max_s or last_ok - pt[i] > cfg.preserve_gap_s:
                break
            if setup[i]:
                start, last_ok = pt[i], pt[i]
        out.append((start, e))
    return out


def rule_segments(sig, ball, mask, duration, cfg, homography=None):
    """Returns (segments, debug dict). Without the homography the fast-ball check is skipped."""
    spans, bt, dens = rally_spans(ball, mask, cfg)
    setup = serve_setup(sig, cfg)
    ext = extend_over_setup(spans, sig["pt"], setup, cfg)
    if homography is not None and cfg.ball_fast_min > 0:
        fast = moving_ball(ball, mask, cfg) & (ball_speed(ball, homography) >= cfg.ball_fast_mps)
        ext = [(s2, e2) for (s, e), (s2, e2) in zip(spans, ext)
               if (fast & (bt >= s) & (bt <= e)).sum() >= cfg.ball_fast_min or s - s2 >= cfg.setup_protect_s]
    if cfg.setup_alone_s > 0:
        ext += [(s, e) for s, e in merge(runs(sig["pt"], setup), cfg.preserve_gap_s) if e - s >= cfg.setup_alone_s]
    segs = sorted((max(0.0, s - cfg.pad_pre_s), min(duration, e + cfg.rule_pad_post_s)) for s, e in ext)
    return merge(segs, cfg.rule_merge_gap_s), {"rallies": spans, "extended": ext, "bt": bt, "density": dens,
                                               "setup": setup}
