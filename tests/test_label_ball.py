import numpy as np

from autocut.label_ball import (CLIP_S, MAX_INTERP, NONE, UNSURE, VISIBLE, interpolate, load_ball_labels,
                                pick_clips, save_ball_labels, video_stem)


def test_interpolate_fills_between_matching_clicks_only():
    frames = list(range(100, 160))
    clicks = {100: (10.0, 20.0, VISIBLE), 110: (30.0, 40.0, VISIBLE),          # straight line
              120: (np.nan, np.nan, NONE), 125: (np.nan, np.nan, NONE),        # no ball run
              130: (5.0, 5.0, VISIBLE), 130 + MAX_INTERP + 1: (9.0, 9.0, VISIBLE)}  # too far apart
    got = interpolate(clicks, frames)
    assert got[100] == (10.0, 20.0, VISIBLE, "click")
    x, y, v, src = got[105]
    assert (x, y, v, src) == (20.0, 30.0, VISIBLE, "interp")
    assert all(got[f][2] == NONE and got[f][3] == "interp" for f in range(121, 125))
    assert all(f not in got for f in range(111, 120))          # visible -> none: left for the user
    assert all(f not in got for f in range(131, 130 + MAX_INTERP + 1))
    assert 99 not in got and 159 not in got


def test_pick_clips_seeded_inside_video_and_mixed():
    fps, dur = 30.0, 600.0
    rallies = [(s, s + 12.0) for s in np.arange(10, 580, 40)]
    a = pick_clips(dur, fps, rallies, n=20, seed=1)
    assert a == pick_clips(dur, fps, rallies, n=20, seed=1)
    assert len(a) == 20 and all(0 <= f and f / fps + CLIP_S <= dur for f in a)
    assert all(b - a_ >= CLIP_S * fps for a_, b in zip(a, a[1:]))
    inside = [any(s <= f / fps and f / fps + CLIP_S <= e for s, e in rallies) for f in a]
    assert sum(inside) == 14
    # dead clips stay 1 s away from any rally
    for f, r in zip(a, inside):
        if not r:
            t = f / fps
            assert all(t + CLIP_S < s - 1.0 or t > e + 1.0 for s, e in rallies)


def test_pick_clips_prefers_rallies_where_tracker_misses():
    fps, dur = 30.0, 600.0
    rallies = [(10.0, 290.0), (310.0, 590.0)]
    miss = lambda s, e: 1.0 if s >= 310 else 0.0
    a = pick_clips(dur, fps, rallies, miss_share=miss, n=20, rally_share=1.0, seed=0)
    assert sum(f / fps >= 310 for f in a) > 12


def test_ball_labels_roundtrip(tmp_path):
    p = str(tmp_path / "b" / "x.csv")
    lab = {5: (100.25, 200.0, VISIBLE, "click"), 6: (np.nan, np.nan, NONE, "interp"),
           7: (np.nan, np.nan, UNSURE, "click")}
    save_ball_labels(p, lab, 30.0)
    got = load_ball_labels(p)
    assert abs(got[5][0] - 100.25) <= 0.05 and got[5][1:] == (200.0, VISIBLE, "click")
    assert got[6][2:] == (NONE, "interp") and np.isnan(got[6][0])
    assert got[7][2:] == (UNSURE, "click")


def test_video_stem_prefixes_recorder_chunks():
    assert video_stem("video_data/court1-pos1_20261205-120056:/chunk-0001.mp4") == "court1-pos1_20261205-120056_chunk-0001"
    assert video_stem("clips/VID_1.mp4") == "VID_1"


def test_pick_clips_takes_serve_moments_and_prefers_short_points():
    fps, dur = 30.0, 600.0
    long_r = [(s, s + 15.0) for s in np.arange(10, 300, 30)]
    short_r = [(s, s + 4.0) for s in np.arange(310, 590, 30)]
    rallies = long_r + short_r
    a = pick_clips(dur, fps, rallies, n=20, seed=0)
    host = [next((s for s, e in rallies if s <= f / fps and f / fps + CLIP_S <= e), None) for f in a]
    at_serve = [h is not None and 0.5 <= f / fps - h <= 3.5 for f, h in zip(a, host)]
    assert sum(at_serve) >= 6
    # short points get more clips than they would without the boost
    def n_short(w):
        return sum(sum(any(s <= f / fps and f / fps + CLIP_S <= e for s, e in short_r)
                       for f in pick_clips(dur, fps, rallies, n=20, seed=k, short_weight=w)) for k in range(5))
    assert n_short(3.0) > n_short(1.0)
