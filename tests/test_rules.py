import numpy as np

from autocut.config import Config
from autocut.rules import BASELINE_M, extend_over_setup, moving_ball, rule_segments, serve_setup
from autocut.segment import runs

CFG = Config()
MASK = np.zeros((1080, 1920), np.uint8)
MASK[200:1000, 100:1800] = 1


def ball(t, xy):
    """xy: list of (x, y) or None per sample."""
    bx = np.array([p[0] if p else np.nan for p in xy], float)
    by = np.array([p[1] if p else np.nan for p in xy], float)
    return {"bt": np.asarray(t, float), "bx": bx, "by": by, "bpeak": np.where(np.isnan(bx), 0, 200)}


def people(t, per_sample):
    flat = [p for ps in per_sample for p in ps]
    return {"pt": np.asarray(t, float), "pxy": np.array(flat, np.float32).reshape(-1, 2),
            "pcount": np.array([len(ps) for ps in per_sample], np.int32)}


def test_moving_ball_drops_still_and_outside_detections():
    t = np.arange(10) * 0.27
    flying = [(500 + 60 * i, 400 + 20 * i) for i in range(10)]
    resting = [(900, 700)] * 10
    outside = [(1850, 100)] * 10
    assert moving_ball(ball(t, flying), MASK, CFG).all()
    assert not moving_ball(ball(t, resting), MASK, CFG).any()
    assert not moving_ball(ball(t, outside), MASK, CFG).any()


def test_serve_setup_needs_still_players_at_both_baselines_and_ignores_furniture():
    t = np.arange(200) * 0.5
    bench = (5.0, 4.9)   # furniture inside the side margin, there all the time
    setup_at = (t >= 40) & (t < 50)
    both = [[(1.0, BASELINE_M + 0.5), (-1.5, -BASELINE_M), bench] if s else [bench] for s in setup_at]
    one = [[(1.0, BASELINE_M + 0.5), (0.0, -3.0), bench] if s else [bench] for s in setup_at]
    walking = [[(1.0, BASELINE_M), (-6.0 + 0.8 * (i % 15), -BASELINE_M)] if s else [] for i, s in enumerate(setup_at)]
    got = serve_setup(people(t, both), CFG)
    assert got[(t >= 41) & (t < 50)].all() and not got[~setup_at].any()
    assert not serve_setup(people(t, one), CFG).any()
    assert not serve_setup(people(t, walking), CFG).any()
    from autocut.rules import players
    assert all(bench not in ps for ps in players(people(t, both), CFG))


def test_extend_over_setup_goes_back_to_setup_start_but_not_past_the_cap():
    pt = np.arange(0, 60, 0.5)
    start = 30.0 - (CFG.preserve_max_s // 2) * 2      # a setup shorter than the cap
    setup = (pt >= start) & (pt < 30)
    assert extend_over_setup([(30.0, 40.0)], pt, setup, CFG) == [(start, 40.0)]
    long_setup = pt < 30
    (s, _), = extend_over_setup([(30.0, 40.0)], pt, long_setup, CFG)
    assert s >= 30.0 - CFG.preserve_max_s
    assert extend_over_setup([(30.0, 40.0)], pt, np.zeros(len(pt), bool), CFG) == [(30.0, 40.0)]


def test_rule_segments_keeps_rally_and_its_serve_setup_only():
    dur = 120.0
    bt = np.arange(0, dur, 8 / 30)
    xy = [(400 + (i % 12) * 100, 300 + (i % 5) * 80) if 60 <= tt < 75 else None for i, tt in enumerate(bt)]
    pt = np.arange(0, dur, 0.5)
    setup = [[(0.5, BASELINE_M), (-0.5, -BASELINE_M)] if 50 <= tt < 60 else [(3.0, 2.0)] for tt in pt]
    segs, dbg = rule_segments(people(pt, setup), ball(bt, xy), MASK, dur, CFG)
    assert len(segs) == 1
    s, e = segs[0]
    assert 48 <= s <= 52 and 75 <= e <= 79


def test_long_serve_setup_is_kept_even_without_a_ball():
    from dataclasses import replace
    dur = 120.0
    bt = np.arange(0, dur, 8 / 30)
    no_ball = ball(bt, [None] * len(bt))
    pt = np.arange(0, dur, 0.5)
    at_baselines = [(0.5, BASELINE_M), (-0.5, -BASELINE_M)]
    long_setup = [at_baselines if 30 <= tt < 45 else [(3.0, 2.0)] for tt in pt]
    short_setup = [at_baselines if 30 <= tt < 35 else [(3.0, 2.0)] for tt in pt]
    (s, e), = rule_segments(people(pt, long_setup), no_ball, MASK, dur, CFG)[0]
    assert 28 <= s <= 32 and 44 <= e <= 48
    assert rule_segments(people(pt, short_setup), no_ball, MASK, dur, CFG)[0] == []
    assert rule_segments(people(pt, long_setup), no_ball, MASK, dur, replace(CFG, setup_alone_s=0))[0] == []


def test_slow_fed_ball_span_is_dropped_but_fast_rally_is_kept():
    from dataclasses import replace
    from autocut.rules import ball_speed
    H = np.eye(3)                     # 1 image px = 1 court unit = 1 cm
    dur = 120.0
    bt = np.arange(0, dur, 8 / 30)
    # rally 20-30 s: 400 px per sample (~15 m/s); feed 70-80 s: drifts 40 px per sample (~1.5 m/s)
    xy = [(300 + (i % 4) * 400, 500) if 20 <= t < 30 else (200 + 40 * (t - 70) * 30 / 8, 500) if 70 <= t < 80 else None
          for i, t in enumerate(bt)]
    v = ball_speed(ball(bt, xy), H)
    assert np.nanmin(v[(bt >= 20.5) & (bt < 29.5)]) > CFG.ball_fast_mps > np.nanmax(v[(bt >= 70.5) & (bt < 79.5)])
    pt = np.arange(0, dur, 0.5)
    nobody = people(pt, [[] for _ in pt])
    segs = rule_segments(nobody, ball(bt, xy), MASK, dur, CFG, H)[0]
    assert len(segs) == 1 and segs[0][0] < 21 and segs[0][1] > 29
    assert len(rule_segments(nobody, ball(bt, xy), MASK, dur, replace(CFG, ball_fast_min=0), H)[0]) == 2
    assert len(rule_segments(nobody, ball(bt, xy), MASK, dur, CFG)[0]) == 2    # no homography -> no check
    # the same slow span right after an 8 s serve setup is a real point the tracker barely saw: kept
    ready = people(pt, [[(0.5, BASELINE_M), (-0.5, -BASELINE_M)] if 62 <= t < 70 else [] for t in pt])
    assert len(rule_segments(ready, ball(bt, xy), MASK, dur, CFG, H)[0]) == 2


def test_setup_alone_bridges_short_dropouts_but_not_real_breaks():
    dur = 120.0
    bt = np.arange(0, dur, 8 / 30)
    no_ball = ball(bt, [None] * len(bt))
    pt = np.arange(0, dur, 0.5)
    at_baselines = [(0.5, BASELINE_M), (-0.5, -BASELINE_M)]
    # a 15 s setup where the detector loses the server for one sample every 4 s: pieces under setup_alone_s
    flicker = [[at_baselines[1]] if 30 <= tt < 45 and round(tt * 2) % 8 == 0
               else at_baselines if 30 <= tt < 45 else [(3.0, 2.0)] for tt in pt]
    assert max(e - s for s, e in runs(pt, serve_setup(people(pt, flicker), CFG))) < CFG.setup_alone_s
    (s, e), = rule_segments(people(pt, flicker), no_ball, MASK, dur, CFG)[0]
    assert 28 <= s <= 32 and 44 <= e <= 48
    # two 7 s setups 4 s apart (players walked off in between) stay two short setups: dropped
    split = [at_baselines if 30 <= tt < 37 or 41 <= tt < 48 else [(3.0, 2.0)] for tt in pt]
    assert rule_segments(people(pt, split), no_ball, MASK, dur, CFG)[0] == []
