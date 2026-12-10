import numpy as np
import torch

from autocut import ballnet, student
from autocut import calibrate as cal
from autocut.activity.ball import ball_area_mask
from autocut.config import Config


def test_ballnet_shapes_and_peak():
    out = ballnet.BallNet().eval()(torch.zeros(1, 9, 64, 96))
    assert out.shape == (1, 1, 32, 48)
    heat, mask = np.zeros((10, 20), np.float32), np.ones((10, 20), np.float32)
    assert ballnet.peak(heat, mask, 0.4, 100) is None
    heat[4, 6] = 0.9
    x, y, s = ballnet.peak(heat, mask, 0.4, 100)
    assert (x, y, s) == (12.5, 108.5, np.float32(0.9).item())
    mask[4, 6] = 0  # outside the ball area: not a detection
    assert ballnet.peak(heat, mask, 0.4, 100) is None


def test_geometry_court1():
    calib = cal.load("court1-pos1")
    assert ballnet.geometry(calib, ball_area_mask(calib, Config())) == (104, 976, 485.0)


def test_windowed_and_intersect():
    z = np.arange(20, dtype=float).reshape(10, 2)
    assert student.windowed(z, 1.0).shape == (10, 12)
    assert student.intersect([(0, 10), (20, 30)], [(5, 25)]) == [(5, 10), (20, 25)]


def chunk(rng, n=200, play=None):
    t = np.arange(n) / student.FPS
    y = (np.sin(t / 5) > 0).astype(int) if play is None else play
    f = rng.normal(size=(n, 10, 8)).astype(np.float32) + y[:, None, None]
    extra = np.column_stack([y + rng.normal(scale=0.5, size=n), rng.normal(size=n)])
    return {"t": t, "f": f, "extra": extra, "y": y, "dur": n / student.FPS}


def test_student_fit_predict_save_load(tmp_path):
    rng = np.random.default_rng(0)
    m = student.Student(n_pca=4).fit([chunk(rng), chunk(rng)])
    test = chunk(rng)
    p = m.prob(test)
    assert p.shape == (200,) and ((p > 0.5) == test["y"]).mean() > 0.9
    segs = student.segments_of(test, p)
    assert segs and all(b > a for a, b in segs)
    path = str(tmp_path / "s.joblib")
    student.save(m, ["a", "b"], path)
    back = student.load(path)
    assert back["trained_on"] == ["a", "b"] and np.allclose(back["student"].prob(test), p)


def test_run_defaults_to_combined():
    from autocut.cli import main
    import autocut.cli as cli
    seen = {}
    orig = cli.cmd_run
    cli.cmd_run = lambda a: seen.update(method=a.method)
    try:
        # the parser binds cmd_run at build time, so patch before main builds it
        main(["run", "x.mp4", "--court-id", "c", "--segments-only"])
    finally:
        cli.cmd_run = orig
    assert seen["method"] == "combined"
