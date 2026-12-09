from autocut.label import (frames_to_spans, load_labels, load_rows, next_suggestion, save_labels, split_todo,
                           suggestion_at)


def test_labels_roundtrip_sorted(tmp_path):
    p = tmp_path / "x.csv"
    save_labels(str(p), [(30.0, 41.256), (5.5, 12.0), (0.0, 4.0, "warmup")])
    assert load_labels(str(p)) == [(5.5, 12.0), (30.0, 41.26)]
    assert load_labels(str(p), kind="warmup") == [(0.0, 4.0)]
    assert load_labels(str(tmp_path / "missing.csv")) == []


def test_new_kinds_and_src_column(tmp_path):
    p = tmp_path / "x.csv"
    save_labels(str(p), [(5.0, 12.0, "rally", "reviewed"), (13.0, 18.0, "passing"), (6.0, 6.0, "serve")])
    assert load_rows(str(p)) == [(5.0, 12.0, "rally", "reviewed"), (6.0, 6.0, "serve", "human"),
                                 (13.0, 18.0, "passing", "human")]
    assert load_labels(str(p)) == [(5.0, 12.0)]
    assert load_labels(str(p), "passing") == [(13.0, 18.0)]


def test_old_files_without_src_still_load(tmp_path):
    p = tmp_path / "old.csv"
    p.write_text("start,end,kind\n1.00,2.00,rally\n3.00,4.00,warmup\n")
    assert load_rows(str(p)) == [(1.0, 2.0, "rally", "human"), (3.0, 4.0, "warmup", "human")]


def test_frames_to_spans_merges_kept_seconds():
    times = [0, 1, 2, 3, 4, 7, 8, 20]
    labels = ["ready", "play", "dead", "play", "play", "play", "ready", "dead"]
    assert frames_to_spans(times, labels) == [(0, 2, "rally"), (3, 5, "rally"), (7, 9, "rally")]


def test_review_helpers():
    todo = [(10.0, 20.0, "rally"), (40.0, 50.0, "rally")]
    assert suggestion_at(todo, 20.5) == (10.0, 20.0, "rally")
    assert suggestion_at(todo, 30.0) is None
    assert next_suggestion(todo, 0.0) == (10.0, 20.0, "rally")
    assert next_suggestion(todo, 8.0) == (40.0, 50.0, "rally")   # already parked 2 s before the first
    assert next_suggestion(todo, 45.0) == (10.0, 20.0, "rally")  # wraps around
    hit, rest = split_todo(todo, (18.0, 25.0, "rally", "human"))
    assert hit == [(10.0, 20.0, "rally")] and rest == [(40.0, 50.0, "rally")]


def test_labels_path_names_recorder_chunks_by_recording():
    from autocut.label import labels_path
    assert labels_path("video_data/court1-pos1_20261205-123328:/chunk-0005.mp4").endswith(
        "labels/court1-pos1_20261205-123328_chunk-0005.csv")
