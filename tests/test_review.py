import json
import threading
import urllib.error
import urllib.request

import pytest

from autocut.label import save_labels
from autocut.review import build_data, make_server, parse_segment_arg, point_status

SEGS = [(0.0, 5.0), (20.0, 40.0), (63.0, 80.0)]


def test_point_status():
    assert point_status((22, 30), SEGS, 100)["status"] == "ok"
    clipped = point_status((60, 70), SEGS, 100)
    assert clipped["status"] == "clipped" and clipped["text"] == "start cut 3.0 s"
    assert point_status((45, 55), SEGS, 100)["status"] == "missed"
    assert point_status((95, 99.8), SEGS, 100)["status"] == "edge"
    assert point_status((30, 50), SEGS, 100)["status"] == "partial"


def test_parse_segment_arg():
    assert parse_segment_arg("out/a.segments.json") == ("out/a.segments.json", "a")
    assert parse_segment_arg("out/a.segments.json=today") == ("out/a.segments.json", "today")


def test_build_data(tmp_path):
    lab = tmp_path / "l.csv"
    save_labels(str(lab), [(22, 30, "rally"), (45, 55, "rally"), (18, 22, "warmup"), (8, 12, "passing")])
    seg = tmp_path / "x.segments.json"
    seg.write_text(json.dumps({"segments": SEGS}))
    d = build_data("v.mp4", str(lab), [f"{seg}=new"], 100.0)
    assert [l["kind"] for l in d["labels"]] == ["passing", "warmup", "rally", "rally"]
    assert d["versions"][0]["name"] == "new" and d["versions"][0]["summary"]["missed"] == 1
    assert [p["versions"][0]["status"] for p in d["points"]] == ["ok", "missed"]
    assert build_data("v.mp4", str(tmp_path / "none.csv"), [str(seg)], 100.0)["points"] == []


@pytest.fixture
def server(tmp_path):
    video, page = tmp_path / "v.mp4", tmp_path / "p.html"
    video.write_bytes(bytes(range(100)))
    page.write_text("<html>page</html>")
    srv = make_server(str(video), {"hello": 1}, 0, str(page))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {})) as r:
        return r.status, r.headers, r.read()


def test_server_range_and_paths(server):
    code, h, body = get(server + "/video", {"Range": "bytes=10-19"})
    assert code == 206 and body == bytes(range(10, 20)) and h["Content-Range"] == "bytes 10-19/100"
    code, h, body = get(server + "/video")
    assert code == 200 and body == bytes(range(100)) and h["Accept-Ranges"] == "bytes"
    code, _, body = get(server + "/video", {"Range": "bytes=95-"})
    assert code == 206 and body == bytes(range(95, 100))
    assert json.loads(get(server + "/data.json")[2]) == {"hello": 1}
    assert b"page" in get(server + "/")[2]
    for bad in ("/../labels", "/review.py", "/video/../x"):
        with pytest.raises(urllib.error.HTTPError) as e:
            get(server + bad)
        assert e.value.code == 404


def test_clean_segments():
    from autocut.review import clean_segments
    assert clean_segments([[5, 8], [-1, 2], [7, 12], [90, 120], [50, 50.01]], 100) == [(0.0, 2), (5, 12), (90, 100)]
    for bad in ("x", [[1]], [["a", 2]], [{"s": 1}]):
        with pytest.raises(ValueError):
            clean_segments(bad, 100)


def post(url, body, headers=None):
    h = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=h, method="POST")
    with urllib.request.urlopen(req) as r:
        return r.status, json.loads(r.read())


@pytest.fixture
def edit_server(tmp_path):
    from autocut.review import Exporter
    video, page = tmp_path / "v.mp4", tmp_path / "p.html"
    video.write_bytes(b"0" * 10)
    page.write_text("<html></html>")
    edit_file = tmp_path / "e" / "x_edited.segments.json"
    rendered = []
    data = {"duration": 100.0, "_rallies": [(22, 30), (45, 55)], "_warmups": [], "video": str(video),
            "edit": {"file": str(edit_file), "video_out": str(tmp_path / "e" / "x_edited.mp4")}}
    exporter = Exporter(str(video), False, render_fn=lambda src, segs, dst, has_audio: rendered.append((segs, dst)))
    srv = make_server(str(video), data, 0, str(page), exporter)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", edit_file, rendered, exporter
    srv.shutdown()
    srv.server_close()


def test_score_save_export(edit_server):
    url, edit_file, rendered, exporter = edit_server
    code, r = post(url + "/score", {"segments": [[20, 40]]})
    assert code == 200 and r["summary"]["missed"] == 1 and [s["status"] for s in r["statuses"]] == ["ok", "missed"]
    code, r = post(url + "/save", {"segments": [[20, 40], [44, 56]], "from": "today"})
    saved = json.loads(edit_file.read_text())
    assert saved["segments"] == [[20, 40], [44, 56]] and saved["edited_from"] == "today" and saved["output_s"] == 32
    code, r = post(url + "/export", {"segments": [[20, 40]]})
    assert code == 200 and r["started"]
    for _ in range(100):
        if exporter.state["state"] == "done":
            break
        threading.Event().wait(0.02)
    assert exporter.state["state"] == "done" and rendered == [([(20, 40)], str(edit_file.parent / "x_edited.mp4"))]
    assert json.loads(get(url + "/export-status")[2])["state"] == "done"


def test_post_refuses_other_sites_and_bad_input(edit_server):
    url = edit_server[0]
    with pytest.raises(urllib.error.HTTPError) as e:
        post(url + "/save", {"segments": [[1, 2]]}, {"Origin": "https://evil.example"})
    assert e.value.code == 403
    with pytest.raises(urllib.error.HTTPError) as e:
        post(url + "/save", {"segments": "nope"})
    assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as e:
        post(url + "/export", {"segments": []})
    assert e.value.code == 400


def test_reload_shows_last_save(edit_server):
    url = edit_server[0]
    assert json.loads(get(url + "/data.json")[2])["edit"]["segments"] is None
    post(url + "/save", {"segments": [[1, 3]], "from": "today"})
    edit = json.loads(get(url + "/data.json")[2])["edit"]
    assert edit["segments"] == [[1, 3]] and edit["from"] == "today"
