import json
import threading
import urllib.error
import urllib.request

import pytest

from autocut.label import save_labels
from types import SimpleNamespace

from autocut.review import (Exporter, build_data, clean_segments, collect, listing, make_server,
                            parse_segment_arg, point_status, result_name)

SEGS = [(0.0, 5.0), (20.0, 40.0), (63.0, 80.0)]


def fake_probe(path):
    return SimpleNamespace(duration=100.0, has_audio=False)


def test_point_status():
    assert point_status((22, 30), SEGS, 100)["status"] == "ok"
    clipped = point_status((60, 70), SEGS, 100)
    assert clipped["status"] == "clipped" and clipped["text"] == "start cut 3.0 s"
    assert point_status((45, 55), SEGS, 100)["status"] == "missed"
    assert point_status((95, 99.8), SEGS, 100)["status"] == "edge"
    assert point_status((30, 50), SEGS, 100)["status"] == "partial"


def test_parse_segment_arg_and_names():
    assert parse_segment_arg("out/a.segments.json") == ("out/a.segments.json", "")
    assert parse_segment_arg("out/a.segments.json=today") == ("out/a.segments.json", "today")
    assert result_name("out/x/clip_1_today_app.segments.json", "/v/clip.mp4") == "Today app"
    assert result_name("out/2_new_combined.segments.json", "/v/clip.mp4") == "New combined"
    assert result_name("out/a.segments.json", "/v/clip.mp4", {"name": "Combined"}) == "Combined"


def write_result(path, video, segs, **extra):
    path.write_text(json.dumps({"video": str(video), "segments": segs, **extra}))


def test_collect_groups_results_by_video(tmp_path):
    a, b = tmp_path / "rec" / "a.mp4", tmp_path / "rec" / "b.mp4"
    a.parent.mkdir()
    a.write_bytes(b"0"), b.write_bytes(b"0")
    res = tmp_path / "res"
    res.mkdir()
    write_result(res / "a_1_today.segments.json", a, SEGS)
    write_result(res / "a_2_combined.segments.json", a, SEGS, name="Combined")
    write_result(res / "b_1_today.segments.json", b, SEGS)
    write_result(res / "gone.segments.json", tmp_path / "gone.mp4", SEGS)
    write_result(res / "a_today_edited.segments.json", a, SEGS)  # an edit, not a result
    entries = collect([str(res)], probe_fn=fake_probe)
    assert [(e["name"], e["group"], [r["name"] for r in e["results"]]) for e in entries] == \
        [("a", "rec", ["Today", "Combined"]), ("b", "rec", ["Today"])]
    assert [e["id"] for e in entries] == [0, 1]
    assert entries[0]["results"][1]["edit_file"].endswith("a_combined_edited.segments.json")
    one = collect([str(a)], [str(res / "a_1_today.segments.json") + "=mine"], probe_fn=fake_probe)
    assert len(one) == 1 and one[0]["results"][0]["name"] == "mine"


def make_entry(tmp_path, rallies=((22, 30), (45, 55)), warmups=((18, 22),), passing=((8, 12),)):
    video = tmp_path / "v.mp4"
    video.write_bytes(bytes(range(100)))
    lab = tmp_path / "l.csv"
    save_labels(str(lab), [(s, e, "rally") for s, e in rallies] + [(s, e, "warmup") for s, e in warmups]
                + [(s, e, "passing") for s, e in passing])
    seg = tmp_path / "x.segments.json"
    write_result(seg, video, SEGS)
    edit = tmp_path / "e" / "v_new_edited.segments.json"
    return {"id": 0, "video": str(video), "name": "v", "group": "g", "labels": str(lab), "duration": 100.0,
            "has_audio": False, "results": [{"file": str(seg), "name": "new", "edit_file": str(edit)}]}


def test_build_data_and_listing(tmp_path):
    entry = make_entry(tmp_path)
    d = build_data(entry)
    assert [l["kind"] for l in d["labels"]] == ["passing", "warmup", "rally", "rally"]
    assert d["versions"][0]["name"] == "new" and d["versions"][0]["summary"]["missed"] == 1
    assert d["versions"][0]["edit"]["segments"] is None
    assert [p["versions"][0]["status"] for p in d["points"]] == ["ok", "missed"]
    lst = listing([entry])
    assert lst[0]["labelled"] and lst[0]["results"][0]["output_s"] == 42.0 and not lst[0]["results"][0]["edited"]
    assert build_data({**entry, "labels": str(tmp_path / "none.csv")})["points"] == []


@pytest.fixture
def server(tmp_path):
    entry = make_entry(tmp_path)
    page = tmp_path / "p.html"
    page.write_text("<html>page</html>")
    rendered = []
    exporter = Exporter(render_fn=lambda src, segs, dst, has_audio: rendered.append((src, segs, dst)))
    srv = make_server([entry], 0, str(page), exporter)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", entry, rendered, exporter
    srv.shutdown()
    srv.server_close()


def get(url, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {})) as r:
        return r.status, r.headers, r.read()


def test_server_range_and_paths(server):
    url = server[0]
    code, h, body = get(url + "/video?v=0", {"Range": "bytes=10-19"})
    assert code == 206 and body == bytes(range(10, 20)) and h["Content-Range"] == "bytes 10-19/100"
    code, h, body = get(url + "/video?v=0")
    assert code == 200 and body == bytes(range(100)) and h["Accept-Ranges"] == "bytes"
    code, _, body = get(url + "/video?v=0", {"Range": "bytes=95-"})
    assert code == 206 and body == bytes(range(95, 100))
    assert json.loads(get(url + "/data.json?v=0")[2])["name"] == "v"
    assert json.loads(get(url + "/library.json")[2])[0]["results"][0]["name"] == "new"
    assert b"page" in get(url + "/")[2]
    for bad in ("/../labels", "/review.py", "/video/../x", "/video?v=7", "/data.json?v=x"):
        with pytest.raises(urllib.error.HTTPError) as e:
            get(url + bad)
        assert e.value.code == 404


def test_clean_segments():
    assert clean_segments([[5, 8], [-1, 2], [7, 12], [90, 120], [50, 50.01]], 100) == [(0.0, 2), (5, 12), (90, 100)]
    for bad in ("x", [[1]], [["a", 2]], [{"s": 1}]):
        with pytest.raises(ValueError):
            clean_segments(bad, 100)


def post(url, body, headers=None):
    h = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=h, method="POST")
    with urllib.request.urlopen(req) as r:
        return r.status, json.loads(r.read())


def test_score_save_export(server):
    url, entry, rendered, exporter = server
    edit_file = entry["results"][0]["edit_file"]
    code, r = post(url + "/score?v=0", {"segments": [[20, 40]]})
    assert code == 200 and r["summary"]["missed"] == 1 and [s["status"] for s in r["statuses"]] == ["ok", "missed"]
    code, r = post(url + "/save?v=0&r=0", {"segments": [[20, 40], [44, 56]]})
    saved = json.loads(open(edit_file).read())
    assert saved["segments"] == [[20, 40], [44, 56]] and saved["edited_from"] == "new" and saved["output_s"] == 32
    code, r = post(url + "/export?v=0&r=0", {"segments": [[20, 40]]})
    assert code == 200 and r["started"]
    for _ in range(100):
        if exporter.state["state"] == "done":
            break
        threading.Event().wait(0.02)
    assert exporter.state["state"] == "done"
    assert rendered == [(entry["video"], [(20, 40)], edit_file.replace(".segments.json", ".mp4"))]
    assert json.loads(get(url + "/export-status")[2])["state"] == "done"


def test_post_refuses_other_sites_and_bad_input(server):
    url = server[0]
    with pytest.raises(urllib.error.HTTPError) as e:
        post(url + "/save?v=0&r=0", {"segments": [[1, 2]]}, {"Origin": "https://evil.example"})
    assert e.value.code == 403
    for path, body, code in (("/save?v=0&r=0", {"segments": "nope"}, 400), ("/export?v=0&r=0", {"segments": []}, 400),
                             ("/save?v=0", {"segments": [[1, 2]]}, 400), ("/save?v=3&r=0", {"segments": [[1, 2]]}, 404)):
        with pytest.raises(urllib.error.HTTPError) as e:
            post(url + path, body)
        assert e.value.code == code


def test_reload_shows_last_save(server):
    url = server[0]
    assert json.loads(get(url + "/data.json?v=0")[2])["versions"][0]["edit"]["segments"] is None
    post(url + "/save?v=0&r=0", {"segments": [[1, 3]]})
    d = json.loads(get(url + "/data.json?v=0")[2])
    assert d["versions"][0]["edit"]["segments"] == [[1, 3]] and d["versions"][0]["edit"]["from"] == "new"
    assert d["versions"][0]["summary"]["output_s"] == 2.0
    assert json.loads(get(url + "/library.json")[2])[0]["results"][0]["edited"]
