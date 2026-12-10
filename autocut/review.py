"""Review and edit page: the original video with two rows, your labels and the result (what was kept and cut).

`autocut review VIDEO --segments a.segments.json` starts a small local server (127.0.0.1 only) and opens
the page. The result row is green where kept, grey where cut, red where labelled play was cut. "Result"
plays the original but skips the cut parts.

Editing works on the result directly (like a video editor): drag the edges of kept parts, mark a range
with I/O and keep (K) or cut (X) it, delete a kept part, undo/redo. Save writes an ordinary
.segments.json (so `autocut eval` and `review` read it); once saved, the page opens with that edited
result. Export renders the trimmed video from it. Edits are a cut, never labels: labels stay 100%
human-made from scratch.
"""
import json
import os
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .calibrate import ROOT
from .config import Config
from .evaluate import evaluate, overlap
from .label import labels_path, load_rows, video_stem
from .segment import merge

PAGE = os.path.join(os.path.dirname(__file__), "review.html")
EDGE_S = 0.5      # a point cut off by the start or end of the video is "edge", not "missed" (as in the student tests)
CLIP_MIN_S = 0.5  # a start cut shorter than this counts as kept (as in evaluate's serve_starts_clipped)
MAX_BODY = 1 << 20


def parse_segment_arg(arg):
    """'path' or 'path=name' -> (path, name). The name defaults to the file name without .segments.json."""
    if "=" in arg and not os.path.exists(arg):
        path, name = arg.rsplit("=", 1)
    else:
        path, name = arg, ""
    name = name or re.sub(r"(\.segments)?\.json$", "", os.path.basename(path))
    return path, name


def default_edit_path(video):
    return os.path.join(ROOT, "out", "review", f"{video_stem(video)}_edited.segments.json")


def point_status(point, segs, duration):
    """How one labelled point fared in one version: ok, start cut N s, partly kept, missed, or edge."""
    s, e = point
    length = e - s
    kept = overlap([point], segs)
    edge = s <= EDGE_S or e >= duration - EDGE_S
    if kept <= 0:
        return {"status": "edge" if edge else "missed", "kept": 0.0, "text": "cut at video edge" if edge else "missed"}
    share = kept / length
    covered = any(a <= s + 0.01 and b > s for a, b in segs)
    start_cut = 0.0 if covered else min(a for a, b in segs if b > s and a < e) - s
    if start_cut > CLIP_MIN_S:
        return {"status": "clipped", "kept": round(share, 3), "text": f"start cut {start_cut:.1f} s"}
    if share < 0.95:
        return {"status": "partial", "kept": round(share, 3), "text": f"only {share:.0%} kept"}
    return {"status": "ok", "kept": round(share, 3), "text": "kept"}


def score(segs, rallies, warmups, duration):
    """(summary or None, per-point statuses) of one version against the labels."""
    statuses = [point_status(p, segs, duration) for p in rallies]
    if not rallies:
        return None, statuses
    cfg = Config()
    if segs:
        r = evaluate(segs, rallies, warmups, duration, cfg.pad_pre_s, cfg.pad_post_s, cfg.merge_gap_s)
        summary = {"rally_kept": r["rally_time_kept"], "play_kept": r["keep_time_kept"], "dead_cut": r["dead_time_cut"]}
    else:
        summary = {"rally_kept": 0.0, "play_kept": 0.0, "dead_cut": 1.0}
    summary["output_s"] = round(sum(b - a for a, b in segs), 1)
    summary["missed"] = sum(s["status"] == "missed" for s in statuses)
    return summary, statuses


def clean_segments(raw, duration):
    """Validate segments sent by the page: [[start, end], ...] inside the video -> sorted, merged tuples."""
    if not isinstance(raw, list) or len(raw) > 10000:
        raise ValueError("segments must be a list")
    segs = []
    for x in raw:
        if not (isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(v, (int, float)) for v in x)):
            raise ValueError("each segment must be [start, end]")
        s, e = max(0.0, float(x[0])), min(duration, float(x[1]))
        if e - s >= 0.05:
            segs.append((round(s, 3), round(e, 3)))
    return merge(segs)


def load_segments(path):
    with open(path) as f:
        return [tuple(x) for x in json.load(f)["segments"]]


def build_data(video, labels_csv, segment_args, duration, edit_path=None):
    rows = load_rows(labels_csv) if labels_csv and os.path.exists(labels_csv) else []
    labels = [{"start": s, "end": e, "kind": k} for s, e, k, _ in rows]
    rallies = sorted((s, e) for s, e, k, _ in rows if k == "rally")
    warmups = [(s, e) for s, e, k, _ in rows if k == "warmup"]
    versions = []
    for arg in segment_args:
        path, name = parse_segment_arg(arg)
        segs = load_segments(path)
        summary, statuses = score(segs, rallies, warmups, duration)
        versions.append({"name": name, "file": os.path.abspath(path), "segments": segs, "summary": summary,
                         "statuses": statuses, "output_s": round(sum(b - a for a, b in segs), 2)})
    edit = read_edit(edit_path) if edit_path else None
    points = [{"n": i + 1, "start": s, "end": e, "versions": [v["statuses"][i] for v in versions]}
              for i, (s, e) in enumerate(rallies)]
    for v in versions:
        v.pop("statuses")
    return {"video": os.path.abspath(video), "duration": duration, "labels_file": labels_csv if rows else None,
            "labels": labels, "versions": versions, "points": points, "edit": edit,
            "pad_pre": Config().pad_pre_s, "pad_post": Config().pad_post_s,
            "_rallies": rallies, "_warmups": warmups}


def read_edit(edit_path):
    """The edit lane: where it is saved, where Export writes the video, and the saved segments if any."""
    edit = {"file": edit_path, "video_out": os.path.splitext(re.sub(r"\.segments\.json$", "", edit_path))[0] + ".mp4",
            "segments": None, "from": None}
    if os.path.exists(edit_path):
        with open(edit_path) as f:
            saved = json.load(f)
        edit["segments"] = [tuple(x) for x in saved["segments"]]
        edit["from"] = saved.get("edited_from")
    return edit


class Exporter:
    """Renders the edited video in a background thread; one export at a time."""

    def __init__(self, video, has_audio, render_fn=None):
        self.video, self.has_audio = video, has_audio
        self.render_fn = render_fn
        self.lock = threading.Lock()
        self.state = {"state": "idle"}

    def start(self, segs, dst):
        with self.lock:
            if self.state["state"] == "rendering":
                return False
            self.state = {"state": "rendering", "path": dst, "output_s": round(sum(b - a for a, b in segs), 1)}
        threading.Thread(target=self._run, args=(segs, dst), daemon=True).start()
        return True

    def _run(self, segs, dst):
        try:
            render_fn = self.render_fn
            if render_fn is None:
                from .render import render as render_fn
            os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
            render_fn(self.video, segs, dst, has_audio=self.has_audio)
            new = {"state": "done"}
        except Exception as e:  # shown on the page
            new = {"state": "error", "message": str(e)[:300]}
        with self.lock:
            self.state = {**self.state, **new}


def save_edit(edit, video, duration, segs, edited_from):
    os.makedirs(os.path.dirname(os.path.abspath(edit["file"])), exist_ok=True)
    tmp = edit["file"] + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"video": os.path.abspath(video), "duration_s": round(duration, 2),
                   "output_s": round(sum(b - a for a, b in segs), 2), "method": "edited by hand in autocut review",
                   "edited_from": edited_from, "segments": [[s, e] for s, e in segs]}, f, indent=2)
    os.replace(tmp, edit["file"])


def make_handler(page_path, video_path, data, exporter=None):
    public = {k: v for k, v in data.items() if not k.startswith("_")}
    rallies, warmups, duration = data.get("_rallies", []), data.get("_warmups", []), data.get("duration", 0.0)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                with open(page_path, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if path == "/data.json":  # re-read the edit file, so a reload shows the last save
                edit = data.get("edit") and read_edit(data["edit"]["file"])
                return self._json({**public, "edit": edit} if edit else public)
            if path == "/video":
                return self._video()
            if path == "/export-status" and exporter:
                return self._json(exporter.state)
            self._send(404, b"not found", "text/plain")

        def _same_origin(self):
            """Only the page itself may change files: other websites cannot post to this local server."""
            host = f"127.0.0.1:{self.server.server_address[1]}"
            origin = self.headers.get("Origin")
            return self.headers.get("Host") == host and origin in (None, f"http://{host}") \
                and self.headers.get("Content-Type", "").startswith("application/json")

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path not in ("/score", "/save", "/export"):
                return self._send(404, b"not found", "text/plain")
            if not self._same_origin():
                return self._send(403, b"forbidden", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._send(413, b"too large", "text/plain")
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                segs = clean_segments(body.get("segments"), duration)
            except (ValueError, AttributeError) as e:
                return self._json({"error": str(e)}, 400)
            if path == "/score":
                summary, statuses = score(segs, rallies, warmups, duration)
                return self._json({"summary": summary, "statuses": statuses})
            edit = data.get("edit")
            if not edit:
                return self._json({"error": "editing is off"}, 400)
            frm = body.get("from") if isinstance(body.get("from"), str) else None
            save_edit(edit, data["video"], duration, segs, frm)
            if path == "/save":
                return self._json({"saved": edit["file"], "segments": len(segs)})
            if not segs:
                return self._json({"error": "nothing is kept"}, 400)
            started = exporter.start(segs, edit["video_out"]) if exporter else False
            return self._json({"saved": edit["file"], "started": started, **(exporter.state if exporter else {})})

        def _video(self):
            size = os.path.getsize(video_path)
            start, end, code = 0, size - 1, 200
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                else:  # suffix range: the last N bytes
                    start = max(0, size - int(m.group(2)))
                if start >= size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                code = 206
            self.send_response(code)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with open(video_path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                try:
                    while left > 0:
                        chunk = f.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the browser cancels requests while seeking

    return Handler


def make_server(video, data, port=0, page_path=PAGE, exporter=None):
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(page_path, os.path.abspath(video), data, exporter))


def run(video, segment_args, labels_csv=None, port=0, open_browser=True, edit_path=None):
    from .video import probe
    info = probe(video)
    labels_csv = labels_csv or labels_path(video)
    edit_path = os.path.abspath(edit_path or default_edit_path(video))
    data = build_data(video, labels_csv, segment_args, info.duration, edit_path)
    server = make_server(video, data, port, exporter=Exporter(os.path.abspath(video), info.has_audio))
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"labels: {data['labels_file'] or 'none (no red marks, no points list)'}")
    for v in data["versions"]:
        print(f"version {v['name']}: {len(v['segments'])} segments, {v['output_s']:.0f} s")
    print(f"edits are saved to {edit_path}" + (" (found, loaded)" if data["edit"]["segments"] is not None else ""))
    print(f"review page: {url}   (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
