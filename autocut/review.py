"""Review and edit page: many videos in one local page, each with your labels and its results.

`autocut review out/test_oldcourt` starts one small local server (127.0.0.1 only) for every result in that
folder; `autocut review VIDEO --segments a.json --segments b.json` does the same for one video. Results
are grouped by the video they were made from (the "video" field of each .segments.json). The page lists
the videos on the left; each video shows a labels row and one row per result (green = kept, grey = cut,
red = labelled play that was cut), so results of different methods can be compared on the same video.
Pick a result to play only what it keeps.

Editing works on the chosen result directly (like a video editor): drag the edges of kept parts, mark a
range with I/O and keep (K) or cut (X) it, delete a kept part, undo/redo. Save writes an ordinary
.segments.json per video and result (so `autocut eval` and `review` read it); once saved, the page opens
with that edited result. Export renders the trimmed video from it. Edits are a cut, never labels: labels
stay 100% human-made from scratch.
"""
import glob
import json
import os
import re
import socket
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

from .calibrate import ROOT
from .config import Config
from .evaluate import evaluate, overlap
from .label import labels_path, load_rows, video_stem
from .segment import merge

PAGE = os.path.join(os.path.dirname(__file__), "review.html")
EDGE_S = 0.5      # a point cut off by the start or end of the video is "edge", not "missed" (as in the student tests)
CLIP_MIN_S = 0.5  # a start cut shorter than this counts as kept (as in evaluate's serve_starts_clipped)
MAX_BODY = 1 << 20
EDITED = "_edited.segments.json"
DEFAULT_PORT = 8765


def parse_segment_arg(arg):
    """'path' or 'path=name' -> (path, name). name is '' when not given (then the file decides it)."""
    if "=" in arg and not os.path.exists(arg):
        path, name = arg.rsplit("=", 1)
        return path, name
    return arg, ""


def result_name(path, video, saved=None):
    """A short name for a result: its "name" field, else the file name without the video name and number."""
    if saved and isinstance(saved.get("name"), str) and saved["name"].strip():
        return saved["name"].strip()
    name = re.sub(r"(\.segments)?\.json$", "", os.path.basename(path))
    stem = video_stem(video)
    if name.startswith(stem):
        name = name[len(stem):].lstrip("_-. ") or name
    name = re.sub(r"^\d+[_-]", "", name).replace("_", " ").strip()
    return name[:1].upper() + name[1:] if name else "result"


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "result"


def default_edit_path(video, name=""):
    tail = f"_{slug(name)}" if name else ""
    return os.path.join(ROOT, "out", "review", f"{video_stem(video)}{tail}{EDITED}")


def point_status(point, segs, duration):
    """How one labelled point fared in one result: ok, start cut N s, partly kept, missed, or edge."""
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
    """(summary or None, per-point statuses) of one result against the labels."""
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
    summary["clipped"] = sum(s["status"] == "clipped" for s in statuses)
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


def read_edit(edit_path):
    """Where a result's edit is saved, where Export writes the video, and the saved segments if any."""
    edit = {"file": edit_path, "video_out": edit_path[:-len(".segments.json")] + ".mp4"
            if edit_path.endswith(".segments.json") else os.path.splitext(edit_path)[0] + ".mp4",
            "segments": None, "from": None}
    if os.path.exists(edit_path):
        with open(edit_path) as f:
            saved = json.load(f)
        edit["segments"] = [tuple(x) for x in saved["segments"]]
        edit["from"] = saved.get("edited_from")
    return edit


# ---------- the videos and their results ----------

def collect(paths, segments=(), labels=None, edit_out=None, probe_fn=None):
    """Group results by video. paths: folders of .segments.json, .segments.json files, or one video file
    (its results then come from `segments`). Returns entries sorted by folder and name."""
    if probe_fn is None:
        from .video import probe as probe_fn
    by_video, videos_given = {}, []
    for p in paths:
        if os.path.isdir(p):
            files = sorted(f for f in glob.glob(os.path.join(glob.escape(p), "*.segments.json")) if not f.endswith(EDITED))
            if not files:
                print(f"no .segments.json in {p}")
        elif p.endswith(".json"):
            files = [p]
        else:
            videos_given.append(os.path.abspath(p))
            by_video.setdefault(os.path.abspath(p), [])
            continue
        for f in files:
            with open(f) as fh:
                saved = json.load(fh)
            video = saved.get("video")
            if not video or not os.path.exists(video):
                print(f"skipped {f}: its video {video!r} is not on this computer")
                continue
            by_video.setdefault(os.path.abspath(video), []).append((os.path.abspath(f), result_name(f, video, saved)))
    if segments:
        if len(videos_given) != 1:
            raise SystemExit("--segments needs exactly one video")
        for arg in segments:
            path, name = parse_segment_arg(arg)
            saved = json.load(open(path))
            by_video[videos_given[0]].append((os.path.abspath(path), name or result_name(path, videos_given[0], saved)))
    entries = []
    for video, results in by_video.items():
        names, out = set(), []
        for path, name in results:  # two results with one name get a number
            n, k = name, 2
            while n in names:
                n, k = f"{name} {k}", k + 1
            names.add(n)
            out.append({"file": path, "name": n, "edit_file": default_edit_path(video, n)})
        info = probe_fn(video)
        entries.append({"video": video, "name": os.path.splitext(os.path.basename(video))[0],
                        "group": os.path.basename(os.path.dirname(video)).rstrip(":"),
                        "labels": labels if labels and len(by_video) == 1 else labels_path(video),
                        "duration": info.duration, "has_audio": info.has_audio, "results": out})
    if edit_out:
        if len(entries) != 1 or len(entries[0]["results"]) != 1:
            raise SystemExit("--edit-out works only with one video and one result")
        entries[0]["results"][0]["edit_file"] = os.path.abspath(edit_out)
    entries.sort(key=lambda e: (e["group"], e["name"]))
    for i, e in enumerate(entries):
        e["id"] = i
    return entries


def read_labels(labels_csv):
    rows = load_rows(labels_csv) if labels_csv and os.path.exists(labels_csv) else []
    rallies = sorted((s, e) for s, e, k, _ in rows if k == "rally")
    warmups = [(s, e) for s, e, k, _ in rows if k == "warmup"]
    return rows, rallies, warmups


def build_data(entry):
    """Everything the page needs for one video. Each result is scored as it is now (with its saved edit)."""
    rows, rallies, warmups = read_labels(entry["labels"])
    duration = entry["duration"]
    versions = []
    for r in entry["results"]:
        base = load_segments(r["file"])
        edit = read_edit(r["edit_file"])
        segs = edit["segments"] if edit["segments"] is not None else base
        summary, statuses = score(segs, rallies, warmups, duration)
        versions.append({"name": r["name"], "file": r["file"], "segments": base, "edit": edit,
                         "summary": summary, "statuses": statuses})
    points = [{"n": i + 1, "start": s, "end": e, "versions": [v["statuses"][i] for v in versions]}
              for i, (s, e) in enumerate(rallies)]
    for v in versions:
        v.pop("statuses")
    cfg = Config()
    return {"id": entry["id"], "video": entry["video"], "name": entry["name"], "group": entry["group"],
            "duration": duration, "labels_file": entry["labels"] if rows else None,
            "labels": [{"start": s, "end": e, "kind": k} for s, e, k, _ in rows],
            "versions": versions, "points": points, "pad_pre": cfg.pad_pre_s, "pad_post": cfg.pad_post_s}


def listing(entries):
    """The list on the left of the page: every video with each result's length and score."""
    out = []
    for e in entries:
        _, rallies, warmups = read_labels(e["labels"])
        results = []
        for r in e["results"]:
            edit = read_edit(r["edit_file"])
            segs = edit["segments"] if edit["segments"] is not None else load_segments(r["file"])
            summary, _ = score(segs, rallies, warmups, e["duration"])
            results.append({"name": r["name"], "output_s": round(sum(b - a for a, b in segs), 1),
                            "summary": summary, "edited": edit["segments"] is not None})
        out.append({"id": e["id"], "name": e["name"], "group": e["group"], "duration": e["duration"],
                    "labelled": bool(rallies), "results": results})
    return out


class Exporter:
    """Renders an edited video in a background thread; one export at a time."""

    def __init__(self, render_fn=None):
        self.render_fn = render_fn
        self.lock = threading.Lock()
        self.state = {"state": "idle"}

    def start(self, src, segs, dst, has_audio):
        with self.lock:
            if self.state["state"] == "rendering":
                return False
            self.state = {"state": "rendering", "path": dst, "output_s": round(sum(b - a for a, b in segs), 1)}
        threading.Thread(target=self._run, args=(src, segs, dst, has_audio), daemon=True).start()
        return True

    def _run(self, src, segs, dst, has_audio):
        try:
            render_fn = self.render_fn
            if render_fn is None:
                from .render import render as render_fn
            os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
            render_fn(src, segs, dst, has_audio=has_audio)
            new = {"state": "done"}
        except Exception as e:  # shown on the page
            new = {"state": "error", "message": str(e)[:300]}
        with self.lock:
            self.state = {**self.state, **new}


def save_edit(edit_file, video, duration, segs, edited_from):
    os.makedirs(os.path.dirname(os.path.abspath(edit_file)), exist_ok=True)
    tmp = edit_file + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"video": os.path.abspath(video), "duration_s": round(duration, 2),
                   "output_s": round(sum(b - a for a, b in segs), 2), "method": "edited by hand in autocut review",
                   "edited_from": edited_from, "segments": [[s, e] for s, e in segs]}, f, indent=2)
    os.replace(tmp, edit_file)


def make_handler(page_path, entries, exporter=None):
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

        def _args(self):
            """(path, entry or None, result index or None) from ?v=<video id>&r=<result index>."""
            path, _, query = self.path.partition("?")
            q = parse_qs(query)
            entry = res = None
            try:
                i = int(q.get("v", ["0"])[0])
                entry = entries[i] if 0 <= i < len(entries) else None
                if entry and "r" in q:
                    j = int(q["r"][0])
                    res = j if 0 <= j < len(entry["results"]) else None
            except ValueError:
                pass
            return path, entry, res

        def do_GET(self):
            path, entry, _ = self._args()
            if path in ("/", "/index.html"):
                with open(page_path, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if path == "/library.json":
                return self._json(listing(entries))
            if path == "/data.json" and entry:  # built fresh, so a reload shows the last save
                return self._json(build_data(entry))
            if path == "/video" and entry:
                return self._video(entry["video"])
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
            path, entry, res = self._args()
            if path not in ("/score", "/save", "/export") or not entry:
                return self._send(404, b"not found", "text/plain")
            if not self._same_origin():
                return self._send(403, b"forbidden", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._send(413, b"too large", "text/plain")
            duration = entry["duration"]
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                segs = clean_segments(body.get("segments"), duration)
            except (ValueError, AttributeError) as e:
                return self._json({"error": str(e)}, 400)
            if path == "/score":
                _, rallies, warmups = read_labels(entry["labels"])
                summary, statuses = score(segs, rallies, warmups, duration)
                return self._json({"summary": summary, "statuses": statuses})
            if res is None:
                return self._json({"error": "which result? (r=)"}, 400)
            result = entry["results"][res]
            if path == "/export" and not segs:
                return self._json({"error": "nothing is kept"}, 400)
            save_edit(result["edit_file"], entry["video"], duration, segs, result["name"])
            if path == "/save":
                return self._json({"saved": result["edit_file"], "segments": len(segs)})
            dst = read_edit(result["edit_file"])["video_out"]
            started = exporter.start(entry["video"], segs, dst, entry["has_audio"]) if exporter else False
            return self._json({"saved": result["edit_file"], "started": started, **(exporter.state if exporter else {})})

        def _video(self, video_path):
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


def make_server(entries, port=0, page_path=PAGE, exporter=None):
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(page_path, entries, exporter))


def free(port):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def run(paths, segment_args=(), labels_csv=None, port=None, open_browser=True, edit_path=None):
    entries = collect(paths, segment_args, labels_csv, edit_path)
    if not entries:
        raise SystemExit("nothing to review: give a video, or a folder or file of .segments.json results")
    if port is None:  # the usual address if it is free, else any free port
        port = DEFAULT_PORT if free(DEFAULT_PORT) else 0
    server = make_server(entries, port, exporter=Exporter())
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    for e in entries:
        lab = "labels" if os.path.exists(e["labels"]) else "no labels"
        print(f"{e['group']}/{e['name']} ({lab}): " + (", ".join(r["name"] for r in e["results"]) or "no results"))
    print(f"edits are saved to {os.path.join(ROOT, 'out', 'review')}" if not edit_path else f"edits are saved to {edit_path}")
    print(f"review page: {url}   (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
