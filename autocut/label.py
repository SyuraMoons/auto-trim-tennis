"""Labelling helper: watch a video and mark what happens -> labels/<video>.csv (autosaved).

Kinds of span:
  rally    S ... E   a point (kept)
  warmup   W ... W   pre-serve routine that should be kept
  passing  P ... P   the ball moves but there is no point: feeding, hitting balls back, pickups (cut)
  serve    V         the instant the serve is hit (start == end); optional
Everything not marked is dead time.

Review mode (--suggest CSV): machine suggestions (for example Claude's) appear on a second
timeline row. A suggestion only becomes a label when you accept it (Y) or replace it with your
own marks; X rejects it. Undecided suggestions wait in labels/<video>.todo.csv, so you can quit
and resume. The src column says whether a span is your own ("human") or an accepted suggestion
("reviewed"), so training data can always be traced back to a person.
"""
import csv
import os

import cv2

from .calibrate import ROOT

KINDS = ("rally", "warmup", "passing", "serve")
COLORS = {"rally": (0, 200, 0), "warmup": (0, 140, 255), "passing": (0, 220, 220), "serve": (255, 255, 255)}
SUGGEST_COLOR = (200, 60, 200)
HELP = [
    "SPACE play/pause   S start rally   E end rally   P passing start/end   V serve hit   W warm-up start/end   U undo",
    "<- / -> 1 s (also A / D)   J / L 5 s   , / . one frame   [ / ] speed   Q save + quit",
]
HELP_REVIEW = "review:  N next suggestion   Y accept   X reject   (or mark it yourself with S/E or P)"
KEY_LEFT, KEY_RIGHT = {2424832, 63234, 65361, 81}, {2555904, 63235, 65363, 83}


def video_stem(video):
    """labels name for a video; recorder chunks (dir/chunk-0001.mp4) get the recording dir as prefix."""
    stem = os.path.splitext(os.path.basename(video))[0]
    parent = os.path.basename(os.path.dirname(os.path.abspath(video))).rstrip(":")
    return f"{parent}_{stem}" if stem.startswith("chunk-") and parent else stem


def labels_path(video):
    return os.path.join(ROOT, "labels", f"{video_stem(video)}.csv")


def todo_path(path):
    return os.path.splitext(path)[0] + ".todo.csv"


def load_rows(path):
    """All rows as (start, end, kind, src). Old files without kind/src read as rally/human."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [(float(r["start"]), float(r["end"]), r.get("kind") or "rally", r.get("src") or "human")
                for r in csv.DictReader(f)]


def load_labels(path, kind="rally"):
    """(start, end) spans of one kind; kind=None returns (start, end, kind) for every row."""
    rows = load_rows(path)
    return [(s, e, k) for s, e, k, _ in rows] if kind is None else [(s, e) for s, e, k, _ in rows if k == kind]


def _norm(span):
    s, e, *rest = span
    return float(s), float(e), (rest[0] if rest else "rally"), (rest[1] if len(rest) > 1 else "human")


def save_labels(path, spans):
    """spans: (start, end), (start, end, kind) or (start, end, kind, src)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start", "end", "kind", "src"])
        for s, e, k, src in sorted(_norm(sp) for sp in spans):
            w.writerow([f"{s:.2f}", f"{e:.2f}", k, src])


def frames_to_spans(times, labels, keep=("play", "ready"), step=1.0, kind="rally"):
    """Per-frame labels, one frame every `step` s, -> (start, end, kind) spans of the kept frames.

    A frame at t covers [t, t + step); frames missing from `times` count as not kept.
    """
    spans = []
    for t, lab in sorted(zip(times, labels)):
        if lab not in keep:
            continue
        if spans and t <= spans[-1][1] + 1e-6:
            spans[-1][1] = t + step
        else:
            spans.append([t, t + step])
    return [(s, e, kind) for s, e in spans]


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def split_todo(todo, span):
    """Suggestions that the human span decides (overlapping it) and the ones still open."""
    hit = [sp for sp in todo if overlaps(sp, span)]
    return hit, [sp for sp in todo if not overlaps(sp, span)]


def suggestion_at(todo, t, before=0.5, after=1.0):
    """The suggestion under the playhead, with a little slack around its edges."""
    return next((sp for sp in sorted(todo) if sp[0] - before <= t <= sp[1] + after), None)


def next_suggestion(todo, t, lead=2.0):
    """The next suggestion to jump to (playhead lands `lead` s before it); wraps to the first."""
    todo = sorted(todo)
    return next((sp for sp in todo if sp[0] - lead > t + 0.05), todo[0] if todo else None)


def _fmt(t):
    return f"{int(t // 60)}:{t % 60:05.2f}"


def _load_todo(path, suggest, rows):
    tpath = todo_path(path)
    if os.path.exists(tpath):
        todo = [(s, e, k) for s, e, k, _ in load_rows(tpath)]
        if suggest:
            print(f"resuming review: {len(todo)} suggestions left in {tpath} (--suggest ignored)")
        return todo
    if not suggest:
        return []
    marked = [r for r in rows if r[2] in ("rally", "passing")]
    todo = [(s, e, k) for s, e, k, _ in load_rows(suggest) if not any(overlaps((s, e), r) for r in marked)]
    print(f"{len(todo)} suggestions to review from {suggest}")
    return todo


def run(video, out=None, suggest=None):
    path = out or labels_path(video)
    tpath = todo_path(path)
    rows = load_rows(path)
    todo = _load_todo(path, suggest, rows)
    review = bool(todo)
    history = []  # (row added or None, suggestions removed) for undo
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total = n_frames / fps
    speeds = [0.5, 1.0, 2.0, 4.0]
    speed_i, playing = 1, False
    pending = warm = passing = None
    idx, frame = 0, None
    win = "autocut label"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 760)

    def save():
        save_labels(path, rows)
        if review:
            if todo:
                save_labels(tpath, [(s, e, k, "suggestion") for s, e, k in todo])
            elif os.path.exists(tpath):
                os.remove(tpath)

    def add(row, decided=None):
        nonlocal todo
        if decided is None:
            decided, todo = split_todo(todo, row) if row[2] in ("rally", "passing") else ([], todo)
        else:
            todo = [sp for sp in todo if sp not in decided]
        if row is not None:
            rows.append(row)
        history.append((row, decided))
        save()

    def seek(i):
        nonlocal idx, frame
        idx = max(0, min(n_frames - 1, i))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if ok:
            frame = f

    def count(kind):
        return sum(r[2] == kind for r in rows)

    seek(0)
    while True:
        t = idx / fps
        cur = suggestion_at(todo, t) if review else None
        view = cv2.resize(frame, (1280, round(frame.shape[0] * 1280 / frame.shape[1])))
        inside = any(s <= t <= e for s, e, k, _ in rows if k == "rally") or (pending is not None and t >= pending)
        status = f"{_fmt(t)} / {_fmt(total)}   {'PLAY' if playing else 'PAUSE'} x{speeds[speed_i]}" \
                 f"   rallies {count('rally')}  passing {count('passing')}  serves {count('serve')}" \
                 + (f"   to review {len(todo)}" if review else "") \
                 + (f"   RALLY since {_fmt(pending)}" if pending is not None else "") \
                 + (f"   WARM-UP since {_fmt(warm)}" if warm is not None else "") \
                 + (f"   PASSING since {_fmt(passing)}" if passing is not None else "")
        lines = [(status, 0.7, (0, 255, 0) if inside else (255, 255, 255), 2)]
        if cur is not None:
            lines.append((f"SUGGESTION {cur[2]} {_fmt(cur[0])} - {_fmt(cur[1])}   Y accept   X reject",
                          0.7, SUGGEST_COLOR, 2))
        lines += [(h, 0.5, (200, 200, 200), 1) for h in HELP + ([HELP_REVIEW] if review else [])]
        bar_h = 16 + 24 * len(lines)
        bar = view.copy()
        cv2.rectangle(bar, (0, 0), (1280, bar_h), (0, 0, 0), -1)
        view = cv2.addWeighted(bar, 0.55, view, 0.45, 0)
        for i, (text, scale, color, thick) in enumerate(lines):
            cv2.putText(view, text, (12, 28 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)
        # timelines: labels at the bottom, suggestions just above
        h = view.shape[0]
        x = lambda v: int(v / total * 1280)
        cv2.rectangle(view, (0, h - 14), (1280, h), (60, 60, 60), -1)
        for s, e, k, _ in sorted(rows, key=lambda r: r[2] == "serve"):
            cv2.rectangle(view, (x(s), h - 14), (x(e) + 1, h), COLORS.get(k, (128, 128, 128)), -1)
        if review:
            cv2.rectangle(view, (0, h - 26), (1280, h - 16), (40, 40, 40), -1)
            for s, e, _ in todo:
                cv2.rectangle(view, (x(s), h - 26), (x(e) + 1, h - 16), SUGGEST_COLOR, -1)
        cv2.line(view, (x(t), h - 32), (x(t), h), (0, 0, 255), 2)
        cv2.imshow(win, view)

        key = cv2.waitKeyEx(max(1, int(1000 / fps / speeds[speed_i])) if playing else 0)
        ch = chr(key & 0xFF).lower() if 0 <= (key & 0xFF) < 128 and key < 256 else ""
        if key == -1:
            if playing:
                step = max(1, round(speeds[speed_i])) if speeds[speed_i] >= 1 else 1
                for _ in range(step - 1):
                    cap.grab()
                ok, f = cap.read()
                if not ok:
                    playing = False
                else:
                    frame, idx = f, idx + step
            continue
        if ch == "q" or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif ch == " ":
            playing = not playing
        elif ch == "s":
            pending = t
        elif ch == "e" and pending is not None and t > pending:
            add((pending, t, "rally", "human"))
            pending = None
        elif ch == "w":
            if warm is None:
                warm = t
            elif t > warm:
                add((warm, t, "warmup", "human"))
                warm = None
        elif ch == "p":
            if passing is None:
                passing = t
            elif t > passing:
                add((passing, t, "passing", "human"))
                passing = None
        elif ch == "v":
            add((t, t, "serve", "human"))
        elif ch == "y" and cur is not None:
            add((cur[0], cur[1], cur[2], "reviewed"), decided=[cur])
        elif ch == "x" and cur is not None:
            add(None, decided=[cur])
        elif ch == "n" and review and todo:
            seek(int(max(0.0, next_suggestion(todo, t)[0] - 2.0) * fps))
            playing = False
        elif ch == "u":
            if pending is not None or warm is not None or passing is not None:
                pending = warm = passing = None
            elif history:
                row, back = history.pop()
                if row is not None:
                    rows.remove(row)
                todo += back
                save()
            elif rows:
                rows.sort()
                rows.pop()
                save()
        elif ch == "[":
            speed_i = max(0, speed_i - 1)
        elif ch == "]":
            speed_i = min(len(speeds) - 1, speed_i + 1)
        elif key in KEY_LEFT or ch == "a":
            seek(idx - int(fps))
        elif key in KEY_RIGHT or ch == "d":
            seek(idx + int(fps))
        elif ch == "j":
            seek(idx - int(5 * fps))
        elif ch == "l":
            seek(idx + int(5 * fps))
        elif ch == ",":
            seek(idx - 1)
        elif ch == ".":
            seek(idx + 1)
    save()
    cap.release()
    cv2.destroyAllWindows()
    reviewed = sum(r[3] == "reviewed" for r in rows)
    print(f"{count('rally')} rallies ({reviewed} spans from reviewed suggestions), {count('passing')} passing, "
          f"{count('serve')} serves saved to {path}")
    if todo:
        print(f"{len(todo)} suggestions not reviewed yet (not labels; kept in {tpath})")
