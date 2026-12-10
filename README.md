# auto-trim-tennis (`autocut`)

Give it a tennis recording from a fixed camera, and it gives back a shorter video with only the gameplay:
- Dead time (walking, picking up balls, changeovers) is cut out.
- The **pre-serve routine** (bouncing the ball before serving) is kept.
- Each rally keeps 1.5 s of padding before and after.
- Sound is kept.

It also writes a small JSON file listing which parts of the original video were kept.

> **Status: prototype.** It has been tested on two 7-minute videos from **one court**. See [Current quality](#current-quality) before showing results to anyone.

---

## 1. Install (once)

You need:
- **Python 3.11 or newer**
- **ffmpeg** (to read and write video)
- **git**
- About 2 GB of free disk space (most of it is PyTorch), and internet for the first run

macOS (with [Homebrew](https://brew.sh)):
```bash
brew install python@3.11 ffmpeg git
```
Ubuntu/Debian:
```bash
sudo apt install python3.11 python3.11-venv ffmpeg git
```
Windows: install Python 3.11 from python.org and ffmpeg from https://www.gyan.dev/ffmpeg/builds/, and make sure `ffmpeg` works in a new terminal.

Then:
```bash
git clone https://github.com/SyuraMoons/auto-trim-tennis.git
cd auto-trim-tennis
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e '.[dev]'
pytest                             # optional check: should say "11 passed"
```

**Every time you open a new terminal**, go into the folder and activate the environment again:
```bash
cd auto-trim-tennis
source .venv/bin/activate
```
After that, the `autocut` command works.

> The first time you trim a video, it downloads a person-detection model (about 75 MB) from PyTorch. This only happens once.

---

## 2. Trim a video (the everyday step)

Each camera position needs a **court ID**. The court ID tells the tool where the court lines are in the picture.

### A. Your video is from the same camera as the test videos
The repo already includes two court IDs: `test_221740` and `test_222509`. They are the same camera.
```bash
autocut run path/to/match.mp4 --court-id test_221740
```

### B. Your video is from a new camera or court
First tell the tool where the court is. You only do this **once per camera position**:
```bash
autocut calibrate path/to/match.mp4 --court-id my_court
```
Then open `courts/my_court_overlay.jpg` and check that the drawn lines sit on the real court lines.
- **Lines look right:** you're done. Use `--court-id my_court` from now on.
- **It fails, or the lines are wrong:** give the 4 court corners by hand, in pixels of the original video. The order is far-left, far-right, near-right, near-left:
  ```bash
  autocut calibrate path/to/match.mp4 --court-id my_court --corners "610,330;1310,330;1700,1000;220,1000"
  ```
  You can read the pixel positions from any image viewer that shows the cursor position.

Then trim:
```bash
autocut run path/to/match.mp4 --court-id my_court
```

### C. Rule method: no training on the venue (used for court1)
`--method rules` uses ball tracking plus the serve setup (server and receiver standing still at the baselines). It needs only the court calibration, no labelled videos:
```bash
autocut run path/to/chunk.mp4 --court-id court1-pos1 --method rules
```
It needs the pretrained ball weights in `weights/ball_tracknet.pt`. Their licence is **not cleared**, so they are not in the repo (see "Where the code comes from"). Ball tracking runs at about 0.7× real time and is cached.

### What you get
| File | What it is |
|---|---|
| `match_trimmed.mp4` | The trimmed video, next to the original. Pick another name with `-o out.mp4` |
| `match_trimmed.segments.json` | The kept time ranges, in seconds, from the original video |

To get only the JSON without rendering a video, add `--segments-only`.

### D. Check a cut in the browser
```bash
autocut review path/to/match.mp4 --segments match_trimmed.segments.json
```
This opens a page with the video and two rows under it:
- **Labels**: your labels (blue = point, orange = warm-up, yellow = balls hit back)
- **Result**: green = kept, grey = cut, red = real play that was cut

The top timeline shows the whole video. The bottom one shows 30 s around the playhead.

If the video has labels (`labels/<video>.csv`), the right side shows the score and a list of every point, marked kept, start cut, only part kept, or missed. Click a point to jump to it.

**Result only** plays the video but skips the grey parts, so you see what the trimmed video shows without rendering it. The clock then shows the time in the trimmed video. **Full video** plays everything. Click **Shortcuts** (or press **?**) to see all keys.

**Edit the result, like a video editor:**
- **Drag the edge** of a green part (easiest in the bottom, zoomed bar) to make it longer or shorter.
- **I** marks the start of a range and **O** marks its end. Then **K** keeps the range or **X** cuts it.
- **S** splits the green part at the playhead. Click a green part and press **Delete** to cut it.
- **+ Keep** in the points list adds a point back, with 1.5 s before and after.
- **⌘Z** undoes, **⇧⌘Z** redoes, **⌘S** saves. **,** and **.** step one frame. The reset button goes back to the result you opened.

The score and the points list update as you edit.

Your edit is saved to `out/review/<video>_edited.segments.json`, a normal segments file you can use with `autocut eval`. Next time you open the page, it starts from your saved edit. To save it somewhere else, use `--edit-out`. **Export video** renders it to `out/review/<video>_edited.mp4`.

Edits change the cut, never the labels. Labels stay 100% human-made from scratch.

The page runs only on your computer (127.0.0.1). Press Ctrl+C in the terminal to stop it.

**How long it takes:** about 2.7 minutes for a 7-minute 1080p video on an M-series Mac, using about 0.7 GB of RAM. Without an Apple GPU or NVIDIA GPU it runs on the CPU and is slower.

---

## 3. Make it better for a new court (optional)

The model learned from one court. On a new venue it will probably keep too much, or now and then cut a bit of play. To fix this, label 1–2 videos from that venue and retrain.

**Step 1: label a video.** A window opens and plays the video:
```bash
autocut label path/to/new_court_video.mp4
```
Labels save automatically to `labels/new_court_video.csv`. You can quit and continue later.

| Key | Action |
|---|---|
| `SPACE` | play / pause |
| `S` | rally **start**: when the server tosses the ball |
| `E` | rally **end**: when the ball is dead (out, net, missed, or a second bounce) |
| `W` | start / end of the **pre-serve routine** (bouncing the ball before serving) |
| `P` | start / end of **ball passing**: the ball moves but there is no point (feeding, hitting balls back to the server, pickups) |
| `V` | the moment the **serve is hit** (optional) |
| `U` | undo the last mark |
| `←` `→` or `A` `D` | jump back / forward 1 s |
| `J` `L` | jump back / forward 5 s |
| `,` `.` | step one frame |
| `[` `]` | slower / faster playback |
| `Q` | save and quit |

Labelling rules, so everyone labels the same way:
- A rally **starts at the server's ball toss** and **ends when the ball is dead**.
- Warm-up hitting before the match is **not** a rally. Don't mark it.
- Use `W` around the pre-serve routine. It is kept in the output.
- Use `P` whenever the ball is moving between points. It is cut, and it teaches the model what "ball moving but no point" looks like.
- Anything you don't mark counts as dead time.

**Review mode: check suggestions instead of starting from zero.** Suggested spans (for example from Claude) can be loaded as a draft:
```bash
autocut label "video_data/court1-pos1_20261205-123328:/chunk-0000.mp4" \
  --suggest out/suggest/court1-pos1_20261205-123328_chunk-0000.csv
```
- Suggestions show as a purple row above the timeline. **A suggestion is never a label until you decide it:**
  - `N` jumps to 2 s before the next one.
  - `Y` accepts it as it is.
  - `X` rejects it.
  - If its start or end is wrong, mark the rally yourself with `S`/`E` (or `P` if it was ball passing). That replaces the suggestion.
- Still watch the parts with no suggestion: a suggestion list can miss points.
- Undecided suggestions wait in `labels/<video>.todo.csv`, so you can quit and resume.
- Each saved span has a `src` column: `human` (your own mark) or `reviewed` (an accepted suggestion).

**Step 2: retrain, using every labelled video** (old ones included). Each `--example` is `VIDEO COURT_ID`:
```bash
autocut train \
  --example videos/VID_20260826_221740.mp4 test_221740 \
  --example videos/VID_20260826_222509.mp4 test_222509 \
  --example path/to/new_court_video.mp4 my_court
```
This overwrites `models/autocut_model.joblib`.
- `train` prints a score for each video, measured by a model that **did not** see that video. Those are the honest numbers.
- `--min-keep 0.95` (the default) means at least 95% of the play must survive on every video. A lower value, such as `0.93`, cuts more dead time but risks trimming a little play.
- To retrain on the original two videos, you need the two test videos. They are not in this repo, so ask Harfi for them.

**Step 3 (optional): score a trim** against labels:
```bash
autocut eval path/to/match_trimmed.segments.json
```
This uses `labels/<video>.csv`. It is only meaningful for a video the model was **not** trained on. On a training video it looks better than reality.

## 4. Label the ball (for our own ball model)

We want our own ball model: higher resolution on the far half, and licence-clean. It learns from balls clicked by hand:
```bash
autocut label-ball "video_data/court1-pos1_20261205-120056:/chunk-0001.mp4" --court-id court1-pos1
```
- On the first run it picks 20 clips of 2 s each, saved in `labels/ball/<video>.clips.json` so every session shows the same clips:
  - 6 serve clips: 0.5–3.5 s after a point starts, so they hold the toss and the serve.
  - 8 clips from later in the points.
  - 6 dead-time clips.

  Short points (under 5 s: aces, faults, quick errors) are picked 3 times as often, and so are moments where the old ball tracker sees nothing.
- It resumes at the first clip that still has unlabelled frames. `G` jumps to the next unlabelled frame, then to the next clip with gaps.
- Click the ball every few frames: at each hit, each bounce and the top of the arc. The frames in between are filled in on a straight line (yellow in the frame strip; clicked frames are green). Step through with `,` / `.` and click again wherever the filled position is off.
- `N` = no ball in this frame. Two `N` frames fill the frames between them, and the same goes for `O`. `O` = ball hidden or unsure; these frames are left out of training.
- `A` marks a whole rest clip as no ball (only if nothing but `N` is marked in it).
- Label only a ball that is moving or about to be served (in the server's hand, the bounces before the serve, the toss). Balls lying still or carried while walking count as no ball. A ball hit back between points is moving, so click it.
- Two balls in play at once: follow one of them through the whole clip, and add the clip's number (counting from 1) to `"two_balls"` in its `.clips.json`. Those clips are not used to learn "no other ball here".
- `M` motion view: the far ball shows up as a bright dot. `Z` zooms on the far half.
- A magnifier follows the mouse.
- It saves every time you change clip and when you quit (`Q`), to `labels/ball/<video>.csv`.

Chunk `123328_chunk-0004` is the test set. Label it too, with `--test`, but it is never used for training:
```bash
autocut label-ball "video_data/court1-pos1_20261205-123328:/chunk-0004.mp4" --court-id court1-pos1 --test
```
`--test` picks its clips without looking at where the old tracker misses, so the comparison with the old tracker stays fair.

---

## Current quality

### Court1, rule method (`--method rules`)
Three labelled 10-minute chunks. The settings in `autocut/config.py` were tuned for "keep at least 97% of rally time":

| Chunk | Rallies lost | Rally time kept | Dead time cut | Best possible cut* | Output length |
|---|---|---|---|---|---|
| 120056_chunk-0001 | 0 of 28 | 99.3% | 12% | 69% | 95% of original |
| 123328_chunk-0002 | 0 of 19 | 99.1% | 40% | 84% | 77% of original |
| 123328_chunk-0004 | 0 of 22 | 93.0% | 63% | 77% | 69% of original |

These settings were picked on the same 3 chunks. When tuned on 2 chunks and tested on the third, rally time kept was 99%, 99% and 91%. So expect some points to be clipped on new videos, mostly far-side shots the ball tracker cannot see (the far ball is about 1 px at its input size).

### Original two videos, trained model (`--method model`)
We have two labelled videos from the same court. Each one was scored with a model trained only on the *other* video:

| Video | Rallies lost | Rally time kept | Rally + pre-serve kept | Dead time cut | Best possible cut* | Output length |
|---|---|---|---|---|---|---|
| VID_20260826_221740 | 0 of 29 | 97.4% | 95.1% | 49% | 60% | 73% of original |
| VID_20260826_222509 | 0 of 35 | 98.6% | 97.1% | 19% | 64% | 88% of original |

\*Best possible cut means what a perfect detector would cut with the same 1.5 s padding.

What this means:
- **It almost never cuts play**, but it often keeps dead time it could have cut. It is tuned to err on the safe side.
- **It has only seen one court.** Results on other venues are unknown until a video from there is labelled.
- **Videos without sound work, but worse.** Ball-hit sounds are one of its three signals.

---

## How it works (technical)

1. **Court** (`autocut calibrate`):
   - A court-keypoint network runs on 15 frames spread across the video.
   - A line refit then snaps every court line onto the white lines in the image. This fixes far-court points the network misplaces.
   - The result is a homography from image to court metres, saved in `courts/<id>.json`.
   - The quality gate is a median line error of at most 2.5 px at 1280 px width.
2. **Signals:** these are cached in `cache/`, so retraining is fast.
   - Motion (OpenCV MOG2) in the near and far halves of the play area, at 10 fps. The play area is the court plus 4 m behind each baseline and 2 m at each side.
   - People: torchvision Faster R-CNN (MobileNetV3) at 2 fps. Each person is placed on the court by their feet, and people outside the play area are ignored.
   - Sound: impulsive 1–6 kHz onsets, which sound like ball hits.
3. **Model:**
   - Gradient boosting (scikit-learn) on mean/std/max of the signals over windows before, around and after each moment.
   - It outputs a play probability every 0.5 s. Each signal alone is weak (AUC 0.5–0.7); combined, they reach about AUC 0.76 on held-out video.
4. **Segments:** hysteresis threshold, then drop short segments, then pad 1.5 s on each side, then merge gaps under 2 s. The thresholds are chosen by `train`.
5. **Render:** one ffmpeg pass (trim/concat, H.264 CRF 20 + AAC 128k), with frame-accurate cuts.

All settings are in `autocut/config.py`.

### Repo layout
```
autocut/            the code (cli.py is the entry point)
  court/            court detection + homography
  activity/         motion and person signals
weights/court.pt    court keypoint network weights
models/             the trained play/dead model
courts/             saved court calibrations (+ overlay check images)
labels/             rally / passing / serve labels (CSV: start,end,kind,src); labels/ball/ ball clicks
tests/              pytest suite
```

## Where the code comes from
- The court network (`autocut/court/track_net.py`), its weights (`weights/court.pt`), the homography search and the court reference come from [AymenMB/Tennis-Match-Analysis-](https://github.com/AymenMB/Tennis-Match-Analysis-), which built on [yastrebksv/TennisCourtDetector](https://github.com/yastrebksv/TennisCourtDetector). **The weights' licence has not been confirmed. Check it before any commercial use.**
- The feet-in-court player filter is based on [Chaganti-Reddy/Tennis-Analysis-YOLOV8](https://github.com/Chaganti-Reddy/Tennis-Analysis-YOLOV8). It is reimplemented without Ultralytics.
- The detect → join → drop-short segment idea comes from [lwc-alex/tennis-rally-detector](https://github.com/lwc-alex/tennis-rally-detector).
- The ball weights for `--method rules` (`weights/ball_tracknet.pt`, not committed) come from [yastrebksv/TrackNet](https://github.com/yastrebksv/TrackNet). That repository has no licence file, so **they are not cleared for product use**. `autocut label-ball` exists to replace them with a model trained on our own labels.
