# auto-trim-tennis (`autocut`)

Give it a tennis recording from a fixed camera, and it gives back a shorter video with only the gameplay:
- Dead time (walking, picking up balls, changeovers) is cut out.
- The **pre-serve routine** (bouncing the ball before serving) is kept.
- Each rally keeps 1.5 s of padding before and after.
- Sound is kept.

It also writes a small JSON file listing which parts of the original video were kept.

> **Status: prototype.** It has been tried on court1, an older court, and court2. See [Current quality](#current-quality) before showing results to anyone.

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

> The first time you trim a video, it downloads a person-detection model (about 75 MB) and an image model
> (ConvNeXt-Tiny, about 110 MB) from PyTorch. This only happens once.

---

## 2. Trim a video (the everyday step)

Each camera position needs a **court ID**. The court ID tells the tool where the court lines are in the picture.

### A. Your video is from the same camera as the test videos
The repo already includes two court IDs: `test_221740` and `test_222509`. They are the same camera.
```bash
autocut run path/to/match.mp4 --court-id test_221740
```

Open the result in your browser to compare the original with the trim and jump around:

```bash
autocut review path/to/match_trimmed.segments.json
```

The terminal prints a local address (http://127.0.0.1:8765/ when that port is free). **Full video** plays the original. **Result only** plays the trim and skips what was cut. When the page has more than one video, the list on the left and the **[** **]** keys move between them. The same page is how you check any later run. See [Trim a recording, then watch it in the browser](#trim-a-recording-then-watch-it-in-the-browser).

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

### C. How it decides what to cut: the combined method (default)
`autocut run` uses the **combined** method unless you pick another one with `--method`:
1. **Ball:** the TrackNet ball tracker, plus our own ball model (`weights/ballnet.pt`) wherever TrackNet sees
   no ball. Ours is used only on the far half, where TrackNet loses the small far ball most.
2. **Rules** on that ball signal and the serve setup (see below) decide what could be play.
3. **A learned play/dead model** (`models/combined_student.joblib`) looks at the centre court 2 times a second
   and cuts dead time the rules keep, such as balls hit back between points. Only what both keep is kept.

It needs `weights/ball_tracknet.pt` (not in the repo, see "Where the code comes from"). The learned model
in `models/combined_student.joblib` was fit on every labelled video in `labels/training_set.csv`
(10 court1 chunks and 2 videos from the older court). To retrain after you add a label, add a row to that
CSV and run:
```bash
python -m autocut.student train --set labels/training_set.csv
```
The two older videos in that file live under `~/Downloads` and are not in the repo. On a leave-one-out
test at the default threshold (0.3), mean rally time kept was 98.1% (worst video 93.7%), 1 whole rally
was missed across the 11 scored videos, and mean dead time cut was 44.8%.

### D. Rule method only
`--method rules` uses ball tracking plus the serve setup (server and receiver standing still at the baselines). It needs only the court calibration, no labelled videos:
```bash
autocut run path/to/chunk.mp4 --court-id court1-pos1 --method rules
```
This was the app's method before the combined one.
It needs the pretrained ball weights in `weights/ball_tracknet.pt`. Their licence is **not cleared**, so they are not in the repo (see "Where the code comes from"). Ball tracking runs at about 0.7× real time and is cached.

### What you get
| File | What it is |
|---|---|
| `match_trimmed.mp4` | The trimmed video, next to the original. Pick another name with `-o out.mp4` |
| `match_trimmed.segments.json` | The kept time ranges, in seconds, from the original video |

To get only the JSON without rendering a video, add `--segments-only`.

### Trim a recording, then watch it in the browser

You can judge the cut in the browser before anyone renders or sends an mp4. `autocut review` opens one local page: the original and the trim are on the same screen, and you move through the videos from a list.

Do this once per camera. If the camera zoom or pan changes, make a new court id.

```bash
autocut calibrate path/to/chunk-0000.mp4 --court-id my_court
```

Open `courts/my_court_overlay.jpg`. The drawn lines should sit on the real court lines. If they do not, set the four corners as in section B, then calibrate again.

Trim. `-o` chooses the output name. The segments JSON is written next to it.

```bash
autocut run path/to/chunk-0000.mp4 --court-id my_court -o out/chunk-0000_trimmed.mp4
```

Ball tracking is the slow part, about 0.7× real time, and it is cached. A 10-minute 1080p chunk takes about 12 minutes on an M-series Mac.

Open every result in that folder in the browser:

```bash
autocut review out/
```

Open the address the terminal prints. On that page:

- **Left:** each chunk, with the trimmed length. Click one, or press **[** and **]**, to switch. This is the easy way to go through a recording made of several chunks.
- **Timeline:** green is kept, grey is cut. With labels, red is play that was cut. The top bar is the whole video. The bottom bar is 30 s around the playhead, for a closer look.
- **Full video** plays the original. **Result only** plays only the trimmed parts, so you can watch the cut without an mp4.
- **Right:** length, rally time kept, dead time cut, and each point. Click a point to jump to it. Tick **problems only** to see the points that were clipped or missed.
- **Export video** writes the mp4 when you want a file to send. It includes edits you made on the page.

Several chunks from the same camera share one `--court-id`. Calibrate on one chunk, run the others with that id, then open `autocut review out/` and switch chunks from the list.

Court ids already in the repo: `court1-pos1`, `test_221740`, `test_222509`, `court2-201754`, `court2-220611`, `court2-221158`, `court2-221705`, `court2-103628`. A new camera needs its own id.

### E. Check a cut in the browser
```bash
autocut review path/to/match.mp4 --segments match_trimmed.segments.json   # one video
autocut review out/my_results/                                             # every result in a folder
```
One page, on one local address (http://127.0.0.1:8765/ unless that port is taken), for all your videos.
Give it folders or files of `.segments.json` results; each result is put under the video it was made
from. To compare two methods on one video, give it both results (for example `--segments a.json
--segments b.json`, or a folder that holds both). A result's name is its `"name"` field, or else its file
name.

- **Videos** (left): every video with each result's length and how much dead time it cuts. Click one,
  or press **[** and **]**, to switch.
- **Timeline**: a **Labels** row (blue = point, orange = warm-up, yellow = balls hit back) and one row per
  result (green = kept, grey = cut, red = real play that was cut). The top timeline shows the whole
  video. The bottom one shows 30 s around the playhead.
- **Comparison** (right): length, points kept, dead time cut, points missed and starts cut for each
  result; green marks the better one. Below it, every point with a dot per result. Click a point to
  jump to it, or tick **problems only**.

Click a result's name (in the player bar, the table or the timeline), or press **1**, **2** …, to play
only what it keeps: the grey parts are skipped, so you see the trimmed video without rendering it. The
clock then shows the time in the trimmed video. **Full video** (**0**) plays everything. The page
remembers the result you chose when you switch videos. Click **Shortcuts** (or press **?**) to see all keys.

**Edit the chosen result, like a video editor:**
- **Drag the edge** of a green part (easiest in the bottom, zoomed bar) to make it longer or shorter.
- **I** marks the start of a range and **O** marks its end. Then **K** keeps the range or **X** cuts it.
- **S** splits the green part at the playhead. Click a green part and press **Delete** to cut it.
- **+ Keep** in the points list adds a point back, with 1.5 s before and after.
- **⌘Z** undoes, **⇧⌘Z** redoes, **⌘S** saves. **,** and **.** step one frame. The reset button goes back to the result you opened.

The numbers and the points list update as you edit.

Each result's edit is saved to `out/review/<video>_<result>_edited.segments.json`, a normal segments
file you can use with `autocut eval`. Next time you open the page, that result starts from your saved
edit (marked ✎). With one video and one result, `--edit-out` saves it somewhere else. **Export video**
renders it to the same name with `.mp4`.

Edits change the cut, never the labels. Labels stay 100% human-made from scratch.

The page runs only on your computer (127.0.0.1). Press Ctrl+C in the terminal to stop it.

**How long a trim takes:** ball tracking is about 0.7× real time, so a 10-minute 1080p chunk takes about 12 minutes on an M-series Mac. The motion, people and image steps add a few minutes. Without an Apple GPU or NVIDIA GPU it runs on the CPU and is slower. The review page itself is instant once the segments file exists.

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

### Court1, combined method (the student before the full training set)
The model now in `models/combined_student.joblib` is the later one, trained on `labels/training_set.csv`.
Its leave-one-out numbers are in section C above. The table below is the earlier student, trained without
the older-court videos and without two of the court1 chunks. Each chunk was scored with a model trained
without that chunk, against the rule method (the app before):

| Chunk | Play kept: rules → combined | Dead time cut: rules → combined | Output length: rules → combined |
|---|---|---|---|
| 120056_chunk-0000 | 99.5% → 99.8% | 22% → 37% | 8:52 → 8:06 |
| 120056_chunk-0001 | 99.3% → 99.5% | 17% → 32% | 9:13 → 8:34 |
| 120056_chunk-0002 | 96.4% → 99.0% | 32% → 49% | 7:57 → 6:59 |
| 123328_chunk-0000 | 99.8% → 96.8% | 11% → 45% | 9:21 → 7:14 |
| 123328_chunk-0001 | 96.6% → 97.1% | 20% → 57% | 8:33 → 6:05 |
| 123328_chunk-0002 | 99.0% → 96.4% | 41% → 71% | 7:37 → 5:47 |

Over these 6 chunks, it cuts about twice the dead time (24% → 49%), keeps about the same play (98.6% → 98.2%), and
misses no point (the rules missed 1). It cuts the first second of a serve more often (12 vs 5 points).
Two chunks it never trained on: on 123328_chunk-0005 it is about equal to the rules; on 123328_chunk-0004 it
keeps more play (99.0% vs 93.9%) and cuts less dead time (48% vs 64%). On the two older videos from another
court, both methods cut almost nothing (balls hit back between points look like play there).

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
weights/ballnet.pt  our own ball model (fills TrackNet's far-half gaps)
models/             the learned play/dead models (combined_student.joblib is the default's)
courts/             saved court calibrations (+ overlay check images)
labels/             rally / passing / serve labels (CSV: start,end,kind,src); labels/ball/ ball clicks
tests/              pytest suite
```

## Where the code comes from
- The court network (`autocut/court/track_net.py`), its weights (`weights/court.pt`), the homography search and the court reference come from [AymenMB/Tennis-Match-Analysis-](https://github.com/AymenMB/Tennis-Match-Analysis-), which built on [yastrebksv/TennisCourtDetector](https://github.com/yastrebksv/TennisCourtDetector). **The weights' licence has not been confirmed. Check it before any commercial use.**
- The feet-in-court player filter is based on [Chaganti-Reddy/Tennis-Analysis-YOLOV8](https://github.com/Chaganti-Reddy/Tennis-Analysis-YOLOV8). It is reimplemented without Ultralytics.
- The detect → join → drop-short segment idea comes from [lwc-alex/tennis-rally-detector](https://github.com/lwc-alex/tennis-rally-detector).
- The ball weights for `--method rules` (`weights/ball_tracknet.pt`, not committed) come from [yastrebksv/TrackNet](https://github.com/yastrebksv/TrackNet). That repository has no licence file, so **they are not cleared for product use**. `autocut label-ball` exists to replace them with a model trained on our own labels.
- Our ball model (`weights/ballnet.pt`) was trained here on our own ball clicks (`labels/ball/`).
- The learned play/dead model uses torchvision's ConvNeXt-Tiny with ImageNet weights as a frozen image
  feature extractor (downloaded by torchvision on first use).
