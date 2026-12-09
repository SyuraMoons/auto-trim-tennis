"""Every tunable threshold in one place."""
from dataclasses import dataclass


@dataclass
class Config:
    # court calibration
    calib_frames: int = 15            # frames sampled across the video for the court model
    kp_conf: float = 0.5              # min heatmap peak for a keypoint
    kp_min_hits: float = 0.34         # keypoint must be found in this share of sampled frames
    min_keypoints: int = 8            # quality gate: keypoints kept after the median
    max_line_px: float = 2.5          # quality gate: median distance of white lines to the fitted court (1280 px)
    snap_iters: int = 2               # snap projected line crossings to real lines, refit
    snap_max_px: float = 20.0         # search this far (1280 px) either side of each projected line
    ridge_min: int = 25               # min white-line (top-hat) response to accept a line hit
    play_behind_m: float = 4.0        # play area past each baseline
    play_side_m: float = 2.0          # play area past each sideline

    # analysis sampling
    analysis_fps: float = 10.0
    analysis_width: int = 640

    # motion (MOG2 background subtraction)
    mog_history_s: float = 20.0
    mog_var_threshold: float = 25.0

    # person detector
    person_fps: float = 2.0
    person_score: float = 0.5
    person_headroom_px: int = 120     # crop headroom above the far edge of the play area (native px)

    # segmenting
    seg_on: float = 0.5               # hysteresis: start a segment at this play probability
    seg_off: float = 0.35             # ... and end it below this one
    seg_min_s: float = 1.5            # drop segments shorter than this (before padding)
    pad_pre_s: float = 1.5
    pad_post_s: float = 1.5
    merge_gap_s: float = 2.0

    # ball signal (pretrained TrackNet, `autocut run --method rules`)
    ball_stride: int = 8              # one 3-frame window every 8 frames (~3.75 per s at 30 fps)
    ball_heat_thr: int = 127          # heatmap level that counts as ball
    ball_air_px: int = 250            # ball area = play area plus this far above it (native px), for flight
    ball_static_px: float = 10.0      # same spot 0.25-1 s apart -> a still object, not a ball in play

    # rule segmenter
    ball_win_s: float = 2.0           # moving-ball density window
    ball_on: float = 0.15             # hysteresis on the density: start a rally at this share of samples ...
    ball_off: float = 0.05            # ... and end it below this one
    ball_min_s: float = 0.0           # drop rallies shorter than this (before padding)
    ball_fast_mps: float = 10.0       # a ball this fast (m/s, ground-plane projection, rough) is a shot, not a feed
    ball_fast_min: int = 2            # keep a rally span only if it holds this many fast balls (0 = off) ...
    setup_protect_s: float = 5.0      # ... or if a serve setup at least this long leads into it
    player_max_x_m: float = 6.0       # players are within this distance of the centre line (drops benches)
    baseline_band_m: float = 2.0      # "at the baseline" = within this distance of it
    still_m: float = 1.5              # moved less than this in 1 s = standing still
    clutter_share: float = 0.6        # a 0.5 m cell occupied this often is furniture (a server's spot is ~25%)
    preserve_max_s: float = 6.0       # extend a rally back over the serve setup by at most this
    preserve_gap_s: float = 1.0       # tolerate setup dropouts this long (extension and setup-alone)
    setup_alone_s: float = 10.0       # a serve setup this long is kept even with no ball seen (0 = off)
    rule_pad_post_s: float = 2.5      # rule method: padding after a rally (pad_pre_s is shared)
    rule_merge_gap_s: float = 3.0

