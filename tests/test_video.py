import numpy as np
import pytest

from shorts_pipeline.config import FaceCfg, Profile
from shorts_pipeline.fakes import NoFaceTracker, ScriptedFaceTracker
from shorts_pipeline.render import ffmpeg as ff
from shorts_pipeline.render import video as vd
from shorts_pipeline.render.video import FaceSample, compute_crop_path, crop_x_at, crop_x_expression

W, H = 640, 360  # crop width = 202


def samples(centres, step=0.2):
    return [FaceSample(i * step, None if c is None else (int(c - 30), 50, 60, 60)) for i, c in enumerate(centres)]


def test_ema_smoothing_follows_face_with_lag():
    p = compute_crop_path(samples([200] * 5 + [400] * 5), [], W, H, alpha=0.5)
    xs = [k[1] for k in p.keys]
    assert xs[0] == pytest.approx(200 - p.crop_w / 2)
    assert xs[5] < xs[6] < xs[9] and xs[9] < 400 - p.crop_w / 2   # moves toward the new position, smoothed (lags)
    assert all(0 <= x <= W - p.crop_w for x in xs)


def test_scene_cut_resets_smoothing():
    s = samples([100] * 5 + [500] * 5)
    smooth = compute_crop_path(s, [], W, H, alpha=0.2)
    reset = compute_crop_path(s, [s[5].t], W, H, alpha=0.2)
    assert reset.keys[5][1] == pytest.approx(500 - reset.crop_w / 2)           # jumps immediately at the cut
    assert smooth.keys[5][1] < reset.keys[5][1]
    assert reset.keys[4][2] != reset.keys[5][2]                                  # different shots
    assert crop_x_at(reset, s[5].t - 0.01) < crop_x_at(reset, s[5].t + 0.01)    # hold, then jump (no sweep between shots)


def test_gaps_hold_and_backfill():
    p = compute_crop_path(samples([None, None, 300, None, 300, 300]), [], W, H, alpha=0.5, min_face_ratio=0.3)
    xs = [k[1] for k in p.keys]
    assert xs[0] == xs[1] == pytest.approx(xs[2], abs=1e-6)   # leading gap back-filled with the first detection
    assert xs[3] == pytest.approx(xs[2], abs=1e-6)            # hold through a gap


def test_no_face_fallback_when_over_half_missing():
    assert compute_crop_path(samples([None, None, None, 300]), [], W, H, 0.3) is None
    assert compute_crop_path(samples([300, None, 300, 300]), [], W, H, 0.3) is not None
    assert compute_crop_path([], [], W, H, 0.3) is None
    assert compute_crop_path(samples([300] * 4), [], 200, 360, 0.3) is None   # source narrower than 9:16: no room to crop


def test_largest_face_chosen():
    assert vd.largest_box([(0, 0, 10, 10), (5, 5, 40, 40)]) == (5, 5, 40, 40) and vd.largest_box([]) is None


def test_expression_matches_python_model():
    s = samples([150, 200, 260, 330, 400, 420, 100, 120, 140])
    p = compute_crop_path(s, [s[6].t], W, H, alpha=0.4)
    expr = crop_x_expression(p)
    assert expr.startswith("if(isnan(t),")  # ffmpeg 8+ evaluates with t=NAN at configure time
    expr = "iff" + expr[2:]                  # Python name for ffmpeg's if()
    env = {"lt": lambda a, b: int(a < b), "gte": lambda a, b: int(a >= b), "isnan": lambda v: v != v,
           "iff": lambda c, a, b: a if c else b}
    for t in np.arange(0, 1.8, 0.037):
        assert eval(expr, {"__builtins__": {}}, {**env, "t": float(t)}) == pytest.approx(crop_x_at(p, float(t)), abs=0.01)
    assert eval(expr, {"__builtins__": {}}, {**env, "t": float("nan")}) == pytest.approx(p.keys[0][1], abs=0.01)


def test_scene_cut_detector():
    a, b = np.zeros((36, 64), np.uint8), np.full((36, 64), 255, np.uint8)
    assert vd.detect_scene_cuts([a, a, b, b], [0, .2, .4, .6], 0.3) == [0.4]


def test_render_clip_with_crop_and_fallback(tmp_path, synthetic_source):
    prof = Profile(width=180, height=320, preset="ultrafast", crf=30)
    cfg = FaceCfg()
    crop = vd.analyze_clip_faces(synthetic_source, 2.0, 2.0, ScriptedFaceTracker(), cfg)
    assert crop is not None and crop.crop_w == 202
    a = vd.render_clip_segment(synthetic_source, 2.0, 2.0, tmp_path / "a.mp4", prof, crop)
    assert vd.analyze_clip_faces(synthetic_source, 2.0, 2.0, NoFaceTracker(), cfg) is None
    b = vd.render_clip_segment(synthetic_source, 2.0, 2.0, tmp_path / "b.mp4", prof, None)
    for f in (a, b):
        s = ff.stream_summary(f)["video"]
        assert (s["width"], s["height"], s["pix_fmt"], s["fps"]) == (180, 320, "yuv420p", 30.0)
        n = ff.run_cmd([ff.FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
                        "stream=nb_read_frames", "-of", "csv=p=0", f]).stdout
        assert int(n) == 60


def test_ken_burns_frame_count(tmp_path):
    from shorts_pipeline.assets import make_title_card
    img = make_title_card("hello world", tmp_path / "i.png", 180, 320)
    prof = Profile(width=180, height=320, preset="ultrafast", crf=30)
    out = vd.render_image_segment(img, 3.2333333, tmp_path / "k.mp4", prof)
    n = ff.run_cmd([ff.FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
                    "stream=nb_read_frames", "-of", "csv=p=0", out]).stdout
    assert int(n) == round(3.2333333 * 30)
