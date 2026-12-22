"""Active-speaker framing: follow whoever is talking; ignore static faces and short listener bursts; hard cuts."""
from __future__ import annotations

from shorts_pipeline.config import FaceCfg
from shorts_pipeline.render.video import FrameFaces, compute_speaker_crop_path, crop_x_at

W, H = 1920, 1080
LEFT, RIGHT, PHOTO = (250, 300, 170, 170), (1530, 300, 170, 170), (800, 300, 140, 140)


def frames(talk, length=12.0, fps=10, spikes=()):
    """talk(t) -> 'L' or 'R' (who is speaking). spikes: (t0, t1) where the LISTENER's mouth region jumps."""
    out = []
    for i in range(int(length * fps)):
        t = i / fps
        who = talk(t)
        spike = any(a <= t < b for a, b in spikes)
        lm = 6.0 if who == "L" else (18.0 if spike else 1.5)
        rm = 6.0 if who == "R" else (18.0 if spike else 1.5)
        out.append(FrameFaces(t, [(0, LEFT, lm + (i % 3)), (1, RIGHT, rm + (i % 2)), (2, PHOTO, 0.1)]))
    return out


def side(p, t):
    return "L" if crop_x_at(p, t) + p.crop_w / 2 < W / 2 else "R"


def test_follows_the_talker_and_switches_with_a_hard_cut():
    p = compute_speaker_crop_path(frames(lambda t: "R" if t < 6 else "L"), [], W, H, FaceCfg())
    assert side(p, 1.0) == "R" and side(p, 5.0) == "R"
    assert side(p, 9.0) == "L" and side(p, 11.5) == "L"
    shots = {s for _, _, s in p.keys}
    assert len(shots) == 2  # exactly one cut, no back-and-forth
    switch = next(t for (t, _, s0), (_, _, s1) in zip(p.keys, p.keys[1:]) if s0 != s1)
    assert 5.0 <= switch <= 8.0


def test_listener_drinking_or_laughing_does_not_steal_focus():
    p = compute_speaker_crop_path(frames(lambda t: "R", spikes=[(2.0, 3.0), (8.0, 8.8)]), [], W, H, FaceCfg())
    assert all(side(p, t) == "R" for t, _, _ in p.keys)
    assert len({s for _, _, s in p.keys}) == 1


def test_static_photo_face_is_never_chosen():
    p = compute_speaker_crop_path(frames(lambda t: "R"), [], W, H, FaceCfg())
    centre = crop_x_at(p, 5.0) + p.crop_w / 2
    assert abs(centre - (RIGHT[0] + RIGHT[2] / 2)) < 40


def test_silence_is_ignored():
    fr = frames(lambda t: "R" if t < 6 else "L")
    for f in fr:
        if f.t >= 6:
            f.voiced = False  # no sound: mouth movement means nothing, keep the current speaker
    p = compute_speaker_crop_path(fr, [], W, H, FaceCfg())
    assert side(p, 11.5) == "R"


def test_crop_segments_hard_cuts_and_no_twitching():
    from shorts_pipeline.render.video import CropPath, crop_segments
    keys = [(i / 10, 1300 + (i % 3) * 8, 0) for i in range(60)]          # head wobble: same framing
    keys += [(6 + i / 10, 200 + (i % 2) * 10, 1) for i in range(60)]     # cut to the other person
    segs = crop_segments(CropPath(608, 1080, keys), 12.0)
    assert len(segs) == 2 and segs[0][0] == 0.0 and segs[-1][1] == 12.0
    assert abs(segs[0][2] - 1300) < 20 and abs(segs[1][2] - 200) < 20 and 5.9 <= segs[1][0] <= 6.1


def test_render_multi_segment_crop(tmp_path, synthetic_source):
    from shorts_pipeline.config import Profile
    from shorts_pipeline.render import ffmpeg as ff
    from shorts_pipeline.render.video import CropPath, render_clip_segment
    w, h = ff.stream_summary(synthetic_source)["video"]["width"], ff.stream_summary(synthetic_source)["video"]["height"]
    cw = int(round(h * 9 / 16 / 2) * 2)
    keys = [(i / 10, 0 if i < 20 else w - cw, 0 if i < 20 else 1) for i in range(40)]
    out = render_clip_segment(synthetic_source, 1.0, 4.0, tmp_path / "c.mp4",
                              Profile(width=180, height=320, preset="ultrafast", crf=30), CropPath(cw, h - h % 2, keys))
    s = ff.stream_summary(out)
    assert (s["video"]["width"], s["video"]["height"]) == (180, 320) and abs(s["duration"] - 4.0) < 0.1


# ---------------- automatic layout ----------------
def _scan(people, photos=(), n=60):
    """people: [(cx, fn(t)->motion)], photos: [cx]; boxes 160 px faces on a 1920x1080 frame."""
    from shorts_pipeline.render.video import FaceScan, FrameFaces
    frames = []
    for i in range(n):
        t = i / 10
        faces = [(k, (int(cx - 80), 300, 160, 160), fn(t)) for k, (cx, fn) in enumerate(people)]
        faces += [(100 + k, (int(cx - 70), 330, 140, 140), 0.05) for k, cx in enumerate(photos)]
        frames.append(FrameFaces(t, faces, True))
    return FaceScan(frames, [], [], 1920, 1080)


def test_auto_layout_choices():
    from shorts_pipeline.render.video import decide_layout
    talk, quiet = (lambda t: 6.0), (lambda t: 0.9)
    assert decide_layout(_scan([(300, quiet), (1600, talk)], photos=[960])) == "stack"   # options on screen
    alt = lambda a: (lambda t: 6.0 if (int(t) % 2 == a) else 1.0)
    assert decide_layout(_scan([(300, alt(0)), (1600, alt(1))])) == "split"            # back-and-forth
    assert decide_layout(_scan([(300, quiet), (1600, talk)])) == "speaker"               # one person talks
    assert decide_layout(None) == "speaker"


def test_split_crops_put_the_main_speaker_below():
    from shorts_pipeline.config import Profile
    from shorts_pipeline.render.video import split_crops
    s = _scan([(300, lambda t: 6.0 if t < 2 else 1.0), (1600, lambda t: 6.0 if t >= 2 else 1.0)])
    top, bottom = split_crops(s, Profile())
    assert abs(top[0] + top[2] / 2 - 300) < 60 and abs(bottom[0] + bottom[2] / 2 - 1600) < 60
    assert abs(top[2] / top[3] - 1080 / 960) < 0.02 and top[3] < 1080      # zoomed in on the face


def test_photos_never_followed_and_zoom_sets_vertical_position():
    from shorts_pipeline.config import FaceCfg
    from shorts_pipeline.render.video import crop_from_scan, crop_segments
    s = _scan([(1600, lambda t: 6.0)], photos=[960])
    for f in s.frames:  # the graphic animates in: the photo "moves" for the first second
        f.faces = [(tid, b, 9.0 if tid >= 100 and f.t < 1 else m) for tid, b, m in f.faces]
    p = crop_from_scan(s, FaceCfg(), aspect=1080 / 1312, face_fill=3.2)
    segs = crop_segments(p, 6.0)
    assert all(abs(x + p.crop_w / 2 - 1600) < 80 for _, _, x, _ in segs)
    assert p.crop_h < 1080 and all(y > 0 for *_, y in segs)
