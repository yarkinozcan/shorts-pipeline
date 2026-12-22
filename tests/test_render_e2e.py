"""End-to-end synthetic renders. One test produces a REAL 1080x1920 output; the pipeline tests use a smaller profile."""
import json
import logging
import time

import pytest

from conftest import small_config
from shorts_pipeline.assets import estimate_word_timings
from shorts_pipeline.config import Config, Profile
from shorts_pipeline.fakes import FakeImageProvider, FakeTTS, ScriptedFaceTracker, fake_words
from shorts_pipeline.render import audio as au
from shorts_pipeline.render import ffmpeg as ff
from shorts_pipeline.render.compose import ClipSpec, NarrationSpec, render_final
from shorts_pipeline.render.timeline import BudgetError
from shorts_pipeline.script import resolve_clip
from shorts_pipeline.transcribe import group_sentences


def build_specs(tmp_path, w, h, narr_words=22):
    words = fake_words(10)
    sents = group_sentences(words)
    tts, img = FakeTTS(), FakeImageProvider(w, h)
    text = " ".join(f"word{i}" for i in range(narr_words)) + "."
    specs = []
    for i, kind in enumerate(["n", "c", "n", "c", "n"]):
        if kind == "n":
            r = tts.synthesize(text, tmp_path / f"tts{i}")
            im = img.find(f"topic {i}", tmp_path / "img", f"i{i}")
            specs.append(NarrationSpec(text, r.path, r.words, im.path))
        else:
            ids = [0, 1] if i == 1 else [3, 4]
            rc = resolve_clip(ids, sents, 0.05, 0.15, 50.0)
            specs.append(ClipSpec(rc.start, rc.end, "Test Channel", [x for x in words if rc.start <= x.start <= rc.end]))
    return specs


def count_frames(path):
    return int(ff.run_cmd([ff.FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
                           "stream=nb_read_frames", "-of", "csv=p=0", path]).stdout)


def test_real_1080x1920_render(tmp_path, synthetic_source, caplog):
    caplog.set_level(logging.INFO)
    cfg = Config(data_dir=tmp_path, profile=Profile(preset="ultrafast"))  # 1080x1920, 30 fps, crf 20 (ultrafast for test speed)
    specs = build_specs(tmp_path, 1080, 1920)
    # faces for the first clip's samples only -> clip 1 follows a face, clip 2 uses the blurred-background fallback
    tracker = ScriptedFaceTracker(lambda i, f: [(int(f.shape[1] * (0.3 + 0.004 * i)), 80, 60, 60)] if i < 45 else [])
    out = tmp_path / "final.mp4"
    t0 = time.time()
    tl = render_final(specs, synthetic_source, out, tmp_path / "r", cfg, tracker)
    print(f"1080x1920 render took {time.time() - t0:.1f}s, duration {tl.total:.2f}s")
    s = ff.stream_summary(out)
    v, a = s["video"], s["audio"]
    assert (v["width"], v["height"], v["codec"], v["pix_fmt"], v["fps"], v["sar"]) == (1080, 1920, "h264", "yuv420p", 30.0, "1:1")
    assert (a["codec"], a["sample_rate"], a["channels"]) == ("aac", 48000, 2)
    assert 35.0 <= s["duration"] <= 55.0 and abs(s["duration"] - tl.total) < 0.1
    assert abs(count_frames(out) - tl.total * 30) <= 1
    assert tl.narration_seconds() / tl.total >= 0.60 and tl.clip_seconds() / tl.total <= 0.40
    assert float(au.loudnorm_measure(out, -14)["input_i"]) == pytest.approx(-14, abs=1.0)
    msgs = " | ".join(r.getMessage() for r in caplog.records)
    assert "face-follow crop" in msgs and "blurred-background fallback" in msgs
    ass = (tmp_path / "r" / "captions.ass").read_text()
    assert ass.count("Clip: Test Channel") == 2 and "PlayResY: 1920" in ass


def test_over_budget_fails_instead_of_cutting(tmp_path, synthetic_source):
    cfg = small_config(tmp_path)
    specs = build_specs(tmp_path, 270, 480, narr_words=45)  # 3 x ~17.5 s + clips > 55 s
    with pytest.raises(BudgetError, match="total duration"):
        render_final(specs, synthetic_source, tmp_path / "x.mp4", tmp_path / "r", cfg, ScriptedFaceTracker())
    assert not (tmp_path / "x.mp4").exists()


def test_pipeline_end_to_end_small_profile(pipeline_run):
    cfg, db, key = pipeline_run
    final = cfg.review_dir / key / "final.mp4"
    s = ff.stream_summary(final)
    assert (s["video"]["width"], s["video"]["height"], s["video"]["pix_fmt"], s["video"]["fps"]) == (270, 480, "yuv420p", 30.0)
    assert s["audio"]["codec"] == "aac" and 35 <= s["duration"] <= 55
    row = db.get_video(key)
    assert row["status"] == "review" and row["structure"] and row["final_sha256"]
    for stage in ("discover", "acquire", "transcribe", "script", "assets", "render", "review"):
        assert db.stage_status(key, stage) == "completed"
    # resume: the failed `assets` stage ran twice, earlier stages exactly once
    assert db.stage_attempts(key, "assets") == 2 and db.stage_attempts(key, "acquire") == 1
    imgs = db.list_assets(key, "image")
    assert imgs and all(a["license"] and a["author"] and a["source_url"] is not None for a in imgs)
    ass = (cfg.work_dir / key / "render" / "captions.ass").read_text()
    assert "Clip: Test Channel" in ass                       # rule 5: on-screen credit on every borrowed clip
    caps = json.loads((cfg.review_dir / key / "captions.json").read_text())
    assert "Clip: Test Channel" in caps["youtube_description"]  # rule 5: description carries credits
    assert "Clip: Test Channel" in caps["instagram_caption"]
