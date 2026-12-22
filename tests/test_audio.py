import pytest

from shorts_pipeline.fakes import FakeTTS
from shorts_pipeline.render import audio as au
from shorts_pipeline.render import ffmpeg as ff


def tone(path, seconds, freq=440, vol=0.1, lead=0.0):
    af = f"volume={vol}" + (f",adelay={int(lead * 1000)}:all=1" if lead else "")
    ff.ffmpeg(["-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration={seconds}", "-af", af,
               "-ac", "2", "-c:a", "pcm_s16le", path])
    return path


def test_find_voiced_span_trims_silence(tmp_path):
    res = FakeTTS(lead=0.5, tail=0.4).synthesize("one two three four five six seven eight", tmp_path / "t")
    lead, end = au.find_voiced_span(res.path, -45)
    assert 0.40 <= lead <= 0.5 and res.duration - 0.5 <= end <= res.duration - 0.35


def test_all_silent_returns_whole_file(tmp_path):
    p = tmp_path / "s.wav"
    ff.ffmpeg(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "1", p])
    assert au.find_voiced_span(p) == (0.0, pytest.approx(1.0, abs=0.02))


def test_gain_math():
    assert au.gain_db(-26, -16) == 10 and au.gain_db(-6, -16) == -10
    assert au.gain_db(-60, -16) == 18          # clamped
    assert au.gain_db(-70, -16) == 0           # silence is not boosted


def test_segment_gain_reaches_target_and_exact_length(tmp_path):
    src = tone(tmp_path / "q.wav", 6, vol=0.5)
    out = tmp_path / "seg.wav"
    g = au.make_segment_audio(src, out, start=0.5, length=4.0, target_lufs=-16)
    assert 10 < g <= 18
    assert ff.duration(out) == pytest.approx(4.0, abs=0.01)
    assert au.measure_lufs(out) == pytest.approx(-16, abs=1.0)


def test_short_segment_uses_rms_path_and_pads(tmp_path):
    src = tone(tmp_path / "q.wav", 1.5, vol=0.5)
    out = tmp_path / "seg.wav"
    au.make_segment_audio(src, out, start=0.0, length=2.0, target_lufs=-16)   # source shorter than length -> padded
    assert ff.duration(out) == pytest.approx(2.0, abs=0.01)
    assert au.measure_lufs(out, short_threshold_s=3.0) == pytest.approx(-16, abs=1.0)  # RMS proxy over the padded span


def test_two_pass_master_hits_minus_14(tmp_path):
    a, b = tone(tmp_path / "a.wav", 8, vol=0.4), tone(tmp_path / "b.wav", 8, freq=300, vol=0.03)
    cat = au.concat_wavs([a, b], tmp_path / "cat.wav")
    out = tmp_path / "master.wav"
    au.master_loudnorm(cat, out, -14, -1.5)
    m = au.loudnorm_measure(out)
    assert float(m["input_i"]) == pytest.approx(-14, abs=1.0) and float(m["input_tp"]) <= -1.0
    info = ff.stream_summary(out)["audio"]
    assert info["sample_rate"] == 48000 and info["channels"] == 2


def test_master_of_silence_does_not_crash(tmp_path):
    p = tmp_path / "s.wav"
    ff.ffmpeg(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "3", p])
    au.master_loudnorm(p, tmp_path / "m.wav")
    assert (tmp_path / "m.wav").exists()


def test_concat_requires_input(tmp_path):
    with pytest.raises(ValueError):
        au.concat_wavs([], tmp_path / "x.wav")


def test_run_cmd_safety():
    with pytest.raises(TypeError):
        ff.run_cmd("ffmpeg -version")
    with pytest.raises(ff.CommandError) as e:
        ff.ffmpeg(["-i", "/definitely/missing.mp4", "-f", "null", "-"])
    assert e.value.returncode != 0 and "missing.mp4" in e.value.stderr_tail
    with pytest.raises(ff.CommandError):
        ff.run_cmd(["/no/such/binary"])
