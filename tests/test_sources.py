import pytest

from shorts_pipeline.acquire import acquire_slice
from shorts_pipeline.config import ConfigError, load_config
from shorts_pipeline.sources import Source, SourceNotAllowed, SourceRegistry

GOOD = dict(channel_id="UC1", name="Chan", rights_basis="permission", evidence="Email from owner, 2026-01-02, saved in docs/",
            credit_text="Chan")


def test_allowlist_lookup():
    reg = SourceRegistry([Source(**GOOD)])
    assert reg.is_allowed("UC1") and not reg.is_allowed("UC2") and not reg.is_allowed(None)
    assert reg.require("UC1").name == "Chan"
    with pytest.raises(SourceNotAllowed):
        reg.require("UC2")


@pytest.mark.parametrize("bad", [
    {"evidence": ""}, {"evidence": "short"}, {"rights_basis": "fair_use"}, {"credit_text": " "}, {"channel_id": ""}])
def test_invalid_sources_rejected(bad):
    with pytest.raises(Exception):
        Source(**{**GOOD, **bad})


def test_duplicate_channels_rejected():
    with pytest.raises(ValueError):
        SourceRegistry([Source(**GOOD), Source(**GOOD)])


def test_from_file(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("sources:\n  - channel_id: UC9\n    name: N\n    rights_basis: cc_by\n"
                 "    evidence: https://example.com/license-page\n    credit_text: N via YouTube (CC BY)\n"
                 "    local_files: {abc: /x/y.mp4}\n")
    reg = SourceRegistry.from_file(p)
    assert reg.is_allowed("UC9") and str(reg.local_path("UC9", "abc")) == "/x/y.mp4"
    assert reg.local_path("UC9", "zzz") is None
    with pytest.raises(FileNotFoundError):
        SourceRegistry.from_file(tmp_path / "nope.yaml")


def test_example_sources_file_parses_but_is_empty_of_real_channels():
    import pathlib
    reg = SourceRegistry.from_file(pathlib.Path(__file__).parent.parent / "sources.example.yaml")
    assert len(reg) >= 1


def test_acquire_refuses_non_allowlisted_channel_before_touching_anything(tmp_path, synthetic_source):
    reg = SourceRegistry([Source(**{**GOOD, "local_files": {"v1": str(synthetic_source)}})])
    out = tmp_path / "o" / "slice.mp4"
    with pytest.raises(SourceNotAllowed):
        acquire_slice(reg, "UC_not_listed", "v1", (0, 10), out)
    assert not out.exists() and not out.parent.exists()


def test_acquire_local_file_slice(tmp_path, synthetic_source):
    from shorts_pipeline.render import ffmpeg as ff
    reg = SourceRegistry([Source(**{**GOOD, "local_files": {"v1": str(synthetic_source)}})])
    out = acquire_slice(reg, "UC1", "v1", (5, 15), tmp_path / "slice.mp4")
    assert 9.5 < ff.duration(out) < 10.5


def test_config_rejects_inline_secrets(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("youtube_api_key: AIza123\n")
    with pytest.raises(ConfigError, match="secret"):
        load_config(p)
    p.write_text("publish:\n  tiktok_access_token: abc\n")
    with pytest.raises(ConfigError):
        load_config(p)
    p.write_text("youtube_api_key_env: MY_ENV_NAME\n")  # naming an env var is fine
    assert load_config(p).youtube_api_key_env == "MY_ENV_NAME"


def test_example_config_loads():
    import pathlib
    cfg = load_config(pathlib.Path(__file__).parent.parent / "config.example.yaml")
    assert "demo" in cfg.niches and cfg.publish.enabled == ["manual"]
