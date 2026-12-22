"""Shared fixtures. Everything runs offline: synthetic media from ffmpeg, fake transcriber/LLM/TTS/images."""
from __future__ import annotations

import random
import shutil
from pathlib import Path

import pytest

from shorts_pipeline.config import Config, NicheCfg, Profile
from shorts_pipeline.db import Database
from shorts_pipeline.fakes import (FakeDiscoverer, FakeImageProvider, FakeLLM, FakeTTS, FakeTranscriber,
                                   ScriptedFaceTracker, fake_words, make_synthetic_source)
from shorts_pipeline.pipeline import Deps, Pipeline
from shorts_pipeline.sources import Source, SourceRegistry
from shorts_pipeline.transcribe import group_sentences

CHANNEL = "UC_test_channel"
VIDEO = "vid-001"


def small_config(data_dir: Path, w: int = 270, h: int = 480) -> Config:
    cfg = Config(data_dir=data_dir, profile=Profile(width=w, height=h, preset="ultrafast", crf=26), format="commentary")
    cfg.niches["demo"] = NicheCfg(name="demo", description="demo commentary", min_source_duration_s=30.0)
    return cfg


@pytest.fixture(scope="session")
def synthetic_source(tmp_path_factory) -> Path:
    return make_synthetic_source(tmp_path_factory.mktemp("media") / "src.mp4", seconds=50.0)


@pytest.fixture
def sentences():
    return group_sentences(fake_words(10))


def make_sources(src: Path) -> SourceRegistry:
    return SourceRegistry([Source(channel_id=CHANNEL, name="Test Channel", rights_basis="own",
                                  evidence="Own footage; see /docs/rights-note.txt", credit_text="Test Channel",
                                  local_files={VIDEO: str(src)})])


def make_deps(tts=None, w: int = 270, h: int = 480) -> Deps:
    return Deps(discoverer=FakeDiscoverer(CHANNEL, VIDEO, 50.0), transcriber=FakeTranscriber(10), llm=FakeLLM(),
                tts=tts or FakeTTS(), images=[FakeImageProvider(w, h)], face_tracker=ScriptedFaceTracker())


class FlakyTTS(FakeTTS):
    """Fails the first N synthesize() calls, to exercise stage resume."""

    def __init__(self, failures: int = 1):
        super().__init__()
        self.failures = failures

    def synthesize(self, text, out_path):
        if self.failures > 0:
            self.failures -= 1
            raise OSError("simulated TTS outage")
        return super().synthesize(text, out_path)


@pytest.fixture(scope="session")
def pipeline_run(tmp_path_factory, synthetic_source):
    """One full small-profile pipeline run that FAILS in the assets stage first and is then RESUMED.
    Shared by the e2e/resume/review/publish tests (it is the expensive part of the suite)."""
    data = tmp_path_factory.mktemp("data")
    cfg = small_config(data)
    db = Database(cfg.db_path)
    sources = make_sources(synthetic_source)
    tts = FlakyTTS(1)
    pipe = Pipeline(cfg, sources, db, make_deps(tts), random.Random(7))
    with pytest.raises(OSError):
        pipe.run("demo")
    key = pipe.run("demo")  # resumes the same video
    yield cfg, db, key
    db.close()


@pytest.fixture
def run_copy(tmp_path, pipeline_run):
    """Function-scoped private copy of the review dir + DB so tests can mutate approval state freely."""
    cfg, db, key = pipeline_run
    db.conn.commit()
    data = tmp_path / "data"
    data.mkdir()
    shutil.copytree(cfg.review_dir, data / "review")
    shutil.copy2(cfg.db_path, data / "shorts.db")
    cfg2 = cfg.model_copy(update={"data_dir": data})
    db2 = Database(cfg2.db_path)
    yield cfg2, db2, key
    db2.close()
