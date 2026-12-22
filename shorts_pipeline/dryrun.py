"""Dry run: the whole pipeline on synthetic inputs with the offline fakes (no network, no ML, no real footage)."""
from __future__ import annotations

import random
import time
from pathlib import Path

from .config import Config, NicheCfg
from .fakes import (FakeDiscoverer, FakeImageProvider, FakeLLM, FakeTTS, FakeTranscriber, ScriptedFaceTracker,
                    make_synthetic_source)
from .pipeline import Deps
from .sources import Source, SourceRegistry

DEMO_CHANNEL = "UC_demo_synthetic"
DEMO_VIDEO = "demo-video-1"


def build_dry_run(cfg: Config, niche_name: str) -> tuple[SourceRegistry, Deps]:
    """Create the synthetic source file and wire fakes. The 'demo' source is own-rights synthetic footage."""
    src_file = make_synthetic_source(cfg.data_dir / "dry_run_inputs" / "demo_source.mp4", seconds=50.0)
    # A fresh synthetic video id per dry run, so the "already processed" filter never blocks a repeat dry run.
    video_id = f"{DEMO_VIDEO}-{time.strftime('%Y%m%d%H%M%S')}"
    sources = SourceRegistry([Source(
        channel_id=DEMO_CHANNEL, name="Demo Channel (synthetic)", rights_basis="own",
        evidence="Synthetic test footage generated locally by shorts_pipeline.fakes (testsrc2 + sine).",
        credit_text="Demo Channel (synthetic)", local_files={video_id: str(src_file)})])
    if niche_name not in cfg.niches:
        cfg.niches[niche_name] = NicheCfg(name=niche_name, description="demo commentary on a city transit vote",
                                          keywords=["transit"],
                                          min_source_duration_s=30.0)
    deps = Deps(
        discoverer=FakeDiscoverer(DEMO_CHANNEL, video_id, 50.0), transcriber=FakeTranscriber(10),
        llm=FakeLLM(), tts=FakeTTS(), images=[FakeImageProvider(cfg.profile.width, cfg.profile.height)],
        face_tracker=ScriptedFaceTracker())
    return sources, deps
