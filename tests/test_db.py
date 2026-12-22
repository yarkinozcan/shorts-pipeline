import pytest

from shorts_pipeline.db import Database


@pytest.fixture
def db():
    d = Database(":memory:")
    yield d
    d.close()


def test_upsert_video_is_idempotent(db):
    db.upsert_video("k1", "n", status="running", title="a")
    db.upsert_video("k1", "n", title="b")
    rows = db.list_videos()
    assert len(rows) == 1 and rows[0]["title"] == "b" and rows[0]["status"] == "running"
    with pytest.raises(ValueError):
        db.upsert_video("k1", "n", status="bogus")
    with pytest.raises(ValueError):
        db.upsert_video("k1", "n", nonsense=1)


def test_stage_runs_attempts_and_status(db):
    db.set_stage("k", "assets", "running")
    db.set_stage("k", "assets", "failed", "boom")
    db.set_stage("k", "assets", "running")
    db.set_stage("k", "assets", "completed")
    assert db.stage_status("k", "assets") == "completed" and db.stage_attempts("k", "assets") == 2
    assert db.stage_status("k", "nope") is None
    with pytest.raises(ValueError):
        db.set_stage("k", "x", "weird")


def test_assets_upsert(db):
    db.add_asset("k", "image", "/a.png", "CC0", "me", "http://x", "t")
    db.add_asset("k", "image", "/a.png", "CC BY 4.0", "me", "http://x", "t")
    a = db.list_assets("k", "image")
    assert len(a) == 1 and a[0]["license"] == "CC BY 4.0"


def test_approvals_and_posts(db):
    assert not db.is_approved("k")
    db.set_approval("k", "approved", edited_captions={"a": 1}, final_sha256="abc")
    assert db.is_approved("k") and db.get_approval("k")["final_sha256"] == "abc"
    db.set_approval("k", "rejected", reason="no")
    assert not db.is_approved("k")
    with pytest.raises(ValueError):
        db.set_approval("k", "maybe")
    assert not db.has_successful_post("k", "youtube")
    db.record_post("k", "youtube", "failed", detail="x")
    assert not db.has_successful_post("k", "youtube")
    db.record_post("k", "youtube", "posted", "id1")
    db.record_post("k", "youtube", "posted", "id1")
    assert db.has_successful_post("k", "youtube")


def test_last_structure_and_used_sources_and_resumable(db):
    db.upsert_video("a", "n", structure="explainer", source_video_id="v1", status="review")
    db.upsert_video("b", "n", structure="two_sides", source_video_id="v2", status="failed")
    db.upsert_video("c", "other", structure="claim_evidence")
    assert db.last_structure("n") == "two_sides"
    assert db.last_structure("n", exclude_key="b") == "explainer"
    assert db.last_structure("none") is None
    assert db.used_source_ids("n") == {"v1"}          # failed videos free their source again
    assert db.resumable_video("n")["video_key"] == "b"
