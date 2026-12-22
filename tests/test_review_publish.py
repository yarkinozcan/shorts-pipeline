"""Approval gate (rule 3): nothing is published without a human approval record."""
import json

import pytest

from shorts_pipeline import review as rv
from shorts_pipeline.main import main
from shorts_pipeline.publish import NotApprovedError, build_publishers, check_gate, dispatch, publish_all
from shorts_pipeline.publish.manual import ManualPublisher


def test_review_folder_contents(pipeline_run):
    cfg, db, key = pipeline_run
    d = cfg.review_dir / key
    for name in ("final.mp4", "script.json", "quote_context.txt", "licenses.json", "captions.json", "index.html"):
        assert (d / name).is_file(), name
    html = (d / "index.html").read_text()
    assert "<video" in html and "approve " + key in html and "Quote context" in html
    lic = json.loads((d / "licenses.json").read_text())
    assert lic["clip_sources"][0]["evidence"] and lic["images"]
    assert ">>" in (d / "quote_context.txt").read_text()
    assert (cfg.review_dir / "index.html").is_file()


def test_html_is_escaped():
    html = rv.render_index_html("k<script>", {"topic_title": "<b>x</b>", "segments": [{"type": "narration", "text": "<img onerror=1>"}]},
                                {"youtube_title": "</textarea><script>"}, {"clip_sources": [], "images": []}, "<q>")
    assert "<script>" not in html and "&lt;img onerror=1&gt;" in html


def test_publish_refuses_unapproved(run_copy):
    cfg, db, key = run_copy
    with pytest.raises(NotApprovedError, match="not approved"):
        check_gate(db, cfg.review_dir, key)
    with pytest.raises(NotApprovedError):
        dispatch(db, cfg, key, ManualPublisher())
    assert publish_all(db, cfg, [ManualPublisher()]) == []            # unapproved videos are never iterated
    assert not (cfg.packets_dir / key).exists()


def test_cli_publish_unapproved_exits_nonzero(run_copy, monkeypatch, capsys):
    cfg, db, key = run_copy
    monkeypatch.setenv("SHORTS_DATA_DIR", str(cfg.data_dir))
    assert main(["publish", "--key", key]) == 2
    assert "not approved" in capsys.readouterr().err
    assert not (cfg.packets_dir / key).exists()


def test_approve_then_publish_writes_manual_packet(run_copy):
    cfg, db, key = run_copy
    rv.approve(db, cfg.review_dir, key)
    assert db.is_approved(key) and db.get_video(key)["status"] == "approved"
    res = publish_all(db, cfg, build_publishers(cfg))
    assert len(res) == 1 and res[0][2].status == "packet"
    for plat in ("youtube", "tiktok", "instagram"):
        d = cfg.packets_dir / key / plat
        assert (d / "video.mp4").is_file() and (d / "caption.txt").read_text().strip() and "[ ]" in (d / "checklist.txt").read_text()
    assert "Clip: Test Channel" in (cfg.packets_dir / key / "youtube" / "caption.txt").read_text()
    assert db.get_video(key)["status"] == "published" and db.has_successful_post(key, "manual")
    assert publish_all(db, cfg, build_publishers(cfg)) == []           # idempotent: already published
    assert dispatch(db, cfg, key, ManualPublisher()) is None


def test_edited_captions_are_used(run_copy):
    cfg, db, key = run_copy
    p = cfg.review_dir / key / "captions.json"
    caps = json.loads(p.read_text())
    caps["tiktok_caption"] = "MY EDITED TIKTOK CAPTION"
    p.write_text(json.dumps(caps))
    rv.approve(db, cfg.review_dir, key)
    publish_all(db, cfg, [ManualPublisher()])
    assert "MY EDITED TIKTOK CAPTION" in (cfg.packets_dir / key / "tiktok" / "caption.txt").read_text()


def test_invalid_edited_captions_block_approval(run_copy):
    cfg, db, key = run_copy
    p = cfg.review_dir / key / "captions.json"
    caps = json.loads(p.read_text())
    caps["youtube_title"] = "x" * 80
    p.write_text(json.dumps(caps))
    with pytest.raises(rv.ReviewError, match="70"):
        rv.approve(db, cfg.review_dir, key)
    p.write_text("{not json")
    with pytest.raises(rv.ReviewError, match="JSON"):
        rv.approve(db, cfg.review_dir, key)
    assert not db.is_approved(key)


def test_video_changed_after_approval_is_refused(run_copy):
    cfg, db, key = run_copy
    rv.approve(db, cfg.review_dir, key)
    with open(cfg.review_dir / key / "final.mp4", "ab") as f:
        f.write(b"tamper")
    with pytest.raises(NotApprovedError, match="changed after approval"):
        check_gate(db, cfg.review_dir, key)


def test_tampered_video_raises_in_publish_all(run_copy):
    cfg, db, key = run_copy
    rv.approve(db, cfg.review_dir, key)
    (cfg.review_dir / key / "final.mp4").write_bytes(b"other")
    with pytest.raises(NotApprovedError):
        publish_all(db, cfg, [ManualPublisher()])
    assert not (cfg.packets_dir / key).exists()


def test_rejected_video_cannot_be_published_and_needs_reason(run_copy):
    cfg, db, key = run_copy
    with pytest.raises(rv.ReviewError):
        rv.reject(db, key, "  ")
    rv.reject(db, key, "quote is out of context")
    assert db.get_video(key)["status"] == "rejected"
    with pytest.raises(NotApprovedError, match="rejected"):
        dispatch(db, cfg, key, ManualPublisher())
    with pytest.raises(rv.ReviewError):
        rv.approve(db, cfg.review_dir, "no-such-key")


def test_failed_publisher_is_recorded_and_retryable(run_copy):
    cfg, db, key = run_copy
    rv.approve(db, cfg.review_dir, key)

    class Boom:
        platform = "boom"

        def publish(self, req):
            raise RuntimeError("api down")

    with pytest.raises(RuntimeError):
        dispatch(db, cfg, key, Boom())
    assert db.get_post(key, "boom")["status"] == "failed" and not db.has_successful_post(key, "boom")
