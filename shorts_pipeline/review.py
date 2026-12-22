"""Human review queue: writes review/<key>/ (final.mp4, script.json, quote_context.txt, licenses.json,
captions.json, index.html), and approve / reject. Rule 3: nothing is published without an approval record."""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

from .db import Database
from .sources import Source
from .transcribe import Sentence
from .utils import sha256_file

CAPTION_FIELDS = ("youtube_title", "youtube_description", "tiktok_caption", "instagram_caption", "hashtags")


class ReviewError(RuntimeError):
    pass


def build_credit_lines(clips: list[dict], images: list[dict]) -> list[str]:
    lines = ["Sources & credits:"]
    seen = set()
    for c in clips:
        line = f"Clip: {c['credit']} - {c['url']}" if c.get("url") else f"Clip: {c['credit']}"
        if line not in seen:
            seen.add(line); lines.append(line)
    for im in images:
        if im.get("provider") == "fake":
            continue
        line = f"Image: {im.get('title') or 'untitled'} by {im['author']} ({im['license']}) {im['source_url']}".strip()
        if line not in seen:
            seen.add(line); lines.append(line)
    return lines


def compose_captions(metadata: dict, credit_lines: list[str], disclose_synthetic: bool = True) -> dict:
    """Final caption set: generated metadata + mandatory source credits (rule 5) + AI-voice disclosure."""
    tags = " ".join(metadata.get("hashtags", []))
    credits = "\n".join(credit_lines)
    disc = "\nNarration: AI-generated voice." if disclose_synthetic else ""
    return {
        "youtube_title": metadata["youtube_title"],
        "youtube_description": f"{metadata['youtube_description']}\n\n{credits}{disc}\n\n{tags}".strip(),
        "tiktok_caption": f"{metadata['tiktok_caption']} {tags}".strip(),
        "instagram_caption": f"{metadata['instagram_caption']}\n\n{credits}{disc}\n\n{tags}".strip(),
        "hashtags": list(metadata.get("hashtags", [])),
    }


def quote_context_text(sentences: list[Sentence], clips: list[dict], source_label: str, margin: float = 30.0) -> str:
    out = [f"Source: {source_label}", "Lines marked '>>' are used in the video; the rest is surrounding context "
           f"(+/-{margin:.0f}s) so you can check the quote is not taken out of context.", ""]
    for n, c in enumerate(clips, 1):
        used = set(c["sentence_ids"])
        lo, hi = c["start"] - margin, c["end"] + margin
        out.append(f"=== Clip {n} ({c['start']:.1f}s-{c['end']:.1f}s of the acquired slice) ===")
        for s in sentences:
            if s.end >= lo and s.start <= hi:
                out.append(f"{'>>' if s.id in used else '  '} [S{s.id} {s.start:.1f}\u2013{s.end:.1f}] {s.text}")
        out.append("")
    return "\n".join(out)


def build_review_dir(review_root: Path, key: str, final_video: Path, script: dict, sentences: list[Sentence],
                     clips: list[dict], images: list[dict], captions: dict, timeline: dict | None,
                     source: Source, source_url: str | None) -> Path:
    d = review_root / key
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final_video, d / "final.mp4")
    (d / "script.json").write_text(json.dumps(script, indent=2, ensure_ascii=False), encoding="utf-8")
    label = f"{source.name} ({source.rights_basis}) {source_url or ''}".strip()
    (d / "quote_context.txt").write_text(quote_context_text(sentences, clips, label), encoding="utf-8")
    licenses = {"clip_sources": [{"channel": source.name, "channel_id": source.channel_id,
                                  "rights_basis": source.rights_basis, "evidence": source.evidence,
                                  "credit": source.credit_text, "url": source_url}],
                "images": images}
    (d / "licenses.json").write_text(json.dumps(licenses, indent=2, ensure_ascii=False), encoding="utf-8")
    (d / "captions.json").write_text(json.dumps(captions, indent=2, ensure_ascii=False), encoding="utf-8")
    if timeline is not None:
        (d / "timeline.json").write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    (d / "index.html").write_text(render_index_html(key, script, captions, licenses,
                                                    (d / "quote_context.txt").read_text(encoding="utf-8")),
                                  encoding="utf-8")
    return d


def render_index_html(key: str, script: dict, captions: dict, licenses: dict, quote_ctx: str) -> str:
    e = html.escape
    segs = "".join(
        f"<tr><td>{i}</td><td>{e(str(s.get('type')))}</td><td>{e(str(s.get('text') or s.get('sentence_ids') or ''))}</td></tr>"
        for i, s in enumerate(script.get("segments", [])))
    imgs = "".join(
        f"<tr><td>{e(str(i.get('title', '')))}</td><td>{e(str(i.get('author', '')))}</td>"
        f"<td>{e(str(i.get('license', '')))}</td><td>{e(str(i.get('source_url', '')))}</td></tr>"
        for i in licenses.get("images", []))
    clips = "".join(
        f"<tr><td>{e(c['channel'])}</td><td>{e(c['rights_basis'])}</td><td>{e(c['evidence'])}</td><td>{e(c['credit'])}</td></tr>"
        for c in licenses.get("clip_sources", []))
    caps = "".join(
        f"<h4>{e(k)}</h4><textarea readonly rows='5' cols='90'>{e(v if isinstance(v, str) else ' '.join(v))}</textarea>"
        for k, v in captions.items())
    k = e(key)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Review {k}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:960px;margin:2em auto;padding:0 1em}}
video{{max-height:640px;border:1px solid #ccc}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 8px;vertical-align:top}}
pre{{background:#f5f5f5;padding:1em;overflow:auto}}code{{background:#eee;padding:2px 4px}}</style></head><body>
<h1>Review: {k}</h1><p>Topic: <b>{e(str(script.get('topic_title', '')))}</b> &middot; structure: <code>{e(str(script.get('structure', '')))}</code></p>
<video src="final.mp4" controls></video>
<h2>Script</h2><table><tr><th>#</th><th>type</th><th>text / sentence ids</th></tr>{segs}</table>
<h2>Quote context (check nothing is taken out of context)</h2><pre>{e(quote_ctx)}</pre>
<h2>Footage rights</h2><table><tr><th>channel</th><th>basis</th><th>evidence</th><th>on-screen credit</th></tr>{clips}</table>
<h2>Image licences</h2><table><tr><th>title</th><th>author</th><th>licence</th><th>source</th></tr>{imgs}</table>
<h2>Captions (edit <code>captions.json</code> in this folder before approving; shown read-only here)</h2>{caps}
<h2>Decision</h2><p>Nothing is published until you approve. In a terminal:</p>
<pre>python -m shorts_pipeline.main approve {k}
python -m shorts_pipeline.main reject {k} --reason "why"</pre></body></html>"""


def build_clip_review_dir(review_root: Path, key: str, final_video: Path, clip: dict, sentences: list[Sentence],
                          info: dict, captions: dict, source: Source, source_url: str | None, rank: int,
                          total: int) -> Path:
    """Review folder for one `format: clips` Short (no narration, so no script or image licences)."""
    d = review_root / key
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final_video, d / "final.mp4")
    (d / "clip.json").write_text(json.dumps({**clip, **info, "rank": rank, "of": total}, indent=2,
                                            ensure_ascii=False), encoding="utf-8")
    label = f"{source.name} ({source.rights_basis}) {source_url or ''}".strip()
    parts = ([info["question"]] if info.get("question") else []) + [info]
    ctx = quote_context_text(sentences, parts, label)
    (d / "quote_context.txt").write_text(ctx, encoding="utf-8")
    licenses = {"clip_sources": [{"channel": source.name, "channel_id": source.channel_id,
                                  "rights_basis": source.rights_basis, "evidence": source.evidence,
                                  "credit": source.credit_text, "url": source_url}], "images": []}
    (d / "licenses.json").write_text(json.dumps(licenses, indent=2, ensure_ascii=False), encoding="utf-8")
    (d / "captions.json").write_text(json.dumps(captions, indent=2, ensure_ascii=False), encoding="utf-8")
    e = html.escape
    k = e(key)
    caps = "".join(
        f"<h4>{e(n)}</h4><textarea readonly rows='4' cols='90'>{e(v if isinstance(v, str) else ' '.join(v))}</textarea>"
        for n, v in captions.items())
    (d / "index.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>Review {k}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:960px;margin:2em auto;padding:0 1em}}
video{{max-height:640px;border:1px solid #ccc}}pre{{background:#f5f5f5;padding:1em;overflow:auto}}
code{{background:#eee;padding:2px 4px}}td,th{{border:1px solid #ccc;padding:4px 8px}}table{{border-collapse:collapse}}</style>
</head><body><h1>Clip {rank} of {total}: {e(clip.get('hook_title', ''))}</h1>
<p>Virality score <b>{e(str(clip.get('score')))}/10</b> (AI {e(str(clip.get('llm_score', clip.get('score'))))}/10{
    '' if clip.get('replay_heat') is None else f", viewer replays {clip['replay_heat']:.2f}"}) &middot; {e(clip.get('reason', ''))}<br>
{"Question " + format(info['question']['start'], '.1f') + "&ndash;" + format(info['question']['end'], '.1f') + "s, then answer "
   if info.get('question') else "Source "}{info['start']:.1f}s&ndash;{info['end']:.1f}s of the fetched window &middot; <code>{k}</code></p>
<video src="final.mp4" controls></video>
<h2>Context (check the clip is not taken out of context)</h2><pre>{e(ctx)}</pre>
<h2>Footage rights</h2><table><tr><th>channel</th><th>basis</th><th>evidence</th></tr>
<tr><td>{e(source.name)}</td><td>{e(source.rights_basis)}</td><td>{e(source.evidence)}</td></tr></table>
<h2>Captions (edit <code>captions.json</code> before approving)</h2>{caps}
<h2>Decision</h2><pre>python -m shorts_pipeline.main approve {k}
python -m shorts_pipeline.main reject {k} --reason "why"</pre></body></html>""", encoding="utf-8")
    return d


def write_queue_index(db: Database, review_root: Path) -> Path:
    e = html.escape
    review_root.mkdir(parents=True, exist_ok=True)
    rows = ""
    for v in db.list_videos():
        a = db.get_approval(v["video_key"])
        rows += (f"<tr><td><a href='{e(v['video_key'])}/index.html'>{e(v['video_key'])}</a></td><td>{e(v['niche'])}</td>"
                 f"<td>{e(v['status'])}</td><td>{e(a['status'] if a else '-')}</td><td>{e(v['title'] or '')}</td></tr>")
    p = review_root / "index.html"
    p.write_text("<!doctype html><meta charset='utf-8'><title>Review queue</title><h1>Review queue</h1>"
                 "<table border=1 cellpadding=4><tr><th>video</th><th>niche</th><th>status</th><th>decision</th>"
                 f"<th>title</th></tr>{rows}</table>", encoding="utf-8")
    return p


def _load_captions(review_root: Path, key: str) -> dict:
    p = review_root / key / "captions.json"
    if not p.is_file():
        raise ReviewError(f"no review folder for {key!r} ({p} missing)")
    try:
        caps = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ReviewError(f"captions.json is not valid JSON: {e}") from e
    missing = [f for f in CAPTION_FIELDS if f not in caps]
    if missing:
        raise ReviewError(f"captions.json is missing fields {missing}")
    if len(caps["youtube_title"].strip()) > 70 or not caps["youtube_title"].strip():
        raise ReviewError("youtube_title must be 1-70 characters")
    return caps


def is_test_only(review_root: Path, key: str) -> bool:
    """True when any footage of this Short came from test mode (allowlist skipped)."""
    p = review_root / key / "licenses.json"
    if not p.is_file():
        return False
    try:
        lic = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return True  # unreadable rights record: treat as unapprovable
    return any(c.get("rights_basis") == "test_only" for c in lic.get("clip_sources", []))


TEST_ONLY_MSG = ("{key!r} was made in test mode from a channel that is not in sources.yaml. "
                 "Test Shorts can never be approved or published.")


def approve(db: Database, review_root: Path, key: str) -> dict:
    """Record the human's approval, snapshotting the (possibly edited) captions and the video hash."""
    v = db.get_video(key)
    if v is None:
        raise ReviewError(f"unknown video {key!r}")
    if v["status"] not in ("review", "approved", "rejected"):
        raise ReviewError(f"video {key!r} is {v['status']!r}, not in the review queue")
    if is_test_only(review_root, key):
        raise ReviewError(TEST_ONLY_MSG.format(key=key))
    final = review_root / key / "final.mp4"
    if not final.is_file():
        raise ReviewError(f"{final} does not exist")
    caps = _load_captions(review_root, key)
    db.set_approval(key, "approved", edited_captions=caps, final_sha256=sha256_file(final))
    db.upsert_video(key, v["niche"], status="approved")
    return caps


def reject(db: Database, key: str, reason: str) -> None:
    v = db.get_video(key)
    if v is None:
        raise ReviewError(f"unknown video {key!r}")
    if not reason or not reason.strip():
        raise ReviewError("a rejection reason is required")
    db.set_approval(key, "rejected", reason=reason.strip())
    db.upsert_video(key, v["niche"], status="rejected")
