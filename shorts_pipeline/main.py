"""CLI: run | try | review | approve | reject | publish | status."""
from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

from . import review as rv
from .config import Config, ConfigError, load_config
from .db import Database
from .publish import NotApprovedError, build_publishers, dispatch, publish_all
from .render import ffmpeg as ff
from .sources import SourceRegistry
from .utils import LockHeld, niche_lock, setup_run_logging

log = logging.getLogger("shorts_pipeline.main")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="shorts_pipeline", description="Rights-cleared commentary Shorts pipeline")
    p.add_argument("--config", help="config YAML (default: $SHORTS_CONFIG or built-in defaults)")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="produce one video and stop at the review queue")
    r.add_argument("--niche", required=True)
    r.add_argument("--dry-run", action="store_true", help="synthetic inputs + fakes; no network, no ML")
    r.add_argument("--seed", type=int, help="seed for structure choice")
    r.add_argument("--data-dir", help="override data dir (dry runs default to <data_dir>/dry_run)")
    r.add_argument("--small", action="store_true", help="(dry run) render at 540x960 for speed")
    r.add_argument("--language", choices=["en", "tr"], help="output language (default: config, else en)")
    r.add_argument("--playbook", help="follow data/playbooks/<NAME>.md (default: the niche's own, if any)")
    r.add_argument("--format", choices=["clips", "commentary"],
                   help="clips = pure cuts with subtitles (default); commentary = AI narration + clips")
    sub.add_parser("review", help="list the review queue and (re)write review/index.html")
    a = sub.add_parser("approve", help="approve a video (snapshots captions.json)")
    a.add_argument("key")
    j = sub.add_parser("reject", help="reject a video")
    j.add_argument("key")
    j.add_argument("--reason", required=True)
    pb = sub.add_parser("publish", help="publish approved videos with the enabled publishers (default: manual packet)")
    pb.add_argument("--key", help="only this video")
    sub.add_parser("status", help="show all videos and their state")
    b = sub.add_parser("playbook", help="learn a viral-Shorts playbook from the most-viewed Shorts of a niche")
    b.add_argument("--name", required=True, help="playbook name, e.g. football (saved as data/playbooks/football.md)")
    b.add_argument("--query", action="append", default=[],
                   help="YouTube search terms; repeat for several, e.g. --query \"futbol yorum\" --query \"Ahmet Çakar\"")
    b.add_argument("--hashtag", action="append", default=[],
                   help="a hashtag (beşiktaş, #beşiktaş or a youtube.com/hashtag/... link); repeat for several")
    b.add_argument("--recent", type=int, default=0,
                   help="also take the N newest Shorts per query/hashtag (what works right now)")
    b.add_argument("--recent-days", type=int, default=30, help="how new 'recent' is, in days")
    b.add_argument("--fresh", action="store_true",
                   help="redo the research and cut study even if a recent one with the same settings is saved")
    b.add_argument("--study", type=int, default=0,
                   help="cut study: for N Shorts find the long video they were cut from and learn how they were cut "
                        "(subtitles via yt-dlp, no video download; takes ~30 s per Short)")
    b.add_argument("--niche", help="one line describing the niche (default: the queries)")
    b.add_argument("--region", default=None, help="2-letter region, e.g. TR")
    b.add_argument("--language", choices=["en", "tr"], help="research + playbook language (default: config)")
    b.add_argument("--days", type=int, default=365, help="only Shorts published in the last N days")
    b.add_argument("--per-query", type=int, default=50, help="Shorts per query (search costs 100 quota units/page)")
    b.add_argument("--captions", action="store_true",
                   help="also read each Short's opening line from its subtitles via yt-dlp (no video download)")
    rc = sub.add_parser("recut", help="re-cut one Short by hand: pick the question and answer sentences")
    rc.add_argument("key", help="the Short to change, e.g. try-20261220-193900-c2")
    rc.add_argument("--answer", help="answer sentences, e.g. 23-30 (see transcript.txt in its review folder)")
    rc.add_argument("--question", help="question sentences played first, e.g. 21-22; 'none' to remove it")
    rc.add_argument("--hook", help="new on-screen hook title")
    rc.add_argument("--question-layout", choices=["auto", "speaker", "stack", "split", "wide"],
                    help="stack = whole frame on top (on-screen graphics) + speaker below; wide = whole frame")
    rc.add_argument("--answer-layout", choices=["auto", "speaker", "stack", "split", "wide"])
    rc.add_argument("--no-photos", action="store_true", help="remove the photo cards")
    rc.add_argument("--fake", action="store_true", help="offline: placeholder photos (testing)")
    t = sub.add_parser("try", help="make one Short from ONE YouTube URL (allowlisted channel) or local video file")
    t.add_argument("target", help="YouTube video URL, or path to a local video file")
    t.add_argument("--fake", action="store_true",
                   help="no AI models: placeholder transcript/script/voice/images, real footage, real render")
    t.add_argument("--start", type=float, help="start of the 90 s window in seconds (default: heatmap peak or middle)")
    t.add_argument("--topic", help="one line telling the script writer what the commentary is about")
    t.add_argument("--rights", choices=["own", "permission", "cc_by"], default="own",
                   help="(local file) your right to use it; permission/cc_by need --evidence")
    t.add_argument("--evidence", help="(local file) where the proof of permission or licence is")
    t.add_argument("--credit", help="(local file) on-screen credit text; default: file name")
    t.add_argument("--test-mode", action="store_true",
                   help="private testing: accept any YouTube channel; those Shorts can never be approved or published")
    t.add_argument("--small", action="store_true", help="render at 540x960 for speed")
    t.add_argument("--seed", type=int, help="seed for structure choice")
    t.add_argument("--language", choices=["en", "tr"], help="output language (default: config, else en)")
    t.add_argument("--playbook", help="follow data/playbooks/<NAME>.md (default: the niche's own, if any)")
    t.add_argument("--format", choices=["clips", "commentary"],
                   help="clips = pure cuts with subtitles (default); commentary = AI narration + clips")
    return p


def cmd_try(cfg: Config, args) -> int:
    from .pipeline import apply_language
    from .trial import TryError, TryPipeline, build_try_deps, target_from_file, target_from_url, try_niche

    apply_language(cfg, args.language)
    if args.format:
        cfg.format = args.format
    if args.playbook:
        cfg.clips.playbook = args.playbook
    if args.small:
        cfg.profile.width, cfg.profile.height = 540, 960
    log_path = setup_run_logging(cfg.logs_dir, "try")
    log.info("log file: %s", log_path)
    niche = try_niche(cfg, args.topic)
    try:
        p = Path(args.target)
        if p.exists():
            target = target_from_file(p, args.rights, args.evidence, args.credit, args.start, niche)
        else:
            target = target_from_url(args.target, SourceRegistry.from_file(cfg.sources_file), args.start, niche,
                                         test_mode=args.test_mode or cfg.test_mode)
    except TryError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    deps = build_try_deps(cfg, target, args.fake)
    db = _open(cfg)
    try:
        with niche_lock(cfg.locks_dir, niche.name):
            key = TryPipeline(cfg, target.sources, db, deps, random.Random(args.seed), target=target).run(niche.name)
        print(f"\nsource: {target.candidate.title} [{target.window[0]:.0f}-{target.window[1]:.0f}s]")
        _print_result(cfg, key, "")
        if args.fake:
            print("note: --fake run: transcript, titles and any narration are placeholders; crop and render are real")
        return 0
    finally:
        db.close()


def _open(cfg: Config) -> Database:
    return Database(cfg.db_path)


def cmd_run(cfg: Config, args) -> int:
    from .dryrun import build_dry_run
    from .pipeline import Pipeline, apply_language, build_real_deps

    apply_language(cfg, args.language)
    if args.format:
        cfg.format = args.format
    if args.playbook:
        cfg.clips.playbook = args.playbook
    if args.dry_run:
        if args.data_dir is None:
            cfg.data_dir = cfg.data_dir / "dry_run"
        if args.small:
            cfg.profile.width, cfg.profile.height = 540, 960
    log_path = setup_run_logging(cfg.logs_dir, f"run-{args.niche}")
    log.info("log file: %s", log_path)
    db = _open(cfg)
    try:
        if args.dry_run:
            sources, deps = build_dry_run(cfg, args.niche)
        else:
            sources = SourceRegistry.from_file(cfg.sources_file)
            deps = build_real_deps(cfg)
        with niche_lock(cfg.locks_dir, args.niche):
            key = Pipeline(cfg, sources, db, deps, random.Random(args.seed)).run(args.niche, allow_default_niche=args.dry_run)
        env = f"SHORTS_DATA_DIR={cfg.data_dir} " if args.dry_run else ""
        _print_result(cfg, key, env)
        return 0
    finally:
        db.close()


def cmd_playbook(cfg: Config, args) -> int:
    from .config import secret
    from .languages import get_language
    from .pipeline import apply_language
    from .playbook import ShortsResearcher, build_playbook
    from .script import OllamaLLM

    apply_language(cfg, args.language)
    lang = get_language(cfg.language)
    if not args.query and not args.hashtag:
        print("error: give at least one --query or --hashtag", file=sys.stderr)
        return 2
    setup_run_logging(cfg.logs_dir, f"playbook-{args.name}")
    path = build_playbook(OllamaLLM(cfg.ollama.base_url, cfg.ollama.model, cfg.ollama.timeout_s, cfg.ollama.temperature),
                          ShortsResearcher(secret(cfg.youtube_api_key_env)), cfg.playbooks_dir,
                          args.name, args.niche or ", ".join(args.query + args.hashtag), args.query, args.region, lang.code,
                          lang.name, args.days, args.per_query, args.captions, hashtags=args.hashtag,
                          recent=args.recent, recent_days=args.recent_days, study_count=args.study,
                          fresh=args.fresh)
    print(f"\nPlaybook written: {path}\nRead it, edit anything you disagree with, then use it with:\n"
          f"  python -m shorts_pipeline.main try <url> --playbook {args.name}")
    return 0


def _ids(spec: str) -> list[int]:
    a, _, b = spec.upper().replace("S", "").partition("-")
    lo, hi = int(a), int(b or a)
    if hi < lo:
        raise ValueError(f"bad range {spec!r}")
    return list(range(lo, hi + 1))


def cmd_recut(cfg: Config, args) -> int:
    import json
    import re

    from .clipplan import validate_clip_plan
    from .config import NicheCfg
    from .pipeline import Deps, Pipeline
    from .render.video import make_face_tracker
    from .sources import Source

    m = re.fullmatch(r"(.+)-c(\d+)", args.key)
    work = cfg.work_dir / m.group(1) if m else None
    if not m or not (work / "clip_plan.json").is_file():
        print(f"error: {args.key} is not a Short from a clips run (expected <run>-c<N>)", file=sys.stderr)
        return 2
    parent, rank = m.group(1), int(m.group(2))
    plan = json.loads((work / "clip_plan.json").read_text(encoding="utf-8"))
    if not 1 <= rank <= len(plan["clips"]):
        print(f"error: {parent} has {len(plan['clips'])} Shorts", file=sys.stderr)
        return 2
    c = plan["clips"][rank - 1]
    try:
        if args.answer:
            c["sentence_ids"] = _ids(args.answer)
        if args.question:
            c["question_ids"] = [] if args.question.lower() in ("none", "-", "0") else _ids(args.question)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.hook:
        c["hook_title"] = args.hook
    if args.question_layout:
        c["question_layout"] = args.question_layout
    if args.answer_layout:
        c["answer_layout"] = args.answer_layout
    if args.no_photos:
        c["visuals"] = []
    db = _open(cfg)
    try:
        if args.fake:
            from .fakes import FakeImageProvider
            images = [FakeImageProvider(cfg.profile.width, cfg.profile.height)]
        else:
            from .pipeline import make_image_providers
            images = make_image_providers(cfg) if c.get("visuals") else []
        pipe = Pipeline(cfg, SourceRegistry([]), db, Deps(None, None, None, None, images, make_face_tracker(cfg.face)),
                        random.Random())
        sentences = pipe._sentences(work)
        errs = validate_clip_plan({"clips": [c]}, sentences, cfg.clips)
        if errs:
            print("error: " + "; ".join(errs), file=sys.stderr)
            return 2
        lic = json.loads((cfg.review_dir / args.key / "licenses.json").read_text(encoding="utf-8"))["clip_sources"][0]
        source = Source(channel_id=lic["channel_id"], name=lic["channel"], rights_basis=lic["rights_basis"],
                        evidence=lic["evidence"], credit_text=lic["credit"])
        cand = json.loads((work / "candidate.json").read_text(encoding="utf-8"))["candidate"]
        row = db.get_video(parent)
        niche_name = (row["niche"] if row is not None else None) or "try"
        niche = cfg.niches.get(niche_name) or NicheCfg(name=niche_name)
        entry = pipe.render_child(parent, niche, work, rank, c, len(plan["clips"]), sentences,
                                  [w for s in sentences for w in s.words], ff.duration(work / "source.mp4"),
                                  cand, source)
        (work / "clip_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
        kids_p = work / "children.json"
        kids = json.loads(kids_p.read_text(encoding="utf-8")) if kids_p.is_file() else []
        kids = [entry if k["key"] == entry["key"] else k for k in kids]
        kids_p.write_text(json.dumps(kids, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        db.close()
    q = f"question S{c['question_ids'][0]}-S{c['question_ids'][-1]}, then " if c.get("question_ids") else ""
    print(f"\nRe-cut {args.key}: {q}answer S{c['sentence_ids'][0]}-S{c['sentence_ids'][-1]} "
          f"({entry['duration']:.0f}s)\n  video: {entry['final']}")
    return 0


def _print_result(cfg: Config, key: str, env: str) -> None:
    children = cfg.work_dir / key / "children.json"
    if children.is_file():
        import json
        kids = json.loads(children.read_text(encoding="utf-8"))
        print(f"\nDONE: {len(kids)} Short(s) from {key}, best first:")
        for k in kids:
            why = f"AI {k.get('llm_score', k['score'])}" + ("" if k.get("replay_heat") is None
                                                            else f", replays {k['replay_heat']:.2f}")
            q = ", question + answer" if k.get("question") else ""
            print(f"  [{k['score']}/10: {why}] {k['key']}  {k['hook_title']}  "
                  f"({k.get('duration', k['end'] - k['start']):.0f}s{q})")
            print(f"         video: {k['final']}")
        print(f"Review page: {cfg.review_dir / 'index.html'}")
        if kids:
            print(f"Next: {env}python -m shorts_pipeline.main approve {kids[0]['key']}   "
                  "(nothing is published until you approve)")
        return
    final = cfg.review_dir / key / "final.mp4"
    print(f"\nDONE: {key}\n  final video : {final}\n  review page : {cfg.review_dir / key / 'index.html'}")
    print(f"  streams     : {ff.stream_summary(final)}")
    print(f"Next: {env}python -m shorts_pipeline.main approve {key}   (nothing is published until you approve)")


def cmd_review(cfg: Config, args) -> int:
    db = _open(cfg)
    try:
        idx = rv.write_queue_index(db, cfg.review_dir)
        queue = db.list_videos(status="review")
        for v in queue:
            print(f"{v['video_key']}\t{v['title']}\t{cfg.review_dir / v['video_key'] / 'index.html'}")
        print(f"{len(queue)} video(s) awaiting review; queue page: {idx}")
        return 0
    finally:
        db.close()


def cmd_approve(cfg: Config, args) -> int:
    db = _open(cfg)
    try:
        rv.approve(db, cfg.review_dir, args.key)
        print(f"approved {args.key} (captions snapshot + file hash recorded). Run `publish` to produce the packet.")
        return 0
    finally:
        db.close()


def cmd_reject(cfg: Config, args) -> int:
    db = _open(cfg)
    try:
        rv.reject(db, args.key, args.reason)
        print(f"rejected {args.key}")
        return 0
    finally:
        db.close()


def cmd_publish(cfg: Config, args) -> int:
    db = _open(cfg)
    try:
        pubs = build_publishers(cfg)
        if args.key:
            for p in pubs:
                res = dispatch(db, cfg, args.key, p)  # raises NotApprovedError for unapproved videos
                print(f"{args.key} -> {p.platform}: {res.status + ' ' + str(res.ref) if res else 'already done'}")
        else:
            results = publish_all(db, cfg, pubs)
            for key, plat, res in results:
                print(f"{key} -> {plat}: {res.status + ' ' + str(res.ref) if res else 'already done'}")
            if not results:
                print("nothing approved and unposted")
        return 0
    finally:
        db.close()


def cmd_status(cfg: Config, args) -> int:
    db = _open(cfg)
    try:
        for v in db.list_videos():
            ap = db.get_approval(v["video_key"])
            posts = [r["platform"] + ":" + r["status"] for r in db.conn.execute(
                "SELECT platform, status FROM posts WHERE video_key=?", (v["video_key"],))]
            print(f"{v['video_key']}\t{v['status']}\tapproval={ap['status'] if ap else '-'}\tposts={','.join(posts) or '-'}")
        return 0
    finally:
        db.close()


COMMANDS = {"run": cmd_run, "review": cmd_review, "approve": cmd_approve, "reject": cmd_reject,
            "publish": cmd_publish, "status": cmd_status, "try": cmd_try,
            "playbook": cmd_playbook, "recut": cmd_recut}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        cfg = load_config(args.config)
        if args.cmd == "run" and args.data_dir:
            cfg.data_dir = Path(args.data_dir).resolve()
        return COMMANDS[args.cmd](cfg, args)
    except (ConfigError, rv.ReviewError, NotApprovedError, LockHeld, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - CLI boundary: report, non-zero exit
        log.exception("unhandled error")
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
