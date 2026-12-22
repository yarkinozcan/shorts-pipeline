# shorts_pipeline — implementation spec

A local, $0 Python pipeline that turns rights-cleared long-form videos into narration-led
9:16 commentary Shorts, stops at a human review queue, and publishes only approved videos
(manual posting packet by default; official APIs optional).

## Non-negotiable rules (do NOT implement anything that breaks these)

1. Footage only from channels in `sources.yaml` (rights_basis: own | permission | cc_by, with an
   evidence field). `acquire` must refuse any video whose channel is not allowlisted.
2. No Content ID / fingerprint evasion features: no pitch shifting, no clip-length rules motivated by
   detection, no frame-hash tricks, no "mimic organic" staggering, no account warm-up code,
   no Playwright/Selenium/browser automation of YouTube, TikTok or Instagram.
3. Nothing is published without an approval record created by the human via `review`/`approve`.
4. Images only from licensed APIs (Wikimedia Commons, Openverse, optional Pexels). Store license,
   author, source URL per image. No DuckDuckGo/Google image scraping.
5. Every borrowed clip shows an on-screen credit ("Clip: <credit text>") and the description
   includes source credits + links.
6. Secrets only from environment variables.

## Video format

- Total 35–55 s. Narration (TTS) ≥ 60% of runtime; borrowed clips ≤ 40%, each 4–12 s.
- Four structure variants, chosen per run (weighted random from config, never the same as the
  previous video for that niche):
  1. `hook_quote_context_quote_take`: narration, clip, narration, clip, narration
  2. `claim_evidence`: narration, clip, narration
  3. `explainer`: narration, narration, clip (short), narration
  4. `two_sides`: narration, clip A, narration, clip B, narration (question)
- Narration must add something the clip doesn't (background, number, counterpoint, opinion).

## Package layout

```
shorts-pipeline/
  pyproject.toml            # deps; optional extras: [ml] faster-whisper, kokoro, mediapipe; [publish] google-api-python-client etc.
  README.md                 # setup on the user's machine (Windows + Linux), model downloads, env vars, cron/Task Scheduler
  config.example.yaml
  sources.example.yaml
  shorts_pipeline/
    __init__.py
    config.py               # pydantic or dataclass settings loaded from YAML + env
    sources.py              # allowlist model + lookup; is_allowed(channel_id)
    db.py                   # SQLite: videos, stage_runs, posts, assets, approvals. Idempotent upserts.
    discover.py             # uploads-playlist listing via YouTube Data API (requests, API key), trending topic keywords,
                            # scoring; heatmap parsing from yt-dlp JSON; peak selection (skip first/last 5%, fallback)
    acquire.py              # local/creator file first (sources.yaml can map video_id -> path); else yt-dlp --download-sections
    transcribe.py           # Transcriber protocol; FasterWhisperTranscriber (lazy import); sentence grouping with ids
    script.py               # JSON schema per structure; Ollama /api/chat with format=<schema>; validator; retry with error feedback
    assets.py               # TTS protocol: EdgeTTS (word boundaries) + Kokoro (lazy); ImageProvider protocol: Wikimedia, Openverse, Pexels
    render/
      __init__.py
      ffmpeg.py             # safe subprocess wrapper (list args, no shell), exit-code check, ffprobe helpers
      audio.py              # silence trim, measure loudness, static gain per segment, two-pass loudnorm master -14 LUFS, 48 kHz
      video.py              # FaceTracker protocol (MediaPipe lazy, OpenCV Haar fallback), EMA smoothing, scene-cut reset,
                            # crop path -> ffmpeg crop; blurred-background fallback; Ken Burns via zoompan; common profile; concat
      subtitles.py          # .ass generation from word timings, active-word highlight, safe zone ~65% height, credit overlay
      timeline.py           # builds segment list + absolute word timings from real durations
    review.py               # writes review/<video_key>/ (final.mp4, script.json, quote_context.txt, licenses.json, captions.json,
                            # index.html); approve/reject/edit captions; HTML index of the queue
    publish/
      __init__.py           # Publisher protocol + registry
      manual.py             # posting packet: per-platform folder with video + caption.txt + checklist.txt
      youtube_api.py        # videos.insert via google-api-python-client (lazy), OAuth token path from env; disclosure flag
      tiktok_api.py         # Content Posting API upload-to-inbox (drafts) via requests
      instagram_api.py      # Graph API Reels container -> publish via requests (video_url from config-provided host)
    main.py                 # CLI (argparse): run --niche X [--dry-run], review, approve <key>, reject <key> --reason, publish, status
  tests/
    conftest.py             # synthetic media fixtures made with ffmpeg (testsrc2 + sine), fake transcriber/LLM/TTS/images
    test_sources.py
    test_heatmap.py
    test_script_validator.py
    test_timeline.py
    test_subtitles.py
    test_db.py
    test_audio.py
    test_render_e2e.py      # end-to-end: synthetic slice -> final 1080x1920 30fps h264 aac yuv420p within duration budget
    test_review_publish.py  # approval gate: publish refuses unapproved; manual packet written
```

## Key logic details

### Heatmap peak
- Input: yt-dlp `heatmap` list of `{start_time, end_time, value}`.
- Ignore entries whose start is in the first or last 5% of duration. Pick max value.
- Window `[max(0, peak_start - 30), min(duration, peak_start + 60)]`.
- If heatmap missing/empty: return None; discover falls back to the middle 90 s or skips (configurable).

### Transcript → numbered sentences
- Group words into sentences on terminal punctuation or gaps > 0.7 s; cap sentence length 15 s.
- Each sentence: `{id: int, start, end, text, words:[...]}`. LLM sees `[S12 34.2–38.9] text`.

### Script schema (LLM output)
```
{
  "structure": "<variant>",
  "topic_title": str,
  "segments": [
    {"type": "narration", "text": str, "image_query": str},
    {"type": "clip", "sentence_ids": [int, ...]},
    ...
  ],
  "metadata": {"youtube_title": str (<= 70 chars), "youtube_description": str,
               "tiktok_caption": str, "instagram_caption": str, "hashtags": [str]}
}
```
Validator (pure function, heavily tested):
- segment type order matches the variant template exactly.
- clip sentence_ids exist, are contiguous and ascending; clip duration (first.start..last.end) 4–12 s.
- narration word counts: each 6–45 words; total narration words ≥ 1.5× total clip words (proxy for ≥ 60% runtime);
  estimated total 35–55 s (narration at ~2.6 words/s + clip durations).
- metadata length limits; strip leading/trailing whitespace.
- On failure: return list of error strings; script.py re-prompts with them (max 3 attempts).
- Clip times come from word boundaries of those sentences, never from the LLM.

### Timeline
- After TTS: real durations. Timeline = ordered segments with start offsets.
- Absolute word timings: narration words from TTS word boundaries (EdgeTTS gives them; Kokoro: estimate
  proportionally by character length if not available) + clip words from transcript shifted by
  (segment_start − clip_start).
- Re-check final total against 35–55 s budget; if over, fail the video (do not silently cut).

### Audio
- Per segment: trim silence (TTS only, below −45 dB), measure integrated loudness (ffmpeg ebur128 or
  loudnorm print_format=json), apply static gain toward −16 LUFS, then concat and do a two-pass loudnorm
  on the master to −14 LUFS, TP −1.5. All 48 kHz stereo. Segments < 3 s: use RMS-based gain.

### Video
- Common profile for every segment: 1080x1920, 30 fps CFR, yuv420p, libx264 crf 20 preset veryfast,
  SAR 1. Then concat demuxer (identical params) or filter concat.
- Face crop: sample detections at 5 fps, EMA smoothing (alpha configurable), detect scene cuts
  (frame-diff threshold or ffmpeg scdet) and reset smoothing at cuts, pick largest face; produce a
  piecewise-constant/linear crop x(t) and apply with ffmpeg `crop` using `sendcmd` or by splitting into
  short sub-clips; if no face in > 50% of samples: blurred-background fallback (scaled source centered
  over a blurred, zoomed copy).
- Ken Burns: `zoompan` from 1.0 → 1.08 over segment duration, image pre-scaled to 2x to avoid jitter.
- Credit overlay during clips: drawn via the .ass file (top area, small), not drawtext, so one burn pass.

### Subtitles (.ass)
- PlayResX 1080, PlayResY 1920. Bold uppercase sans (configurable font), outline 6, shadow 2.
- Group 2–4 words per caption line; active word highlighted (yellow) with `\k` or per-word events.
- MarginV so text centre sits ~65% from top. Credit style separate, top, small.
- Escape `{`, `}`, `\` in text.

### Review & publish gate
- `review` builds `review/<key>/index.html` (video tag, script, quote context ±30 s text, licenses table,
  editable caption fields shown, instructions to run approve/reject).
- `approve <key>` writes an approvals row (timestamp, optional edited captions JSON).
- `publish` iterates approved, unposted (per platform) videos and calls enabled publishers; manual is
  default. Unapproved → refuse with clear error. Record post id / packet path per platform.

### Robustness
- All ffmpeg/yt-dlp calls through `render/ffmpeg.py`: list args, `check` exit code, capture stderr tail
  into the raised error.
- stage_runs table: (video_key, stage, status, attempt, error, updated_at). `run` resumes from the first
  non-completed stage. Retry with exponential backoff for network stages only.
- Per-niche lock file to prevent overlapping runs.
- Logging via `logging`, one log file per run.

## Testing constraints (build environment)
- No GPU, no access to HuggingFace/YouTube/Ollama. All ML/network pieces behind protocols with fakes.
- Tests must run offline with `pytest -q` in < 2 minutes on 2 CPU cores. Synthetic media: ffmpeg
  `testsrc2` / `color` + `sine`, short (e.g. 20–30 s source at 640x360 to keep it fast; final render
  still 1080x1920 — you may make the profile resolution configurable and use a smaller one in most tests,
  but at least one test must produce real 1080x1920).
- Face tracker in tests: fake that returns a scripted box sequence (also test the no-face fallback).
