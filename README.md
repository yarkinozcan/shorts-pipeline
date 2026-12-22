# shorts-pipeline

A local, $0 tool that turns long videos (podcasts, talk shows, interviews) into vertical 9:16 Shorts for YouTube
Shorts, TikTok and Instagram Reels. It runs on your own PC, with an NVIDIA GPU recommended.

The tool:

- picks the best moments with a local AI model, guided by a playbook learned from viral Shorts in your niche;
- frames whoever is talking;
- burns in modern word-by-word subtitles;
- stops at a review queue.

**Nothing is ever published without your approval.** By default, "publish" only writes a posting packet that you
upload by hand.

```
paste a link -> fetch the most-replayed window -> transcribe (Whisper) -> find speakers -> AI picks 1-3 moments
             -> render each as its own Short (crop/layout + subtitles) -> REVIEW -> you approve -> publish packet
```

It has a **desktop app** (Windows first) for everyday use, and a **command line** for everything else.

---

## Current status (December 2026)

| Area | State |
|---|---|
| Clip mode end to end (`try` on a YouTube link or local file) | **Works** on a Windows 11 PC with an NVIDIA GPU: Whisper `large-v3` on GPU, Ollama `qwen2.5:14b-instruct`, FFmpeg 9.1 |
| Turkish (`--language tr`) and English | Works: transcription, titles and subtitles with correct Turkish capitals (i → İ) |
| Speaker framing, auto layouts (speaker / stack / split), question → answer jump cut | Works; tuned by eye on Turkish football talk shows |
| Desktop app + Desktop shortcut | Works (starts with `pythonw`, no console). Updates are live because it runs from the project folder |
| Viral playbook from search queries / hashtags | Works. Being improved, see below |
| **Cut study** (match viral Shorts to their long source video) | **New, partly verified.** First live run matched 1 of 20 Shorts: most club-hashtag Shorts come from TV broadcasts that are not on YouTube in full. It now also learns from each Short's own opening and ending lines, and saves its research (`<name>.study.json`). Needs another live run to confirm the fixes |
| Learned clip length (aim for the median of the most-viewed Shorts, let the speaker finish) | New. Fixes Shorts that were cut at ~15 s mid-thought. Needs checking on real runs |
| Test mode (any channel, never publishable) | New. Covered by tests |
| Publishing through official APIs (YouTube / TikTok / Instagram) | Implemented against the documented APIs, **not tested live**. The manual posting packet is the default |
| Commentary format (AI narration between clips) | Built first, now off by default. Kokoro / edge-tts narration was not tested live |
| Photo b-roll (licensed images of the person discussed) | Implemented, **off by default** (`clips.broll: false`) |
| Test suite | 235 tests, all passing, all offline (no GPU, network or models needed) |

**Known gaps / next steps**

1. Run the hashtag playbook build again and check the cut-study match rate and the new length targets on real
   Shorts.
2. Improve source matching for Shorts whose long video is a livestream or a TV programme.
3. Optional "Open in CapCut" export of a finished Short for hand finishing (idea only; CapCut has no official
   editing API).
4. A live test of the API publishers before anyone relies on them.

---

## Rules the code enforces (and tests guard)

1. **Footage only from allowlisted channels.** Every channel must be in `sources.yaml` with a `rights_basis`
   (`own` | `permission` | `cc_by`) and written evidence. Anything else is refused before download. The one
   exception is *test mode* (below), and its Shorts can never be approved or published.
2. **No platform evasion or automation.** No Content ID / fingerprint evasion, no account warm-up, no "organic"
   posting staggering, and no browser automation of YouTube, TikTok or Instagram.
3. **Nothing is published without an approval record.** The approval stores a hash of the exact `final.mp4`. If
   the file changes after approval, publishing is refused.
4. **Licensed images only** (Wikimedia Commons, Openverse, optional Pexels), with the licence stored per image.
   No image scraping.
5. **Credit on screen and in the description** for every borrowed clip.
6. **Secrets only from environment variables.** A config file containing a key or token is rejected.

---

## Quick start (Windows)

### 1. Install once

Prerequisites:

- **Python 3.12.** `winget install Python.Python.3.12`, or the Microsoft Store.
- **FFmpeg, full build.** `winget install Gyan.FFmpeg`, then open a new terminal.
- **Ollama** from https://ollama.com, then:
  ```powershell
  ollama pull qwen2.5:14b-instruct
  ```
  About 9 GB on disk; needs roughly 10–12 GB of video memory.

Then, in PowerShell, inside the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[ml,app,dev]"
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"   # GPU libraries for Whisper
copy config.example.yaml config.yaml
copy sources.example.yaml sources.yaml
setx YOUTUBE_API_KEY "your-key"                           # only needed for playbooks; open a new terminal after
```

The Whisper model (~3 GB) downloads on first use. If that download hangs, set `HF_HUB_DISABLE_XET=1` and retry.

### 2. Open the app

Double-click `scripts\Shorts Pipeline.bat` once. It starts the app and places a **Shorts Pipeline** icon on your
Desktop. After that, use the Desktop icon.

- When the code changes, the next start of the app uses the new code.
- New Python packages are installed automatically on start.
- Logs go to `data\logs\app.log`.

The app has four tabs:

1. **Clip generator.** Paste a link or browse for a file, choose the language and playbook, and press
   **Generate**. The stages light up as they run, and **System log** shows the details.
2. **Library / Review.** Every Short with its preview, viral score, title and captions. From here you can:
   - **Re-cut**: pick the question and answer sentences by hand, and choose the layout of each part;
   - **Approve**, **Reject** or **Publish**;
   - **Open folder**.
3. **Playbooks.** View and edit the playbooks, or build a new one from hashtags or search queries.
4. **Settings.** The common options in `config.yaml`, a raw YAML editor, and whether your API key is set (never
   its value).

More detail is in [docs/APP_README.md](docs/APP_README.md).

### 3. Make your first Short

1. **Add the channel.** Put its entry in `sources.yaml`. If it isn't listed, the app prints the exact entry to
   add.
2. **Generate.** Paste the YouTube link in **Clip generator** and press **Generate**.
3. **Review.** The Shorts appear in **Library**, best first.

To test without the allowlist, turn on **Any channel (testing)** in the generator. Every Short made from an
unlisted channel gets a red **TEST** badge, and approve and publish refuse it.

---

## Command line

Run these with the venv active, from the project folder. Use `--config config.yaml` when the file is elsewhere.

```powershell
# One link or file -> 1-3 Shorts in data\review\try-<time>-c1, -c2, ...
python -m shorts_pipeline.main try "https://www.youtube.com/watch?v=VIDEO_ID" --language tr --playbook futbol
python -m shorts_pipeline.main try "C:\Videos\episode12.mp4"            # a local file counts as your own footage
python -m shorts_pipeline.main try URL --fake --small                   # no AI models: checks render/crop only
python -m shorts_pipeline.main try URL --test-mode                      # any channel; result is never publishable

# Re-cut one Short by hand (sentence ids are in its transcript.txt)
python -m shorts_pipeline.main recut try-20261220-205405-c1 --question 13 --answer 22-29 --answer-layout split

# Learn a playbook from viral Shorts (needs YOUTUBE_API_KEY + Ollama)
python -m shorts_pipeline.main playbook --name futbol --language tr --region TR `
    --hashtag beşiktaş --hashtag galatasaray --hashtag süperlig --recent 15 --study 20

# Review and publish
python -m shorts_pipeline.main status
python -m shorts_pipeline.main approve <key>
python -m shorts_pipeline.main reject <key> --reason "out of context"
python -m shorts_pipeline.main publish          # posting packets in data\packets\<key>\{youtube,tiktok,instagram}\
```

The commands `run --niche <name>` (scheduled discovery from allowlisted channels) and `review` (the queue as HTML)
also exist. See `python -m shorts_pipeline.main <command> --help`.

---

## How it works

### Picking the moments

- **Which part of the video.** For a YouTube link, the pipeline fetches a window around YouTube's "most
  replayed" peak. For a local file, it uses the middle of the file, or `--start`.
- **Transcript and speakers.** Whisper transcribes the window. Speakers are told apart by face and mouth movement,
  and each sentence is labelled with its speaker.
- **The AI's choice.** The local model picks 1–3 self-contained moments, each with a title and a 1–10 viral
  score. It follows the playbook and sees how often viewers rewatched each sentence.
- **Ranking.** Each clip's score is 60% the model's judgement and 40% the replay data (`clips.heat_weight`).
- **Clean-up.** The plan is checked and repaired:
  - every clip starts and ends on whole sentences;
  - clips don't overlap;
  - when the answer follows a moderator's question, the question plays first, then a jump cut to the answer;
  - each clip runs until the speaker finishes the thought (a pause, or someone else starts talking), aiming for
    the playbook's learned length (`clips.target_s`, default 35 s).

### Playbook and cut study

The `playbook` command does three things:

1. **Research.** It collects the most-viewed Shorts (and, with `--recent N`, the newest) for your hashtags or
   queries through the official YouTube Data API. It keeps only Turkish Shorts when `--language tr` is set.
2. **Cut study** (with `--study N`). For N Shorts with speech, it reads the subtitles and info with yt-dlp, with
   no video download. It tries to find the long video each Short was cut from: description links, a YouTube
   search, and the channel's uploads and livestreams. It then lines up the two transcripts and measures the cut:
   - the length;
   - whether it is one piece or a question followed by a jump to the answer;
   - whether it starts and ends at a pause;
   - what was said just before and just after.

   It also records how each Short opens and ends, even when the source isn't found.
3. **Writing the playbook.** The local model writes it in your language: principles, hook patterns, title
   patterns, pacing, what to avoid, example hooks, and how the clips are cut. The playbook is saved as
   `data/playbooks/<name>.md`, which you can edit freely. The learned length target and the raw data go in
   `<name>.json`.

A playbook build uses about 100 API quota units per search: 9 hashtags with `--recent` is about 1,800 of the
10,000 free daily units. The research and cut study are saved for 3 days, so a rebuild with the same settings
only redoes the writing step. Use `--fresh` to redo everything.

### Layouts, picked automatically per part

| Layout | What it shows | When it's picked |
|---|---|---|
| **speaker** | A 9:16 window that follows whoever is talking | Otherwise |
| **stack** | The whole wide frame on top, with the speaker framed close below, so on-screen graphics (a question with photos) stay visible | When still faces, such as photos in a graphic, are on screen |
| **split** | Two people, one above the other | When a second person talks at least a quarter of the time |
| **wide** | The full frame over a blurred copy | Only by hand |

To override the layout of one Short, use `recut ... --question-layout ... --answer-layout ...`.

### Subtitles and framing

- **Subtitles.** Anton font, downloaded once. 1–3 words at a time, and the spoken word pops in yellow. They sit
  at 80% of the height so they don't cover faces.
- **Framing.**
  - Faces are found with OpenCV YuNet, with MediaPipe and then Haar as fallbacks.
  - The crop follows whoever talks: the person whose mouth keeps moving while there is sound. Switches are hard
    cuts, with a short hold so a laugh or a nod doesn't steal the shot.
  - Still faces, such as photos in a graphic, are ignored.

You can tune all of this in `config.yaml` under `subtitles:`, `face:` and `clips:`.

---

## Configuration and secrets

- **`config.yaml`** holds the settings. Start from `config.example.yaml`; the app's Settings tab edits it
  safely and keeps a backup in `config.yaml.bak`.
- **`sources.yaml`** is the allowlist of channels with rights evidence. Start from `sources.example.yaml`.
- **Neither file is committed** (see `.gitignore`), and neither is `data/` (videos, database, logs, playbooks).

Environment variables:

| Variable | Needed for |
|---|---|
| `YOUTUBE_API_KEY` | Playbooks and discovery (YouTube Data API v3) |
| `PEXELS_API_KEY` | Optional Pexels images |
| `YOUTUBE_TOKEN_FILE` | Optional YouTube API upload (OAuth token file) |
| `TIKTOK_ACCESS_TOKEN` | Optional TikTok inbox upload |
| `INSTAGRAM_ACCESS_TOKEN`, `INSTAGRAM_USER_ID` | Optional Instagram Reels |
| `SHORTS_CONFIG`, `SHORTS_DATA_DIR` | Optional: a different config file or data folder |

---

## Steps only a person can do

1. **Build `sources.yaml` with real evidence.** For each channel you need one of:
   - it's your own channel;
   - written permission (save it and reference it in `evidence`);
   - a verified CC BY licence on the specific videos.

   If you can't prove it, don't list it.
2. **Get a YouTube Data API key.** In Google Cloud Console, create a project, enable "YouTube Data API v3", then
   create an API key.
3. **Set up API publishing (optional).** Each platform needs its own approval:
   - **YouTube:** an OAuth client and the API compliance audit. Without the audit, uploads stay private.
   - **TikTok:** an approved Content Posting API app.
   - **Instagram:** a Meta app with `instagram_content_publish` and App Review, plus a public HTTPS host for the
     videos.

   The manual posting packet needs none of this.
4. **Review every Short before approving it.** Check that the quote isn't out of context, the facts, the platform
   rules, and the AI-content labels. Note that pure clips of someone else's video count as reused content on
   YouTube; they suit your own videos and creators who permit clipping.

---

## Development

```powershell
pip install -e ".[dev]"
python -m pytest -q                                              # ~4 min, fully offline
python -m shorts_pipeline.main run --niche demo --dry-run --small   # synthetic end-to-end render
```

| Path | Contents |
|---|---|
| `shorts_pipeline/` | Pipeline: `trial` (try), `pipeline`, `clipplan`, `transcribe`, `playbook`, `cutstudy`, `review`, `sources`, `config` |
| `shorts_pipeline/render/` | Video: `video` (faces, crops, layouts), `subtitles`, `compose`, `ffmpeg` |
| `shorts_pipeline/publish/` | Publishers: manual packet, YouTube, TikTok and Instagram APIs |
| `shorts_pipeline/app/` | Desktop app: pywebview with plain HTML/JS, served only on `127.0.0.1` with a per-run secret |
| `tests/` | Offline tests; fakes for every model and network call live in `shorts_pipeline/fakes.py` |
| `docs/` | Original implementation plan, app spec and app guide |
