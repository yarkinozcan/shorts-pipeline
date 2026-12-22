"""Manual posting packet: per-platform folder with the video, caption.txt and a checklist. You upload by hand."""
from __future__ import annotations

import shutil

from . import PostResult, PublishRequest

CHECKLISTS = {
    "youtube": [
        "Open YouTube Studio > Create > Upload videos; pick video.mp4 (vertical, < 60 s => Short).",
        "Paste the title and description from caption.txt (keeps the source credits and links).",
        "Altered/synthetic content: answer 'yes' if the narration voice or visuals look realistic and AI-made.",
        "Audience: set 'not made for kids' unless it is; check the Checks tab for copyright claims before publishing.",
    ],
    "tiktok": [
        "Open TikTok (app or web upload) and pick video.mp4.",
        "Paste caption.txt (it includes source credits). Turn on 'AI-generated content' labelling for AI voice/visuals.",
        "Check that the on-screen 'Clip: ...' credit is visible and not covered by TikTok UI.",
    ],
    "instagram": [
        "Open Instagram > Create > Reel; pick video.mp4.",
        "Paste caption.txt (includes source credits). Use the 'AI info' label where it applies.",
        "Check the top-of-frame credit stays visible in the Reels crop.",
    ],
}


def _caption_text(platform: str, c: dict) -> str:
    if platform == "youtube":
        return f"TITLE:\n{c['youtube_title']}\n\nDESCRIPTION:\n{c['youtube_description']}\n"
    return (c["tiktok_caption"] if platform == "tiktok" else c["instagram_caption"]) + "\n"


class ManualPublisher:
    platform = "manual"

    def publish(self, req: PublishRequest) -> PostResult:
        root = req.packet_dir / req.key
        for plat, items in CHECKLISTS.items():
            d = root / plat
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(req.video_path, d / "video.mp4")
            (d / "caption.txt").write_text(_caption_text(plat, req.captions), encoding="utf-8")
            (d / "checklist.txt").write_text(
                "\n".join(f"[ ] {i}" for i in items) +
                "\n[ ] Confirm you have the right to use every clip and image (see licenses.json in the review folder).\n",
                encoding="utf-8")
        return PostResult("packet", str(root), "posting packet written; upload manually")
