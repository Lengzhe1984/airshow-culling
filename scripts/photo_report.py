"""Build the browser report and a visible candidate grid before JavaScript runs."""
from __future__ import annotations

import base64
from html import escape
import io
import json
from pathlib import Path

from PIL import Image


VIEW_SIZES = {"preview": (1120, 81), "subject": (1050, 85), "edited": (1120, 81)}


def data_image(path, limit=None, quality=85, format_="JPEG"):
    if limit is None:
        content = path.read_bytes()
    else:
        with Image.open(path) as image:
            image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format=format_, quality=quality)
            content = buffer.getvalue()
    return f"data:image/{format_.lower()};base64," + base64.b64encode(content).decode("ascii")


def candidate_rows(rows):
    return sorted((row for row in rows if row["grade"] in {"S", "A"} and not row["error"]),
                  key=lambda row: (row["grade"] != "S", -row["score"], row["index"]))


def static_card(row, preview):
    name = escape(Path(row["relative"]).name)
    grade = escape(row["grade"])
    score = escape(str(row["score"]))
    decision = escape(" · ".join(filter(None, (row.get("quality_flag"), row.get("decision")))))
    return (f'<figure class="card"><img src="{preview}" alt="{name}" decoding="async">'
            f'<figcaption class="caption"><span class="top"><span class="name">{name}</span>'
            f'<span class="tier" data-grade="{grade}">{grade} · {score}</span></span>'
            f'<span class="decision">{decision}</span></figcaption></figure>')


def render_report(template, output, rows, summary):
    candidates = candidate_rows(rows)
    # Keep a pilot report portable. Large runs keep their existing local asset directories.
    portable = len(rows) <= 200
    sources = {}
    for row in rows:
        if not portable or row["error"]:
            continue
        asset = row["asset"]
        views = {kind: data_image(output / kind / (asset + ".jpg"), limit, quality, "WebP")
                 for kind, (limit, quality) in VIEW_SIZES.items()}
        views["detail"] = data_image(output / "detail" / (asset + ".jpg"))
        sources[asset] = views

    static_rows = []
    for row in (candidates or [r for r in rows if not r["error"]])[:96]:
        preview = output / "preview" / (row["asset"] + ".jpg")
        static_rows.append(static_card(row, data_image(preview, 490, 79)))

    hidden = {"scene_pixels", "descriptor", "subject_pixels", "pose_edges", "layout_edges", "sha256", "phash", "fingerprint"}
    contents = {"rows": [{k: v for k, v in row.items() if k not in hidden} for row in rows], "summary": summary}
    data = json.dumps(contents, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    image_data = json.dumps(sources, separators=(",", ":"))
    caption = f"已评价 {summary['ok_count']} 张 · S/A 候选 {len(candidates)} 张"
    total = len(candidates)
    listing = f"显示 {total} 张 S/A 候选" if total else f"暂无 S/A 候选，预览 {len(static_rows)} 张照片"
    if total > len(static_rows):
        listing = f"显示前 {len(static_rows)} 张 S/A 候选，共 {total} 张"
    return (template.replace("__STATIC_SCOPE__", escape(caption), 1)
            .replace("__STATIC_LISTING__", escape(listing), 1)
            .replace("__STATIC_GALLERY__", "\n".join(static_rows), 1)
            .replace("__PHOTO_DATA__", data, 1)
            .replace("__PHOTO_IMAGES__", image_data, 1))
