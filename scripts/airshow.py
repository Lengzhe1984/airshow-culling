#!/usr/bin/env python3
"""Read-only photo inventory, local contact sheet and culling pipeline."""
from __future__ import annotations

import argparse
import csv
import fcntl
import shutil
import hashlib
import io
import json
import math
import os
import platform
import random
import re
import sqlite3
import subprocess
import traceback
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime
from fractions import Fraction
from pathlib import Path

for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(setting, "1")

import cv2 as cv
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageCms, ImageOps

from photo_report import render_report
from photo_vision import EMPTY_SKY, UNREADABLE_AIRCRAFT, SceneModel, analyse, grade, simulate_edit

HERE = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("AIRSHOW_MODELS", Path.home() / ".local/share/airshow-culling/models")).expanduser()
DETECTOR = MODELS / "yolo11n.onnx"
SCENES = MODELS / "mobileclip-s0.onnx"
LABELS = MODELS / "scene-labels.json"
JPG = {".jpg", ".jpeg"}
RAW = {".orf", ".arw", ".cr2", ".cr3", ".nef", ".nrw", ".raf", ".rw2",
       ".dng", ".pef", ".srw", ".raw", ".rwl", ".3fr", ".iiq", ".x3f"}
META_VERSION = "1"
SESSION = None
SCENE_MODEL = None
SRGB = None
ASSETS = ("preview", "subject", "detail", "edited")


@contextmanager
def atomic(path, **mode):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".",
                                     suffix=".tmp", delete=False, **mode) as file:
        temp = Path(file.name)
        try:
            yield file
            file.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, value):
    with atomic(path, mode="w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, allow_nan=False, indent=2)


def write_csv(path, columns, rows):
    with atomic(path, mode="w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([label for _, label in columns])
        def safe(value):
            if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                return "'" + value
            return value
        writer.writerows([safe(row.get(key)) for key, _ in columns] for row in rows)


def fingerprints(path):
    stat = path.stat()
    return f"{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}"


class Cache:
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS cache (
            kind TEXT, path TEXT, fingerprint TEXT, data TEXT,
            PRIMARY KEY (kind,path))""")
        self.db.commit()

    def entries(self, kind):
        return {p: (fingerprint, json.loads(data)) for p, fingerprint, data in
                self.db.execute("SELECT path,fingerprint,data FROM cache WHERE kind=?", (kind,))}

    def put(self, kind, path, fingerprint, data):
        self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?)",
                        (kind, path, fingerprint, json.dumps(data, ensure_ascii=False, allow_nan=False)))


def scan(source):
    jpgs, raws, errors = [], [], []
    def scan_error(error):
        errors.append({"stage": "扫描", "path": error.filename, "error": str(error)})

    for folder, dirs, names in os.walk(source, onerror=scan_error):
        if ".airshow-archive" in names:
            dirs[:] = []
            continue
        dirs[:] = sorted(name for name in dirs if not (Path(folder) / name).is_symlink())
        for name in sorted(names):
            path = Path(folder) / name
            if name.startswith("._") or path.is_symlink() or not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix in JPG:
                jpgs.append(path)
            elif suffix in RAW:
                raws.append(path)
    return sorted(jpgs), sorted(raws), errors


def raw_pairs(jpgs, raws):
    by_dir, by_stem = defaultdict(list), defaultdict(list)
    jpg_stems = Counter(path.stem.casefold() for path in jpgs)
    for path in raws:
        by_dir[path.parent, path.stem.casefold()].append(path)
        by_stem[path.stem.casefold()].append(path)
    result = {}
    for path in jpgs:
        stem = path.stem.casefold()
        local = by_dir[path.parent, stem]
        if len(local) == 1:
            match, status = local[0], "同目录同名"
        elif not local and len(by_stem[stem]) == 1 and jpg_stems[stem] == 1:
            match, status = by_stem[stem][0], "跨目录唯一同名"
        else:
            match = None
            status = "同名有歧义" if by_stem[stem] else "无对应 RAW"
        result[path] = (str(match) if match else "", status,
                        " | ".join(str(p) for p in (local or by_stem[stem])) if not match else "")
    return result


def match_exact_copies(jpgs, pairs, errors):
    """Recover renamed JPEG copies only when all identical peers agree on one RAW."""
    missing = [p for p in jpgs if pairs[p][1] == "无对应 RAW"]
    if not missing:
        return
    sizes = {}
    for p in jpgs:
        try:
            sizes[p] = p.stat().st_size
        except OSError as exc:
            errors.append({"stage": "配对", "path": str(p), "error": str(exc)})
    candidates = {sizes[p] for p in missing if p in sizes}
    refs = defaultdict(set)
    unresolved = {}
    for p, size in sizes.items():
        if size not in candidates:
            continue
        try:
            with p.open("rb") as fp:
                digest = hashlib.file_digest(fp, "sha256").digest()
        except OSError as exc:
            errors.append({"stage": "配对", "path": str(p), "error": str(exc)})
            continue
        if pairs[p][0]:
            refs[digest].add(pairs[p][0])
        elif pairs[p][1] == "无对应 RAW":
            unresolved[p] = digest
    for p, digest in unresolved.items():
        if len(refs[digest]) == 1:
            pairs[p] = (next(iter(refs[digest])), "字节完全相同，沿用参照 RAW", "")


def clean(value):
    return str(value or "").strip("\x00 ")


def read_metadata(path):
    with Image.open(path) as image:
        exif = image.getexif()
        sub = exif.get_ifd(34665)
        source = "DateTimeOriginal"
        date = clean(sub.get(36867))
        if not date:
            date, source = clean(sub.get(36868)), "DateTimeDigitized"
        if not date:
            date, source = clean(exif.get(306)), "DateTime"
        offset_tag = {"DateTimeOriginal": 36881, "DateTimeDigitized": 36882, "DateTime": 36880}
        sub_tag = {"DateTimeOriginal": 37521, "DateTimeDigitized": 37522, "DateTime": 37520}
        subseconds = clean(sub.get(sub_tag[source]))
        offset = clean(sub.get(offset_tag[source]))
        stamp = None
        try:
            base = datetime.strptime(date, "%Y:%m:%d %H:%M:%S").isoformat()
            fraction = "." + subseconds[:6] if subseconds.isdigit() else ""
            timezone = offset if re.fullmatch(r"[+-]\d{2}:\d{2}", offset) else ""
            captured = datetime.fromisoformat(base + fraction + timezone)
            # Keep local wall time for strata. Use a deterministic assumption for missing zones.
            stamp = (captured.timestamp() if captured.tzinfo else
                     datetime.fromisoformat(base + fraction + "+00:00").timestamp())
            date = captured.isoformat(sep=" ")
        except ValueError:
            date, source = "", ""

        def number(tag):
            value = sub.get(tag)
            if isinstance(value, tuple):
                value = value[0] if value else None
            try:
                value = float(value)
                return value if math.isfinite(value) and value > 0 else None
            except (ValueError, TypeError, ZeroDivisionError):
                return None

        exp = number(33434)
        exposure = str(Fraction(sub[33434].numerator, sub[33434].denominator)) if (
            exp and hasattr(sub[33434], "denominator")) else str(exp or "")
        serial = re.search(r"(\d{4,})$", path.stem)
        return {"time": date, "stamp": stamp, "time_source": source,
                "precision": "亚秒" if subseconds.isdigit() and date else ("秒" if date else ""),
                "focal": number(37386), "equivalent": number(41989),
                "exposure": exposure, "exposure_seconds": exp, "iso": number(34855),
                "aperture": number(33437), "lens": clean(sub.get(42036)),
                "camera": clean(exif.get(272)), "width": image.width, "height": image.height,
                "serial": int(serial.group(1)[-4:]) if serial else None,
                "orientation": exif.get(274, 1)}


def chrono(row):
    stamp = row.get("stamp")
    return (stamp is None, stamp or 0, row.get("serial") or 0, row["relative"])


def focal_band(value):
    if value is None:
        return -1
    return sum(value >= threshold for threshold in (46, 100, 150, 220))


def camera_sequence(a, b):
    if a.get("stamp") is None or b.get("stamp") is None:
        return False
    if a["camera"] != b["camera"] or a["folder"] != b["folder"]:
        return False
    if bool(re.search(r"[+-]\d{2}:\d{2}$", a["time"])) != bool(re.search(r"[+-]\d{2}:\d{2}$", b["time"])):
        return False
    gap = b["stamp"] - a["stamp"]
    precision = a["precision"] == b["precision"] == "亚秒"
    if not 0 <= gap <= (0.95 if precision else 2.0):
        return False
    if a["serial"] is None or b["serial"] is None:
        return precision and b["index"] - a["index"] == 1 and gap <= .4
    serial_gap = (b["serial"] - a["serial"]) % 10000
    fa, fb = a["focal"], b["focal"]
    same_focal = fa is None or fb is None or abs(fa - fb) <= max(9, .12 * max(fa, fb))
    return 1 <= serial_gap <= 4 and same_focal


def sample_rows(rows, target, seed):
    """Balance capture time and focal length, adding context frames to a subset."""
    if target >= len(rows):
        return rows
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for idx, row in enumerate(rows):
        capture = row["time"][:15] if row["time"] else "未知"
        buckets[capture, focal_band(row["focal"])].append(idx)

    # Pick one anchor from every hour × focal band when the budget allows,
    # then round-robin through 10-minute × focal bands.
    broad = defaultdict(list)
    for group in buckets.values():
        for idx in group:
            broad[rows[idx]["time"][:13], focal_band(rows[idx]["focal"])].append(idx)
    first = list(broad.values())
    fine = list(buckets.values())
    rng.shuffle(first)
    rng.shuffle(fine)
    recent = []
    selected = {}
    maximum_bursts = min(18, target // 5)
    maximum_anchors = min(target, max(len(first), int(target * .60)))
    for groups in (first, fine, fine):
        for group in groups:
            if len(selected) >= target:
                break
            options = [i for i in group if i not in selected]
            if not options:
                continue
            # Spread anchors within busy time bins rather than taking neighboring files.
            candidates = rng.sample(options, min(len(options), 18))
            best = max(candidates, key=lambda i: min((abs(i - j) for j in recent), default=len(rows)))
            selected[best] = "分层抽样"
            recent.append(best)
            if len(recent) >= maximum_anchors:
                break
        if len(recent) >= maximum_anchors or len(selected) >= target:
            break

    bursts = 0
    seeds = recent[:]
    rng.shuffle(seeds)
    for anchor in seeds:
        if bursts >= maximum_bursts or len(selected) + 2 > target:
            break
        starts = [i for i in (anchor - 1, anchor - 2, anchor) if 0 <= i < len(rows) - 2]
        for start in starts:
            triple = list(range(start, start + 3))
            if any(i in selected for i in triple if i != anchor):
                continue
            if all(camera_sequence(rows[i], rows[i + 1]) for i in triple[:2]):
                for i in triple:
                    if i != anchor:
                        selected[i] = "连拍补样"
                bursts += 1
                break
    while len(selected) < target:
        for group in fine:
            options = [i for i in group if i not in selected]
            if options:
                selected[rng.choice(options)] = "分层抽样"
            if len(selected) == target:
                break
    return [dict(rows[i], sample_reason=selected[i]) for i in sorted(selected)]


def init_worker(model_path, scene_path=None, scene_labels=None):
    global SESSION, SRGB, SCENE_MODEL
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    SRGB = ImageCms.createProfile("sRGB")
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 1
    settings.inter_op_num_threads = 1
    settings.log_severity_level = 3
    if model_path:
        SESSION = ort.InferenceSession(model_path, sess_options=settings, providers=["CPUExecutionProvider"])
    if scene_path:
        scene_session = ort.InferenceSession(scene_path, sess_options=settings, providers=["CPUExecutionProvider"])
        SCENE_MODEL = SceneModel(scene_session, json.loads(Path(scene_labels).read_text())["vectors"])


def read_pixels(data):
    with Image.open(io.BytesIO(data)) as source:
        profile = source.info.get("icc_profile")
        image = ImageOps.exif_transpose(source).convert("RGB")
    color_note = ""
    if profile:
        try:
            image = ImageCms.profileToProfile(image, ImageCms.ImageCmsProfile(io.BytesIO(profile)), SRGB,
                                               outputMode="RGB")
        except (OSError, ValueError, ImageCms.PyCMSError):
            color_note = "内嵌 ICC 无法转换，按 sRGB 预览"
    return image, color_note


def jpeg(path, image, limit=None, quality=88):
    if limit:
        image = image.copy()
        image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    with atomic(path, mode="wb") as file:
        image.save(file, format="JPEG", quality=quality, subsampling=0 if quality >= 90 else 2,
                   optimize=True)


def work_one(row, output, stem, signature, known):
    try:
        path = Path(row["path"])
        if fingerprints(path) != signature:
            raise RuntimeError("源文件在扫描后发生变化，请重新运行")
        data = path.read_bytes()
        if fingerprints(path) != signature:
            raise RuntimeError("源文件在读取期间发生变化，请重新运行")
        image, color_note = read_pixels(data)
        array = np.asarray(image)
        result = known or analyse(array, row, SESSION, SCENE_MODEL)
        if not known:
            result.update(sha256=hashlib.sha256(data).hexdigest(), color_note=color_note)
        x1, y1, x2, y2 = result["box"]
        pad = max(14, round(.10 * max(x2 - x1, y2 - y1)))
        subject = (max(0, x1 - pad), max(0, y1 - pad), min(image.width, x2 + pad), min(image.height, y2 + pad))
        jpeg(output / "preview" / (stem + ".jpg"), image, 1250, 87)
        jpeg(output / "subject" / (stem + ".jpg"), image.crop(subject), 1150, 92)
        jpeg(output / "detail" / (stem + ".jpg"), image.crop(tuple(result["detail_box"])), None, 94)
        edited = image.copy()
        edited.thumbnail((1250, 1250), Image.Resampling.LANCZOS)
        jpeg(output / "edited" / (stem + ".jpg"), simulate_edit(edited, result), None, 89)
        return result, None
    except Exception as error:
        return None, {"stage": "JPEG 分析或预览", "path": row["path"], "error": str(error),
                      "traceback": traceback.format_exc()}


def compare(a, b):
    distance = (int(a["phash"], 16) ^ int(b["phash"], 16)).bit_count()
    scene_sim = 1 - np.mean(np.abs(np.asarray(a["scene_pixels"]) - b["scene_pixels"])) / 255
    foreground = float(np.dot(a["descriptor"], b["descriptor"]))
    pose = 1 - np.mean(np.abs(np.asarray(a["subject_pixels"]) - b["subject_pixels"])) / 255
    pose_edges = float(np.dot(a["pose_edges"], b["pose_edges"]))
    aspect = abs(math.log(a["aspect"] / b["aspect"]))
    return distance, scene_sim, foreground, pose, pose_edges, aspect


def burst_groups(items):
    groups = []
    current = []
    for item in sorted((i for i in items if not i["error"]), key=chrono):
        compatible = False
        if current and camera_sequence(current[-1], item):
            age = item["stamp"] - current[0]["stamp"]
            distance, scene, fg, _, _, _ = compare(current[-1], item)
            seed_distance, seed_scene, seed_fg, *_ = compare(current[0], item)
            compatible = (age <= 9 and len(current) < 60 and
                          (distance <= 26 or (scene >= .88 and fg >= .55)) and
                          (seed_distance <= 32 or (seed_scene >= .85 and seed_fg >= .55)))
        if not compatible:
            if len(current) > 1:
                groups.append(current)
            current = []
        current.append(item)
    if len(current) > 1:
        groups.append(current)
    return groups


def near_repeat(a, b):
    if a["scene"] != b["scene"] or not camera_sequence(*sorted([a, b], key=chrono)):
        return False
    distance, scene, fg, pose, pose_edges, aspect = compare(a, b)
    if max(a["moment"], b["moment"]) >= 82:
        combined = float(np.dot(a["layout_edges"], b["layout_edges"]))
        if combined < .93 or pose_edges < .92 or distance > 5:
            return False
    return (distance <= 10 and scene >= .968 and fg >= .86 and pose >= .947 and
            pose_edges >= .84 and aspect < .16 and min(a["confidence"], b["confidence"]) >= .56)


def choose(items):
    for i in items:
        i.update(group="", decision="人工复核" if i["grade"] == "B" else
                 ("低优先" if i["grade"] == "C" else "独立候选"),
                 similar_to="", group_reason="")
    for group in burst_groups(items):
        group_id = "连拍-" + group[0]["id"][:8]
        representatives = []
        for item in sorted(group, key=lambda i: (-i["score"], -i["sharpness"], chrono(i))):
            item["group"] = group_id
            if item["grade"] == "C":
                item["group_reason"] = "保留在连拍组中供对照，质量评级低优先"
                continue
            neighbor = next((higher for higher in representatives if near_repeat(item, higher)), None)
            if neighbor:
                item.update(decision="相似备选", similar_to=neighbor["relative"],
                            group_reason="时间与序号相邻，主体轮廓和局部纹理均近似，排序较低")
            else:
                item["decision"] = "组内首选" if not representatives else "差异候选"
                item["group_reason"] = ("组内质量排序首位" if not representatives else
                                        "主体姿态、动作、构图或特征有差异，单独列出")
                representatives.append(item)
    hashes = defaultdict(list)
    for i in items:
        if i.get("sha256"):
            hashes[i["sha256"]].append(i)
    for copies in hashes.values():
        if len(copies) < 2:
            continue
        original = sorted(copies, key=lambda i: (i["decision"] == "相似备选", -i["score"], chrono(i)))[0]
        for duplicate in copies:
            if duplicate is not original:
                duplicate.update(decision="完全相同", similar_to=original["relative"],
                                 group_reason="JPG 字节 SHA-256 完全相同")


def environment(workers):
    def sysctl(name):
        try:
            return subprocess.check_output(["sysctl", "-n", name], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    cores = sysctl("hw.perflevel0.physicalcpu")
    proposed = min(6, max(1, int(cores) - 1)) if cores.isdigit() else min(6, os.cpu_count() or 1)
    used = workers or proposed
    info = {"machine": platform.machine(), "cpu": sysctl("machdep.cpu.brand_string") or platform.processor(),
            "macOS": platform.mac_ver()[0], "logical_cores": os.cpu_count(),
            "performance_cores": int(cores) if cores.isdigit() else None,
            "memory_gib": round(int(sysctl("hw.memsize") or "0") / 2**30, 1),
            "python": platform.python_version(), "pillow": Image.__version__, "opencv": cv.__version__,
            "numpy": np.__version__, "onnxruntime": ort.__version__, "workers": used,
            "inference": "ONNX Runtime CPU，多进程且每进程单线程"}
    return used, info


INVENTORY = [("path", "原始 JPG"), ("raw", "对应 RAW"), ("pair", "配对方式"),
             ("raw_candidates", "歧义候选"), ("time", "拍摄时间 EXIF"), ("precision", "时间精度"),
             ("focal", "焦距 mm"), ("exposure", "快门秒"), ("iso", "ISO"), ("camera", "机身"),
             ("lens", "镜头"), ("meta_error", "元数据异常")]
EVALUATION = INVENTORY + [
    ("sample_reason", "入样方式"), ("aperture", "光圈"), ("grade", "质量等级"),
    ("quality_flag", "筛选标记"), ("smoke_score", "彩烟层次分"), ("joined_smoke", "与飞机相邻的有效彩烟层次分"),
    ("score", "综合评分"), ("sharpness", "主体清晰度"), ("composition", "构图和主体完整性"),
    ("exposure_score", "曝光和层次"), ("cleanliness", "画面洁净度"), ("moment", "记录价值线索分"),
    ("moment_cue", "记录价值线索"), ("scene", "推测场景"), ("scene_margin", "场景模型前两名相似度差"),
    ("method", "主体定位方法"),
    ("confidence", "定位可信度"), ("area_pct", "主体面积百分比"), ("bright_pct", "主体近白像素%"),
    ("dark_pct", "主体近黑像素%"), ("blur", "失焦或运动模糊线索"), ("noise", "平坦区噪点估计"),
    ("group", "连拍分组"), ("decision", "组内建议"), ("similar_to", "相似参照"),
    ("group_reason", "组内筛选原因"), ("reason", "质量筛选原因"), ("edit", "预览调整"),
    ("error", "图像异常")]


def report(output, rows, inventory, raws, errors, summary):
    unmeasurable = {EMPTY_SKY, UNREADABLE_AIRCRAFT}
    write_csv(output / "照片评价.csv", EVALUATION,
              (dict(row, sharpness=None) if row.get("quality_flag") in unmeasurable else row for row in rows))
    write_csv(output / "优选清单.csv", EVALUATION,
              (row for row in rows if preferred(row)))
    write_csv(output / "复核清单.csv", EVALUATION,
              (row for row in rows if row["grade"] == "B"))
    write_csv(output / "JPG-RAW盘点.csv", INVENTORY, inventory)
    matched = {i["raw"] for i in inventory if i["raw"]}
    write_csv(output / "RAW盘点.csv", [("path", "原始 RAW"), ("state", "JPG 配对状态")],
              ({"path": str(p), "state": "已配对" if str(p) in matched else "未配对"} for p in raws))
    write_json(output / "运行摘要.json", summary)
    with atomic(output / "异常记录.jsonl", mode="w", encoding="utf-8") as file:
        for error in errors:
            file.write(json.dumps(error, ensure_ascii=False) + "\n")
    template = (HERE / "report.html").read_text(encoding="utf-8")
    html = render_report(template, output, rows, summary)
    with atomic(output / "照片预览.html", mode="w", encoding="utf-8") as file:
        file.write(html)


def preferred(row):
    return (row["grade"] in {"S", "A"} and not row["error"]
            and row["decision"] not in {"相似备选", "完全相同"})


def organize(rows, output):
    """Build a new snapshot on each request. Never link to or overwrite originals."""
    labels = dict(S="S级_精品照片", A="A级_推荐保留", B="B级_人工复核", C="C级_不推荐使用")
    root = Path(tempfile.mkdtemp(prefix="分级归档-", dir=output))
    (root / ".airshow-archive").touch()
    for label in labels.values():
        (root / "01_照片初筛" / label).mkdir(parents=True)
    total = 0
    for row in rows:
        if row["error"]:
            continue
        src = Path(row["path"])
        dest = root / "01_照片初筛" / labels[row["grade"]] / row["relative"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if fingerprints(src) != row["fingerprint"]:
            raise RuntimeError(f"源文件已变化 {src}")
        with src.open("rb") as reader, dest.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != row["sha256"]:
            raise RuntimeError(f"副本校验失败 {src}")
        total += 1
        if preferred(row):
            scene = re.sub(r"[^一-龥A-Za-z0-9＿／_-]", "_", row["scene"]) or "待复核"
            pick = root / "02_优选场景" / scene / row["relative"]
            pick.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("rb") as reader, pick.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
    return {"folder": str(root), "graded": total, "preferred": sum(preferred(r) for r in rows)}


def run(args, source, output, cache_dir):
    jpgs, raws, errors = scan(source)
    if not jpgs:
        raise SystemExit("源目录内没有可读 JPG/JPEG")
    pairs = raw_pairs(jpgs, raws)
    match_exact_copies(jpgs, pairs, errors)
    cache = Cache(cache_dir / "photo-cache.sqlite3")
    metadata_key = f"meta-{META_VERSION}"
    cached_meta = cache.entries(metadata_key)
    models = args.detector.resolve() if args.detector else None
    model_key = hashlib.sha256(models.read_bytes()).hexdigest() if models else "no-model"
    scene_key = (hashlib.sha256(args.scene_model.read_bytes() + args.scene_labels.read_bytes()).hexdigest()
                 if args.scene_model else "no-scene")
    inference_key = hashlib.sha256((model_key + scene_key).encode()).hexdigest()[:12]
    code_key = hashlib.sha256(Path(__file__).read_bytes() + (HERE / "photo_vision.py").read_bytes()).hexdigest()[:12]
    key = f"vision-{code_key}-{inference_key}-{cv.__version__}"
    cached_vision = cache.entries(key)
    inventory = []
    for path in jpgs:
        relative = path.relative_to(source)
        raw, pair, candidates = pairs[path]
        fingerprint, meta, meta_error = "", {}, ""
        try:
            fingerprint = fingerprints(path)
            cached = cached_meta.get(str(path))
            if cached and cached[0] == fingerprint:
                meta = cached[1]
            else:
                meta = read_metadata(path)
                cache.put(metadata_key, str(path), fingerprint, meta)
        except Exception as error:
            meta_error = str(error)
            errors.append({"stage": "元数据", "path": str(path), "error": meta_error})
        row = {"path": str(path), "relative": relative.as_posix(), "folder": relative.parent.as_posix(),
               "time": "", "stamp": None, "focal": None, "camera": "", "serial": None, "precision": ""}
        row.update(meta, fingerprint=fingerprint, raw=raw, pair=pair, raw_candidates=candidates, meta_error=meta_error)
        inventory.append(row)
    cache.db.commit()
    inventory.sort(key=chrono)
    for idx, row in enumerate(inventory):
        row["index"] = idx
    selected = inventory if args.all else sample_rows(inventory, args.sample, args.seed)
    workers, info = environment(args.workers)
    counts = Counter(row["pair"] for row in inventory)
    print(f"{len(jpgs)} JPG，{len(raws)} RAW。配对 {dict(counts)}。分析 {len(selected)} 张，{workers} 个进程。",
          flush=True)
    for asset in ASSETS:
        (output / asset).mkdir(exist_ok=True)
    items, jobs, hits = [], [], 0
    for metadata in selected:
        # Files with the same name in different folders get independent preview assets.
        id_ = hashlib.sha256(metadata["path"].encode() + metadata["fingerprint"].encode()).hexdigest()[:20]
        row = dict(metadata, id=id_, asset=f"{id_}-{key.split('-')[1]}-{inference_key[:8]}", error="")
        cached = cached_vision.get(row["path"])
        metrics = cached[1] if cached and cached[0] == row["fingerprint"] else None
        hits += bool(metrics)
        if metrics and all((output / folder / (row["asset"] + ".jpg")).is_file() for folder in ASSETS):
            items.append(dict(row, **metrics))
        else:
            jobs.append((row, metrics))
    if jobs:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                                 initargs=(str(models) if models else None,
                                           str(args.scene_model) if args.scene_model else None,
                                           str(args.scene_labels))) as executor:
            pending = {executor.submit(work_one, row, output, row["asset"], row["fingerprint"], metrics): row
                       for row, metrics in jobs}
            for done, future in enumerate(as_completed(pending), start=1):
                row = pending[future]
                result, error = future.result()
                if error:
                    errors.append(error)
                    items.append(dict(row, grade="B", reason="文件或分析异常，需人工查看", error=error["error"]))
                else:
                    items.append(dict(row, **result))
                    cache.put(key, row["path"], row["fingerprint"], result)
                if done % 10 == 0 or done == len(jobs):
                    cache.db.commit()
                    print(f"进度 {done + len(selected) - len(jobs)}/{len(selected)}", flush=True)
    cache.db.close()
    items.sort(key=chrono)
    for item in items:
        if not item["error"]:
            item.update(grade(item))
    choose(items)
    archive = None
    if args.organize:
        try:
            archive = organize(items, output)
        except (OSError, RuntimeError) as problem:
            errors.append({"stage": "归档未完成", "error": str(problem)})
    stats = {"source": str(source), "jpg_count": len(jpgs), "raw_count": len(raws),
             "raw_types": dict(Counter(path.suffix.upper() for path in raws)), "pair_counts": dict(counts),
             "sample_count": len(items), "ok_count": sum(not i["error"] for i in items),
             "grade_counts": dict(Counter(i["grade"] for i in items)),
             "quality_flags": dict(Counter(i["quality_flag"] for i in items if i.get("quality_flag"))),
             "scenes": dict(Counter(i.get("scene", "未判定") for i in items)),
             "methods": dict(Counter(i.get("method", "未判定") for i in items)),
             "recommendations": dict(Counter(i["decision"] for i in items)),
             "groups": len({i["group"] for i in items if i["group"]}),
             "sample_days": dict(Counter(i["time"][:10] or "未知" for i in items)),
             "sample_hours": dict(sorted(Counter(i["time"][:13] or "未知" for i in items).items())),
             "sample_focal_bands": dict(sorted(Counter(focal_band(i.get("focal")) for i in items).items())),
             "capture_precision": dict(Counter(i["precision"] or "未知" for i in inventory)),
             "samples_from_burst": sum(i.get("sample_reason") == "连拍补样" for i in items),
             "mode": "全量" if args.all else "阶段一试跑", "seed": args.seed,
             "errors": len(errors), "cache_hits": hits, "environment": info,
             "detector_sha256": model_key, "scene_model_and_labels_sha256": scene_key,
             "preferred_count": sum(preferred(i) for i in items), "archive": archive,
             "model_mode": " + ".join(x for x in ("YOLO" if models else "", "MobileCLIP" if args.scene_model else "") if x) or "基础模式"}
    report(output, items, inventory, raws, errors, stats)
    print("模式", stats["model_mode"], "优选", stats["preferred_count"], "相册", output / "照片预览.html")
    if args.organize and not archive:
        raise SystemExit("归档未完成，详见异常记录.jsonl")
    print(json.dumps({k: stats[k] for k in ("grade_counts", "groups", "recommendations", "errors", "cache_hits")},
                     ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="原始照片目录，只读")
    parser.add_argument("--output", type=Path, required=True, help="独立报告和导出目录")
    parser.add_argument("--cache", type=Path, help="独立缓存目录，默认在报告目录内")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sample", type=int, default=100, help="试跑样本数，默认 100")
    mode.add_argument("--all", action="store_true", help="明确启用全量")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--detector", type=Path, default=DETECTOR if DETECTOR.is_file() else None)
    parser.add_argument("--no-detector", dest="detector", action="store_const", const=None)
    parser.add_argument("--scene-model", type=Path, default=SCENES if SCENES.is_file() and LABELS.is_file() else None)
    parser.add_argument("--scene-labels", type=Path, default=LABELS)
    parser.add_argument("--no-scene-model", dest="scene_model", action="store_const", const=None)
    parser.add_argument("--organize", action="store_true", help="按等级及优选场景另存 JPG 副本")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    cache_dir = (args.cache if args.cache else output / ".cache").resolve()
    if not source.is_dir():
        parser.error("源目录不存在")
    if output.is_relative_to(source) or source.is_relative_to(output) or cache_dir.is_relative_to(source) or source.is_relative_to(cache_dir):
        parser.error("输出、缓存须与原始照片目录分开")
    if args.workers is not None and not 1 <= args.workers <= 32:
        parser.error("进程数须为 1 至 32")
    if args.sample < 1:
        parser.error("样本数必须为正")
    if args.detector and not args.detector.is_file():
        parser.error("找不到模型文件，请检查 --detector 路径")
    if args.scene_model and (not args.scene_model.is_file() or not args.scene_labels.is_file()):
        parser.error("找不到场景模型或标签向量")
    marker = output / ".airshow-archive"
    if output.exists() and not output.is_dir():
        parser.error("输出路径须为目录")
    if output.exists() and any(output.iterdir()):
        if marker.is_symlink() or not marker.is_file() or marker.read_text() != str(source):
            parser.error("请使用空输出目录或同一源目录的既有筛选报告")
    output.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Refuse stale symlinks that might direct preview writes into the source tree.
    for name in ASSETS:
        if (output / name).is_symlink():
            parser.error(f"输出子目录不可为符号链接 {name}")
    cache_file = cache_dir / "photo-cache.sqlite3"
    if any(p.is_symlink() or (p.exists() and p.stat().st_nlink != 1)
           for p in (cache_dir / (cache_file.name + suffix) for suffix in ("", "-wal", "-shm", "-journal"))):
        parser.error("缓存文件不可为符号链接")
    if (output / ".airshow.lock").is_symlink():
        parser.error("锁文件不可为符号链接")
    with (output / ".airshow.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("输出目录已被另一个运行占用")
        if not marker.exists():
            with marker.open("x", encoding="utf-8") as stamp:
                stamp.write(str(source))
        if marker.read_text() != str(source):
            parser.error("此报告属于另一源目录")
        run(args, source, output, cache_dir)


if __name__ == "__main__":
    main()
