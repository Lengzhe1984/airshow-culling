"""Regression checks without private photographs or downloaded models."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import airshow
import photo_vision as vision


class CullingTests(unittest.TestCase):
    def test_scoring(self):
        row = dict(sharpness=79, composition=90, exposure_score=86, cleanliness=89,
                   moment=77, confidence=.85, method="YOLO11n", area_pct=8, touched=0,
                   blur="test", bright_pct=0, dark_pct=0, color_note="")
        for flag in (vision.EMPTY_SKY, vision.UNREADABLE_AIRCRAFT):
            self.assertEqual(vision.grade(dict(row, quality_flag=flag))["grade"], "C")
        bonus = vision.grade(dict(row, quality_flag=vision.SHARP_SMOKE, joined_smoke=90))
        self.assertEqual(bonus["grade"], "S")
        self.assertGreater(bonus["score"], vision.grade(row)["score"])

    def test_burst_and_distinct_pose(self):
        row = dict(phash="0", scene_pixels=[120], descriptor=[1], subject_pixels=[110],
                   pose_edges=[1, 0], layout_edges=[1, 0], aspect=1, moment=90, confidence=.9,
                   scene="air", time="", precision="秒", camera="camera", folder=".", focal=100,
                   error="", grade="A", sharpness=80)
        items = [dict(row, stamp=10+i*.1, serial=i, id=str(i), index=i, score=90-i, relative=str(i))
                 for i in range(3)]
        items[-1]["pose_edges"] = [0, 1]
        airshow.choose(items)
        self.assertEqual([i["decision"] for i in items], ["组内首选", "相似备选", "差异候选"])
        self.assertEqual(len({i["group"] for i in items}), 1)

    def test_ambiguous_raw(self):
        jpg = Path("a/frame.jpg")
        pairs = airshow.raw_pairs([jpg], [jpg.with_suffix(".ORF"), jpg.with_suffix(".DNG")])
        self.assertFalse(pairs[jpg][0])

    def test_offline_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp)/"照片", Path(tmp)/"报告"
            src.mkdir()
            im = src/"test0001.JPG"
            Image.new("RGB", (480, 360), (180, 202, 219)).save(im)
            (src/"renamed.jpeg").write_bytes(im.read_bytes())
            im.with_suffix(".ORF").write_bytes(b"opaque")
            (src/"bad.jpg").write_bytes(b"damaged")
            ignore = src/"archive"
            ignore.mkdir()
            (ignore/".airshow-archive").touch()
            (ignore/"ignored.jpg").write_bytes(b"ignored")
            def snapshot():
                return {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest())
                        for p in src.rglob("*") if p.is_file()}
            before = snapshot()
            def run(output, *extra):
                return subprocess.run([sys.executable, str(SCRIPTS/"airshow.py"), str(src),
                    "--no-detector", "--no-scene-model", "--all", "--workers", "1",
                    "--output", str(output), *extra], capture_output=True, text=True)
            self.assertNotEqual(run(src/"out").returncode, 0)
            result = run(dest, "--organize")
            self.assertEqual(result.returncode, 0, result.stderr)
            stats = json.loads((dest/"运行摘要.json").read_text())
            self.assertEqual((stats["jpg_count"], stats["raw_count"], stats["ok_count"]), (3, 1, 2))
            self.assertEqual(stats["pair_counts"]["字节完全相同，沿用参照 RAW"], 1)
            self.assertEqual(stats["grade_counts"]["C"], 2)
            self.assertEqual(stats["recommendations"]["完全相同"], 1)
            self.assertEqual(stats["archive"]["graded"], 2)
            self.assertEqual(next(Path(stats["archive"]["folder"]).rglob("*.JPG")).read_bytes(), im.read_bytes())
            self.assertIn("data:image/jpeg", (dest/"照片预览.html").read_text())
            self.assertEqual(run(dest).returncode, 0)
            self.assertEqual(json.loads((dest/"运行摘要.json").read_text())["cache_hits"], 2)
            self.assertEqual(before, snapshot())


if __name__ == "__main__":
    unittest.main()
