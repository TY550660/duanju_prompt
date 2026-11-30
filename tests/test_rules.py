"""校验规则的离线测试：不调模型、不需要 Key。"""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from duanju import (  # noqa: E402
    audit, jimeng_duration, jimeng_pack, merge_characters, merge_scenes,
)
from duanju.core import scrub_subject_desc  # noqa: E402

CHARS = [{"id": "CHAR_01", "name": "沈九"}, {"id": "CHAR_02", "name": "阿七"}]
SCENES = [{"id": "SCENE_01", "name": "前厅"}]


def shot(**kw):
    base = {
        "no": "SC01", "scene": "SCENE_01", "char_id": "CHAR_01",
        "cast": ["CHAR_01"], "shot_type": "中景", "move": "固定",
        "duration": 5, "action": "", "line": "", "narration": "",
        "first_frame": "中景，前厅，沈九站着", "prompt": "固定，沈九站着",
    }
    base.update(kw)
    return base


def types(report):
    return [i["type"] for i in report["issues"]]


class TestRules(unittest.TestCase):

    def test_line_too_long(self):
        s = shot(line="这是一句非常非常长的台词，五秒钟根本说不完还要继续往下说")
        report = audit("沈九说话。", CHARS, SCENES, [s], mood="压抑")
        self.assertIn("台词超时", types(report))

    def test_bad_duration(self):
        report = audit("沈九说话。", CHARS, SCENES, [shot(duration=6)], mood="压抑")
        self.assertIn("时长档位不存在", types(report))

    def test_posture_ignores_unnamed_subject(self):
        # 「门口有个女人跪着」不能算到沈九头上
        report = audit("门口有个女人跪着不走。", CHARS, SCENES, [shot()], mood="压抑")
        self.assertNotIn("姿态与原文不符", types(report))

    def test_posture_catches_kneel_to_sit(self):
        report = audit("沈九跪在前厅的砖地上。", CHARS, SCENES,
                       [shot(first_frame="中景，沈九坐在椅子上")], mood="压抑")
        self.assertIn("姿态与原文不符", types(report))

    def test_missing_reaction_shot(self):
        reveal = shot(action="沈九卷起袖子，露出腕上的伤",
                      cast=["CHAR_01", "CHAR_02"],
                      first_frame="近景，沈九卷起袖子，露出腕上的伤")
        after = shot(no="SC02", action="沈九放下袖子")
        report = audit("沈九卷起袖子。", CHARS, SCENES, [reveal, after], mood="压抑")
        self.assertIn("缺反应镜头", types(report))

    def test_anchor_conflict(self):
        a = shot(first_frame="中景，门内昏暗，沈九站着")
        b = shot(no="SC02", shot_type="全景", first_frame="全景，沈九站在门外，门在左侧")
        report = audit("沈九站在门口。", CHARS, SCENES, [a, b], mood="压抑")
        self.assertIn("同一场景方位矛盾", types(report))

    def test_edit_word_in_first_frame(self):
        report = audit("沈九抬头。", CHARS, SCENES,
                       [shot(first_frame="闪回，沈九的童年")], mood="压抑")
        self.assertIn("首帧含剪辑手法", types(report))

    def test_unknown_cast_id(self):
        report = audit("沈九抬头。", CHARS, SCENES,
                       [shot(cast=["CHAR_01", "CHAR_99"])], mood="压抑")
        self.assertIn("cast 引用错误", types(report))


class TestHelpers(unittest.TestCase):

    def test_duration_mapping(self):
        self.assertEqual(jimeng_duration(5), 5)
        self.assertEqual(jimeng_duration(7), 10)
        self.assertEqual(jimeng_duration("bad"), 5)

    def test_scrub_subject_desc(self):
        out = scrub_subject_desc("二十岁，玄色劲装，眼神锐利")
        self.assertEqual(out, "二十岁，眼神锐利")

    def test_merge_keeps_old_id(self):
        merged = merge_characters(
            [{"id": "CHAR_01", "name": "沈九", "subject_desc": "清瘦"}],
            [{"id": "CHAR_07", "name": "沈九", "role": "女主"},
             {"id": "CHAR_08", "name": "阿七", "role": "配角"}],
        )
        self.assertEqual([c["name"] for c in merged], ["沈九", "阿七"])
        self.assertEqual(merged[0]["id"], "CHAR_01")
        self.assertEqual(merged[0]["role"], "女主")
        self.assertEqual(merged[1]["id"], "CHAR_02")

    def test_merge_scenes_by_name(self):
        merged = merge_scenes([{"id": "SCENE_01", "name": "前厅", "desc": "门在左"}],
                              [{"id": "SCENE_05", "name": "前厅"}])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["id"], "SCENE_01")

    def test_jimeng_pack_closes_mouth(self):
        md = jimeng_pack(
            "测试短剧",
            [{"id": "CHAR_01", "name": "沈九", "role": "女主",
              "subject_desc": "二十岁，清瘦", "prompt_3view": "沈九，黑发，青衫"}],
            [{"id": "SCENE_01", "name": "前厅", "desc": "门在左侧，油灯"}],
            [shot(line="", action="沈九抬头")],
            {"title": "第一集", "mood": "压抑"},
            {"issues": [], "total_shots": 1},
        )
        self.assertIn("即梦测试包", md)
        self.assertIn("唇部闭合", md)
        self.assertIn("沈九_三视图.png", md)


if __name__ == "__main__":
    unittest.main()
