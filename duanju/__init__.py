"""
AI 短剧提示词模块
==================
把一段小说渲染成一套可以直接开拍、且跨镜一致的短剧素材：

    小说 → 成品剧本 → 角色卡 + 场景卡 → 分镜表 → 一致性校验报告

最简用法：

    from duanju import configure, render

    configure(api_key="sk-xxx")
    r = render("雨下了三天，青石巷的药铺没什么客人……")

    print(r["adapted"]["title"])                 # 本集标题
    print(r["adapted"]["script"])                # 成品剧本（拍什么）
    for s in r["shots"]:                         # 分镜表（怎么拍）
        print(s["no"], s["first_frame"])         # 首帧图提示词
        print(s["prompt"])                       # 图生视频提示词

只要提示词、不想要角色卡和剧本，用分步接口：

    from duanju import configure, adapt, extract, storyboard, validate
    script = adapt(novel)["script"]
    data   = extract(script)
    shots  = storyboard(script, data["characters"], data["scenes"])["shots"]
    report = validate(data["characters"], data["scenes"], shots)

要给人照着操作的手册（Markdown），用 jimeng_pack()。
"""

from .core import (
    # 配置与异常
    configure, current_config, ModelError, DEFAULT_API_URL, DEFAULT_MODEL,
    # 主流程
    render, run_pipeline,
    # 分步能力
    adapt, extract, storyboard, validate, audit,
    # 单条校验规则（想自己挑着用就调这些，签名见 core.py）
    check_script, check_hooks, check_posture, check_reaction, check_tone,
    check_anchor, check_face, check_narration, check_total_duration,
    check_ending_coverage, check_duplicate_scene,
    # 素材：角色卡 / 场景卡 / 即梦提示词
    enrich_character, subject_info, three_view_prompt, scene_prompt,
    jimeng_pack, jimeng_duration, shot_cast,
    # 跨集续写用的合并工具
    merge_characters, merge_scenes, attach_new_scenes,
    # 常量
    DEFAULT_STYLE, DEFAULT_MOOD, STYLE_PRESETS,
)

__version__ = "1.0.0"

__all__ = [
    "configure", "current_config", "ModelError", "DEFAULT_API_URL", "DEFAULT_MODEL",
    "render", "run_pipeline",
    "adapt", "extract", "storyboard", "validate", "audit",
    "check_script", "check_hooks", "check_posture", "check_reaction",
    "check_tone", "check_anchor", "check_face", "check_narration",
    "check_total_duration", "check_ending_coverage", "check_duplicate_scene",
    "enrich_character", "subject_info", "three_view_prompt", "scene_prompt",
    "jimeng_pack", "jimeng_duration", "shot_cast",
    "merge_characters", "merge_scenes", "attach_new_scenes",
    "DEFAULT_STYLE", "DEFAULT_MOOD", "STYLE_PRESETS",
    "__version__",
]
