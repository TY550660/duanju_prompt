"""
最小可跑示例：一段小说 → 一套分镜 + 一份即梦操作单
=====================================================
先在仓库根目录给 Key（任选一种）：
    set DEEPSEEK_API_KEY=sk-xxx        （Windows cmd）
    $env:DEEPSEEK_API_KEY="sk-xxx"     （PowerShell）
    export DEEPSEEK_API_KEY=sk-xxx     （macOS / Linux）

然后运行：
    python examples/local_run.py

产物写到当前目录的 ./out/ 下：
    result.json       完整结构，含剧本、角色、场景、分镜、校验报告
    script.txt        成品剧本，纯文本
    jimeng_pack.md    即梦操作单，照着一步步点
"""

import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import duanju  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path.cwd() / "out"


def main() -> None:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise SystemExit("先设置环境变量 DEEPSEEK_API_KEY")

    duanju.configure(api_key=key)

    novel = (HERE / "sample_novel.txt").read_text(encoding="utf-8")
    print(f"原文 {len(novel)} 字，开始渲染……（大约 40~90 秒）\n")

    r = duanju.render(novel, style="国风水墨插画")

    a, shots, report = r["adapted"], r["shots"], r["report"]
    total = sum(s["duration"] for s in shots)

    print(f"《{a['title']}》  基调：{a['mood']}")
    print(f"{len(shots)} 镜 / {total} 秒 / 人物 {len(r['characters'])} 个 / 场景 {len(r['scenes'])} 个")
    print(f"校验：{len(report['issues'])} 处待处理\n")

    for s in shots:
        line = f"（{s['line']}）" if s.get("line") else ""
        print(f"  {s['no']}  {s['duration']}s  {s['shot_type']}·{s['move']}  {s['action']}{line}")

    OUT.mkdir(exist_ok=True)
    (OUT / "result.json").write_text(
        json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "script.txt").write_text(a["script"], encoding="utf-8")
    (OUT / "jimeng_pack.md").write_text(
        duanju.jimeng_pack("测试短剧", r["characters"], r["scenes"], shots, a, report),
        encoding="utf-8",
    )

    print(f"\n已写入 {OUT}")
    print("  result.json / script.txt / jimeng_pack.md")


if __name__ == "__main__":
    main()
