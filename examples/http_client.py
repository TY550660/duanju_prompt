"""
调 HTTP 接口的示例：提交任务 → 轮询 → 拿结果
================================================
只用标准库，不需要装 requests。

先启动服务：
    python server.py

再跑这个（另开一个终端）：
    python examples/http_client.py

如果你的服务不在本机：
    set MODULE_URL=http://1.2.3.4:8000
    set MODULE_TOKEN=你的令牌
"""

import json
import os
import pathlib
import time
import urllib.error
import urllib.request

BASE = os.environ.get("MODULE_URL", "http://127.0.0.1:8000").rstrip("/")
TOKEN = os.environ.get("MODULE_TOKEN", "").strip()

HERE = pathlib.Path(__file__).resolve().parent


def _request(method: str, path: str, payload: dict = None, timeout: int = 180) -> dict:
    url = f"{BASE}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body.strip().startswith(("{", "[")) else {"text": body}
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:300]
        raise SystemExit(f"{method} {path} → HTTP {e.code}：{detail}")
    except urllib.error.URLError as e:
        raise SystemExit(f"连不上 {BASE}：{e.reason}")


def main() -> None:
    print("健康检查：", _request("GET", "/v1/health"))

    novel = (HERE / "sample_novel.txt").read_text(encoding="utf-8")

    # ---- 异步方式（推荐）：提交后立刻返回，不占连接 ----
    job = _request("POST", "/v1/render/async", {
        "novel": novel,
        "style": "国风水墨插画",
        "episode": 1,
    })
    tid = job["task_id"]
    print(f"\n已提交，task_id={tid}，预计 {job['estimated_seconds']} 秒")

    deadline = time.time() + 300
    while time.time() < deadline:
        time.sleep(3)
        t = _request("GET", f"/v1/tasks/{tid}")
        print(f"  {t['status']}…")
        if t["status"] == "done":
            r = t["result"]
            print(f"\n《{r['adapted']['title']}》 {len(r['shots'])} 镜 / "
                  f"{sum(s['duration'] for s in r['shots'])} 秒，"
                  f"耗时 {t['elapsed_ms'] / 1000:.1f}s")
            out = pathlib.Path.cwd() / "out_http.json"
            out.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"结果已存 {out}")

            # 顺手换一份即梦操作单（接口返回 Markdown 纯文本）
            md = _request("POST", "/v1/jimeng", {
                "name": "测试短剧",
                "characters": r["characters"],
                "scenes": r["scenes"],
                "shots": r["shots"],
                "adapted": r["adapted"],
                "report": r["report"],
                "style": "国风水墨插画",
            })
            (pathlib.Path.cwd() / "out_http_pack.md").write_text(
                md.get("text", ""), encoding="utf-8")
            print("操作单已存 out_http_pack.md")
            return
        if t["status"] == "failed":
            raise SystemExit(f"渲染失败：{t['error']}")

    raise SystemExit("等了 5 分钟还没好，去服务端日志看看")


if __name__ == "__main__":
    main()
