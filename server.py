"""
短剧提示词模块 · HTTP 接口层
=============================
给「不想装 Python 环境、只想发 HTTP 请求」的调用方用。

启动：
    pip install -r requirements.txt
    set DEEPSEEK_API_KEY=sk-xxx      # Windows
    export DEEPSEEK_API_KEY=sk-xxx   # macOS / Linux
    python server.py                 # 或 uvicorn server:app --port 8000

接口：
    POST /v1/render          同步渲染，一次调用拿到全套结果（耗时 40~180 秒）
    POST /v1/render/async    提交任务，立刻返回 task_id，再轮询
    GET  /v1/tasks/{id}      查任务状态与结果
    POST /v1/jimeng          把 render 的结果转成「照着做就行」的即梦操作单
    GET  /v1/styles          预设画风列表
    GET  /v1/health          健康检查

设计约束：
    · 无状态：不存项目、不写磁盘，结果全在响应体里，存不存、存在哪由调用方决定
    · 可选鉴权：设了 MODULE_TOKEN 就要求 Bearer，不设则谁都能调（仅限内网）
    · 单实例：异步任务存在本进程内存，重启即丢；要多实例请换 Redis 队列
"""

import os
import threading
import time
import uuid
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

import duanju

# ---------------- 启动时配置 ----------------

duanju.configure(
    api_key=os.environ.get("DEEPSEEK_API_KEY", "").strip() or None,
    api_url=os.environ.get("DEEPSEEK_API_URL", "").strip() or None,
    model=os.environ.get("DEEPSEEK_MODEL", "").strip() or None,
    timeout=int(os.environ.get("MODEL_TIMEOUT", "120")),
    use_proxy=os.environ.get("USE_PROXY", "").lower() in ("1", "true", "yes"),
)

MODULE_TOKEN = os.environ.get("MODULE_TOKEN", "").strip()
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*").strip()

app = FastAPI(
    title="短剧提示词模块",
    description="小说 → 成品剧本 → 角色卡 + 场景卡 → 分镜表 + 双提示词 → 一致性报告",
    version=duanju.__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in CORS_ORIGINS.split(",")] if CORS_ORIGINS != "*" else ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _auth(authorization: Optional[str]) -> None:
    """设了 MODULE_TOKEN 才校验，没设就放行（默认内网直连场景）"""
    if not MODULE_TOKEN:
        return
    token = (authorization or "").removeprefix("Bearer ").strip()
    if token != MODULE_TOKEN:
        raise HTTPException(status_code=401, detail="鉴权失败：缺少或错误的 Bearer Token")


# ---------------- 请求模型 ----------------

class RenderRequest(BaseModel):
    novel: str = Field(..., min_length=10, description="小说原文，建议 800~3000 字")
    style: str = Field(duanju.DEFAULT_STYLE, description="画风，见 GET /v1/styles")
    adapt: bool = Field(True, description="是否先写成一集成品剧本。关掉则直接拿原文分段")
    episode: int = Field(1, ge=1, description="第几集，1 开始")
    prev: Optional[dict] = Field(
        None,
        description="上一集的完整结果（含 adapted 与 shots）。续写时传，用来接住前情",
    )
    characters: Optional[list] = Field(
        None, description="已有角色库。续写时把上一集的 characters 传回来，保证跨集不换脸",
    )
    scenes: Optional[list] = Field(
        None, description="已有场景库。同上",
    )


class JimengRequest(BaseModel):
    name: str = Field("未命名短剧", description="剧名，写在操作单标题上")
    characters: list = Field(..., description="render 返回的 characters")
    scenes: list = Field(..., description="render 返回的 scenes")
    shots: list = Field(..., description="render 返回的 shots")
    adapted: Optional[dict] = Field(None, description="render 返回的 adapted")
    report: Optional[dict] = Field(None, description="render 返回的 report")
    style: str = Field(duanju.DEFAULT_STYLE, description="画风")


# ---------------- 渲染 ----------------

def _do_render(req: RenderRequest) -> dict:
    t0 = time.time()
    result = duanju.render(
        req.novel,
        adapt_first=req.adapt,
        style=req.style,
        prev=req.prev,
        episode=req.episode,
        characters=req.characters,
        scenes=req.scenes,
    )
    result["_meta"] = {
        "elapsed_ms": int((time.time() - t0) * 1000),
        "model": duanju.current_config()["model"],
        "version": duanju.__version__,
    }
    return result


@app.post("/v1/render")
def render(req: RenderRequest, authorization: Optional[str] = Header(None)):
    """同步渲染。

    一次要调 3 次大模型，正常 40~90 秒，慢的时候接近 3 分钟。
    调用方的 HTTP 超时必须设到 180 秒以上，否则会看到「请求失败」但后端其实写完了。
    前端/网关如果等不了这么久，改用 /v1/render/async。
    """
    _auth(authorization)
    try:
        return _do_render(req)
    except duanju.ModelError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"渲染失败：{e}")


# ---------------- 异步任务 ----------------

_TASKS: dict = {}
_TASK_LOCK = threading.Lock()
_TASK_TTL = 3600  # 结果保留 1 小时，够调用方轮询完
_SEM = threading.Semaphore(int(os.environ.get("MAX_CONCURRENCY", "2")))


def _gc_tasks() -> None:
    now = time.time()
    with _TASK_LOCK:
        for tid in [k for k, v in _TASKS.items() if now - v["created_at"] > _TASK_TTL]:
            _TASKS.pop(tid, None)


def _run_task(tid: str, req: RenderRequest) -> None:
    with _SEM:
        _TASKS[tid]["status"] = "running"
        try:
            _TASKS[tid]["result"] = _do_render(req)
            _TASKS[tid]["status"] = "done"
        except duanju.ModelError as e:
            _TASKS[tid]["status"] = "failed"
            _TASKS[tid]["error"] = str(e)
        except Exception as e:  # noqa: BLE001
            _TASKS[tid]["status"] = "failed"
            _TASKS[tid]["error"] = f"渲染失败：{e}"
        finally:
            _TASKS[tid]["finished_at"] = time.time()


@app.post("/v1/render/async")
def render_async(req: RenderRequest, authorization: Optional[str] = Header(None)):
    """提交渲染任务，立刻返回 task_id。用 GET /v1/tasks/{id} 轮询。"""
    _auth(authorization)
    _gc_tasks()
    tid = uuid.uuid4().hex[:12]
    with _TASK_LOCK:
        _TASKS[tid] = {"status": "queued", "created_at": time.time(),
                       "result": None, "error": None}
    threading.Thread(target=_run_task, args=(tid, req), daemon=True).start()
    return {"task_id": tid, "status": "queued",
            "poll": f"/v1/tasks/{tid}", "estimated_seconds": 60}


@app.get("/v1/tasks/{tid}")
def get_task(tid: str, authorization: Optional[str] = Header(None)):
    """查任务。status: queued / running / done / failed。
    done 时 result 里是完整的 render 响应，failed 时看 error。"""
    _auth(authorization)
    t = _TASKS.get(tid)
    if not t:
        raise HTTPException(status_code=404, detail="任务不存在或已过期（保留 1 小时）")
    out = {"task_id": tid, "status": t["status"]}
    if t["status"] == "done":
        out["result"] = t["result"]
        out["elapsed_ms"] = int((t["finished_at"] - t["created_at"]) * 1000)
    elif t["status"] == "failed":
        out["error"] = t["error"]
    return out


# ---------------- 即梦操作单 ----------------

@app.post("/v1/jimeng", response_class=PlainTextResponse)
def jimeng(req: JimengRequest, authorization: Optional[str] = Header(None)):
    """把 render 结果转成一份 Markdown 操作单：先建主体、再建场景、逐镜首帧、逐镜视频。

    产物是给人照着点即梦用的，不是给程序读的。
    """
    _auth(authorization)
    return duanju.jimeng_pack(
        req.name, req.characters, req.scenes, req.shots,
        req.adapted, req.report or {"issues": [], "total_shots": len(req.shots)},
        style=req.style,
    )


# ---------------- 杂项 ----------------

@app.get("/v1/styles")
def list_styles():
    """预设画风。也可以自己传任意中文描述，比如「90 年代港片色调」"""
    return {"presets": duanju.STYLE_PRESETS, "default": duanju.DEFAULT_STYLE}


@app.get("/v1/health")
def health():
    """健康检查。不校验 Key 是否有效（那要花钱），只看模块是否加载成功。"""
    return {
        "status": "ok",
        "version": duanju.__version__,
        "model": os.environ.get("DEEPSEEK_MODEL") or duanju.DEFAULT_MODEL,
        "auth_required": bool(MODULE_TOKEN),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")),
                reload=False)
