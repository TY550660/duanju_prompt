"""
AI 短剧提示词模块 · 核心
=========================
输入一段小说，输出一集可直接开拍的短剧成品脚本
+ 角色卡 + 场景卡 + 分镜表 + 即梦提示词 + 一致性校验报告。

设计约束：
  · 只用 Python 标准库，不引第三方依赖，方便塞进任何项目
  · 不读写磁盘、不打印，产物一律通过返回值交给调用方
  · 提示词全部在 prompts.py，改提示词不用碰这个文件
  · 模型接入通过 configure() 注入，支持任何 OpenAI 兼容接口
"""

import json
import os
import re
import urllib.error
import urllib.request

from .prompts import (
    ADAPT_SYSTEM, ADAPT_USER,
    DEFAULT_MOOD, DEFAULT_STYLE, STYLE_PRESETS,
    EXTRACT_SYSTEM, EXTRACT_USER,
    STORYBOARD_SYSTEM, STORYBOARD_USER,
)

DEFAULT_API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-chat"

# 运行时配置。模块导入时不做任何 IO，也不读 .env，
# 这样嵌到别人项目里不会因为找不到 key 就 import 失败。
_CONFIG = {
    "api_key": "",
    "api_url": DEFAULT_API_URL,
    "model": DEFAULT_MODEL,
    "timeout": 120,
    "use_proxy": False,
}


class ModelError(Exception):
    """模型调用失败，或返回的内容不是合法 JSON/不符合结构。

    属性 raw 存模型原始返回（仅在 JSON 解析失败时有值），
    方便调用方把原文记到自己的日志或数据库里排查。
    """


def configure(api_key: str = None, api_url: str = None,
              model: str = None, timeout: int = None,
              use_proxy: bool = None) -> None:
    """配置模型接入。进程内全局生效，调一次即可。

    api_key:  DeepSeek（或任何 OpenAI 兼容服务）的 Key。
             不传则依次尝试环境变量 DEEPSEEK_API_KEY、同目录 .env。
    api_url:  完整地址，默认 https://api.deepseek.com/chat/completions。
             换成中转、通义、Kimi 等兼容接口时改这里。
    model:    模型名，默认 deepseek-chat。
    timeout:  单次请求超时秒数，默认 120。整条流水线要调 3 次模型，
              每次都可能跑 20~60 秒，别设太小。
    use_proxy: 是否走系统代理。默认 False（直连）。服务器上如果有
              http_proxy 环境变量，且访问模型接口必须经过它，就传 True。
    """
    global _OPENER
    if api_key is not None:
        _CONFIG["api_key"] = api_key
    if api_url:
        _CONFIG["api_url"] = api_url
    if model:
        _CONFIG["model"] = model
    if timeout:
        _CONFIG["timeout"] = timeout
    if use_proxy is not None:
        _CONFIG["use_proxy"] = use_proxy
        _OPENER = _build_opener(use_proxy)


def _resolve_key() -> str:
    """按 显式配置 → 环境变量 → .env 的顺序找 Key，都找不到才报错"""
    if _CONFIG["api_key"]:
        return _CONFIG["api_key"]
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        _CONFIG["api_key"] = key
        return key
    env_file = os.path.join(os.getcwd(), ".env")
    if os.path.exists(env_file):
        with open(env_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("DEEPSEEK_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if key:
                        _CONFIG["api_key"] = key
                        return key
    raise ModelError(
        "没找到 API Key：调用前先 configure(api_key='sk-xxx')，"
        "或设置环境变量 DEEPSEEK_API_KEY"
    )

# 中文语速 4~5 字/秒，取 4.5 保守值，再留 20% 气口
CHARS_PER_SEC = 4.5
LINE_CAPACITY_RATIO = 0.8

# 外貌由参考图锁定，提示词里再描述一遍会和参考图打架
APPEARANCE_WORDS = [
    "长发", "短发", "齐肩", "马尾", "刘海", "黑发", "金发", "白发",
    "襦裙", "长裙", "红衣", "红裙", "白衣", "玄色", "青色", "披风",
    "杏眼", "鹅蛋脸", "眉峰", "肤色",
]


def _build_opener(use_proxy: bool):
    """默认直连：环境里的 http_proxy 时常失效并返回 502。

    服务器上必须走代理时用 configure(use_proxy=True)。
    """
    if use_proxy:
        return urllib.request.build_opener()
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


_OPENER = _build_opener(False)


def _chat_raw(system: str, user: str, json_mode: bool = True,
              temperature: float = 0.3, retries: int = 2) -> dict:
    """调 DeepSeek，流式返回，直接给解析好的 dict。"""
    payload = {
        "model": _CONFIG["model"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "stream": True,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    content = ""

    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            _CONFIG["api_url"],
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Authorization": f"Bearer {_resolve_key()}",
            },
            method="POST",
        )
        content = ""
        try:
            with _OPENER.open(req, timeout=_CONFIG["timeout"]) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    for ch in chunk.get("choices", []):
                        piece = ch.get("delta", {}).get("content") or ""
                        if piece:
                            content += piece
            break
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "ignore")[:500]
            # 5xx 是服务端临时故障，值得重试；4xx 是自己的问题（key/参数），重试没用
            if e.code >= 500 and attempt < retries:
                continue
            raise ModelError(f"HTTP {e.code}: {body}")
        except (TimeoutError, urllib.error.URLError, OSError) as e:
            if attempt < retries:
                continue
            raise ModelError(f"请求失败（已重试 {retries} 次）：{e}")

    if not content.strip():
        raise ModelError("模型返回空内容")

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", content)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
        err = ModelError(f"模型返回的不是合法 JSON：{content[:400]}")
        err.raw = content
        raise err


# ---------------- 第 0 步：剧情改编（去冗余，但只分级不乱删）----------------


def _prev_block(prev: dict, episode: int, board: bool = False) -> str:
    """把上一集压成交接说明，塞进改编 / 分镜提示词。

    放剧本全文而不是摘要：续写最常见的崩法是接不上最后一个动作，
    而摘要会被模型当成背景介绍，不是「刚才发生的事」。
    """
    if not prev:
        return ""
    a = prev.get("adapted") or {}
    shots = prev.get("shots") or []

    lines = ["【前情：上一集已经拍完，这一集必须接住】"]
    if a.get("title"):
        lines.append(f"上一集标题：{a['title']}")
    if a.get("mood"):
        lines.append(f"全片基调（沿用，不许换）：{a['mood']}")
    script = (a.get("script") or "").strip()
    if script:
        lines += ["上一集成品剧本（全文）：", "<<<", script, ">>>"]
    if shots:
        lines.append("上一集最后三镜：")
        for s in shots[-3:]:
            seg = f"· {s.get('no', '')} {(s.get('action') or '').strip()}"
            if (s.get("line") or "").strip():
                seg += f"（台词：{s['line']}）"
            lines.append(seg)

    lines.append("")
    if board:
        lines += [
            "【续写的分镜要求】",
            "1. 本集第一镜必须接住上一集最后一镜的动作或悬念，不许从日常动作重新起头。",
            "2. 角色库和场景库是跨集锁定的：老角色只准引用已有 id，不许改名、不许重写长相；",
            "   老地点必须复用已有 scene id，不许为同一个地方新建第二张场景卡。",
            "3. 只有这一集第一次出现的人 / 地点，才在 new_scenes 里补卡、才用新的 CHAR 编号。",
            "",
        ]
    else:
        lines += [
            f"【续写硬性要求（第 {episode} 集）】",
            "1. 本集第一场必须接住上一集最后一个动作或悬念，不许另起一个不相干的开场。",
            "2. 上一集已经交代过的事件不许重演；上一集留下的悬念在这一集要推进（不必解决）。",
            "3. 人物姓名、身份、年龄、关系、称呼一律沿用，不许改名、不许换设定。",
            "4. 沿用全片基调，不许换调性。",
            "5. 上一集已经建立的地点沿用同一处（同一间药铺、同一扇门），不要另造一个同名的。",
            "6. 时间要接住：上一集停在夜里，紧接着发生的部分就还是夜；",
            "   要跳到第二天，必须由剧情明说（如「天亮了」「三日后」），不许悄悄换成白天。",
            "",
        ]
    return "\n".join(lines) + "\n"


def adapt(novel: str, prev: dict = None, episode: int = 1) -> dict:
    """把小说写成一集成品剧本，同时输出删减决策清单（只分级，不静默删除）。

    prev / episode 用来续写：prev 是上一章的完整记录（含成品剧本和分镜），
    会原样塞进提示词，保证这一集接得住上一集最后一个动作。
    """
    note = "作为整部剧的第一集。" if not prev else f"作为整部剧的第 {episode} 集，紧接上一集。"
    user = (
        ADAPT_USER
        .replace("{episode_note}", note)
        .replace("{prev_block}", _prev_block(prev, episode))
        .replace("{nove}", novel)
    )
    data = _chat_raw(ADAPT_SYSTEM, user, temperature=0.4)
    if not (data.get("script") or "").strip():
        raise ModelError("改编失败：模型没返回剧本")
    # mood 会拼进每一镜的首帧提示词，是全片的调性锚；模型漏写时兜底
    data["mood"] = (data.get("mood") or "").strip() or DEFAULT_MOOD
    return data


# ---------------- 第 1 步：提取角色卡 + 场景卡 ----------------


def extract(novel: str, style: str = DEFAULT_STYLE) -> dict:
    """提取角色卡 + 场景卡。style 会写进三视图提示词的画风位。"""
    user = EXTRACT_USER.replace("{nove}", novel).replace("{style}", style)
    data = _chat_raw(EXTRACT_SYSTEM, user)
    # 模型偶尔漏字段，统一在这里补齐，保证网页、接口、即梦包拿到同一份数据
    data["characters"] = [
        enrich_character(c) for c in (data.get("characters") or [])
    ]
    return data


# ---------------- 第 2 步：生成分镜 ----------------


def storyboard(novel: str, characters: list, scenes: list,
               style: str = DEFAULT_STYLE, mood: str = DEFAULT_MOOD,
               prev: dict = None, episode: int = 1) -> dict:
    user = (
        STORYBOARD_USER
        .replace("{characters}", json.dumps(characters, ensure_ascii=False, indent=2))
        .replace("{scenes}", json.dumps(scenes, ensure_ascii=False, indent=2))
        .replace("{style}", style)
        .replace("{mood}", mood or DEFAULT_MOOD)
        .replace("{prev_block}", _prev_block(prev, episode, board=True))
        .replace("{nove}", novel)
    )
    return _chat_raw(STORYBOARD_SYSTEM, user, temperature=0.4)


# ---------------- 第 3 步：一致性校验（纯代码，不花 token）----------------

# 日常动作词：改编剧本里不该出现，出现说明「说删了但没真删」
DAILY_ACTION_WORDS = [
    "起床", "漱口", "洗脸", "洗漱", "推窗", "望窗外", "擦桌", "擦柜台",
    "收拾屋子", "整理账本", "整理东西", "倒茶", "喝茶", "倒水", "喝水",
    "发呆", "寒暄",
]


# 剪辑手法词：首帧图是一张静止照片，画不出这些，出现说明分镜写错了
EDIT_WORDS = ["叠化", "闪回", "转场", "淡入", "淡出", "分屏", "画中画", "蒙太奇"]

# 姿态词：原文写跪/趴/躺，镜头却写成坐，是最常见也最致命的姿态错
KNEEL_WORDS = ["跪", "伏地", "趴", "卧病", "躺", "蹲"]
SIT_WORDS = ["坐", "落座", "入座"]


def check_posture(source: str, characters: list, shots: list) -> list:
    """按原文核对人物姿态。

    模型看到「前厅」「桌案」会自动脑补成坐姿，哪怕原文写的是跪。
    提示词劝不住，只能让代码拿原文对一遍。

    source 传小说原文而不是改编后的剧本：改编可能把「跪」当成辅助事件压掉，
    那样剧本里就没这个词了，只有原文还留着。
    """
    issues = []
    name_of = {c["id"]: c.get("name", "") for c in characters}
    kneel = {}
    last_cid = None

    for sent in re.split(r"[。！？\n]", source):
        if not sent.strip():
            continue
        names_here = [cid for cid, name in name_of.items() if name and name in sent]
        # 主语判定：用代词开头时，主语是上一个人名提到的人。
        # 「他在前厅跪了半个时辰，父亲才出来」——跪的是他，不是后出现的父亲。
        if names_here:
            subj = last_cid if sent.strip().startswith(("他", "她")) else names_here[0]
            last_cid = subj
        elif sent.strip().startswith(("他", "她")):
            subj = last_cid
        else:
            # 没有角色名也不是代词开头，主语是没有名字的路人，跳过。
            # 宁可漏判也不误报：报错几次之后，看报告的人就会跳过整份报告。
            continue

        hit = next((w for w in KNEEL_WORDS if w in sent), None)
        if subj and hit:
            kneel.setdefault(subj, hit)

    for shot in shots:
        cid = shot.get("char_id", "")
        if cid not in kneel:
            continue
        txt = (shot.get("first_frame", "") or "") + (shot.get("action", "") or "")
        if any(w in txt for w in SIT_WORDS):
            issues.append({
                "level": "提示", "shot": shot.get("no", "?"), "type": "姿态与原文不符",
                "detail": f"原文里 {name_of[cid]} 是「{kneel[cid]}」的状态，这一镜写成坐姿。"
                          f"生成前手改一下，否则整场戏的情绪会跑掉",
            })
    return issues


# 揭示性动作：把平时看不到的信息亮给观众看。亮完没人接，后面的态度变化就成了空转。
REVEAL_WORDS = (
    "卷起", "撩起", "挽起", "露出", "掏出", "取出", "拿出", "摊开",
    "亮出", "扯开", "解开", "推开门", "推开", "掀开",
)

# 钩子事件：有人上门、求助、送东西、闯进来。这类事件常由一个没名字的路人带来，
# 最容易被当成路人删掉，但删了它，主角后面的举动就没有动机。
# 只收「明确有人来求助」的词，不收「抓药」「诊病」这类场景或手艺词——那些会天天误报。
HOOK_GROUPS = [
    ("有人求医求助", ("求医", "求药", "看病", "瞧病", "问诊", "救救", "救命", "求救")),
    ("有人登门", ("登门", "上门", "来找", "来寻", "来求", "闯进", "冲进")),
    ("送东西来", ("送来", "捎来", "递给")),
]

# 反应的表现：眼神变了、脸白了、身子僵住。同框里已有这些反应就算接住，
# 没给独立特写只是剪辑不够狠，不是叙事断了。
REACTION_HINTS = (
    "震惊", "一缩", "脸色", "眼神", "盯着", "看着", "望向", "转头",
    "怔", "颤", "僵", "一凛", "变色", "屏住",
)

# 与基调冲突的词：全片压抑，某镜写「明亮暖光 + 笑呵呵」，剪进去就是两部剧。
# 光线是画面底色，报警告；表情可以笑，只报提示。
TONE_CLASH_LIGHT = ["明亮", "阳光", "明媚", "温馨", "欢快", "喜庆", "热闹", "暖融融"]
TONE_CLASH_FACE = ["笑呵呵", "笑盈盈", "嬉笑", "打闹", "眉开眼笑", "轻松愉快"]

# 空间锚点：人在门内还是门外、门在哪一侧、光从哪来。
# 同场景两镜说法不一致，生成出来就是两个地方，剪在一起一眼出戏。
ANCHOR_WORDS = (
    "门内", "门外", "屋内", "屋外", "院内", "院外", "画面左", "画面右",
    "左侧", "右侧", "前景", "后景", "背对", "面向", "站在", "坐在",
    "柜台后", "柜台前", "窗前", "屏风后", "门槛",
    "正前方", "画面中", "画面中央", "镜头前",
)
# 只把「人在空间里侧还是外侧」当矛盾。画面左右是人物望向哪边，
# 同一人在不同镜头里望左望右很正常，算进来会天天误报。
ANCHOR_PAIRS = [
    ("门内", "门外"), ("屋内", "屋外"), ("院内", "院外"),
]


def check_duplicate_scene(scenes: list) -> list:
    """同一个地点被建成了多张场景卡。

    人物离开又回来（前堂 → 西厢 → 前堂），分段时容易写成两个「前堂」。
    两张卡会生成两套布局，镜头一和镜头九剪在一起，一眼就是换了地方。
    """
    seen = {}
    for i, s in enumerate(scenes, 1):
        n = (s.get("name") or "").strip()
        if n:
            seen.setdefault(n, []).append(i)
    return [
        {
            "level": "警告", "shot": f"场景{cn_num(lst[0])} / 场景{cn_num(lst[1])}",
            "type": "同一地点多张场景卡",
            "detail": f"「{n}」建了 {len(lst)} 张场景卡。人物离开又回来时应该复用同一张，"
                      f"否则同一个房间会出现两套布局，剪在一起像换了地方。"
                      f"删掉多余的那张，让这些镜头挂到同一个场景上",
        }
        for n, lst in seen.items() if len(lst) > 1
    ]


def check_reaction(characters: list, shots: list) -> list:
    """揭示性动作之后，有没有人接住。

    典型的断法：这一镜卷起袖子露出伤，下一镜直接跳到人物交代后事，
    旁人从头到尾没有反应——他后面态度一变就成了没来由。

    判断分两步，顺序不能反：
    ① 同框的人如果在画面里已经有反应，就算接住了，只是没给独立特写；
    ② 同框里没有，才往后两镜找「别人的近景 / 特写」。找不到才是真断。
    """
    issues = []
    name_of = {c["id"]: c.get("name", "") for c in characters}

    for i, shot in enumerate(shots):
        text = f"{shot.get('action') or ''}{shot.get('first_frame') or ''}"
        hit = [w for w in REVEAL_WORDS if w in text]
        if not hit:
            continue

        sid = shot.get("scene", "")
        # 用 char_id（这一镜的主角色）而不是 cast 判断「谁在做这件事」：
        # 揭示镜本身可能是双人同框，另一个人算旁观者
        own = {shot["char_id"]} if shot.get("char_id") else set()
        cast = set(shot.get("cast") or []) | own
        bystanders = cast - own

        # ① 同框里已经写出反应 → 算接住了
        if bystanders and any(w in text for w in REACTION_HINTS):
            continue

        # ② 往后两镜找独立反应镜（必须同场景、别人、近景或特写）
        found = None
        later_ids = set()
        for nxt in shots[i + 1:i + 3]:
            if nxt.get("scene") != sid:
                break
            nxt_ids = set(nxt.get("cast") or [])
            if not nxt_ids and nxt.get("char_id"):
                nxt_ids = {nxt["char_id"]}
            later_ids |= nxt_ids
            if (nxt_ids - own) and ("近景" in (nxt.get("shot_type") or "")
                                    or "特写" in (nxt.get("shot_type") or "")):
                found = nxt
                break
        if found:
            continue

        others = bystanders | (later_ids - own)
        if not others:
            continue  # 这一场本来只有他一个人，谈不上谁来反应

        who = "、".join(name_of.get(x, x) for x in sorted(others))
        issues.append({
            "level": "严重", "shot": shot.get("no", "?"), "type": "缺反应镜头",
            "detail": f"这一镜把关键信息亮出来了（{'/'.join(hit)}），"
                      f"但后面没有 {who} 的反应镜头。观众不知道他看见没看见，"
                      f"他后面态度一变就成了没来由。紧跟补一镜：{who}的脸或眼睛，近景，5 秒",
        })
    return issues


def check_tone(shots: list, mood: str = "") -> list:
    """画面调性有没有跳出全片基调。

    全片压抑，某一镜生成出来却阳光明媚、人物笑得满脸开花，剪进去就是两部剧。
    根源是提示词里真的写了「笑呵呵」「明亮」——模型只是照抄。
    """
    issues = []
    for shot in shots:
        ff = shot.get("first_frame") or ""
        light = [w for w in TONE_CLASH_LIGHT if w in ff]
        face = [w for w in TONE_CLASH_FACE if w in ff]
        if light:
            issues.append({
                "level": "警告", "shot": shot.get("no", "?"), "type": "光线与基调冲突",
                "detail": f"首帧提示词写了 {light}，但全片基调是「{mood or DEFAULT_MOOD}」。"
                          f"这一镜生成出来会比前后亮一档，剪进去像另一部剧。"
                          f"改成侧逆光、压暗背景，把光收回来",
            })
        elif face:
            issues.append({
                "level": "提示", "shot": shot.get("no", "?"), "type": "表情可能跳出基调",
                "detail": f"首帧提示词写了 {face}。人物可以笑，但要用构图和光线压住——"
                          f"否则这一段在「{mood or DEFAULT_MOOD}」里会显得突兀",
            })
    return issues


def check_anchor(shots: list, scenes: list) -> list:
    """同一场景的空间描述有没有互相打架。

    一镜写「站在门口推门板」，下一镜写「门内昏暗」，模型不知道人在里还是外，
    画出来是一间没有门的屋子。不是画风问题，是两张图从一开始就不在同一个空间。
    """
    issues = []
    name_of = {s["id"]: s.get("name", "") for s in scenes}
    by_scene = {}
    for i, s in enumerate(shots, 1):
        by_scene.setdefault(s.get("scene", ""), []).append((i, s))

    for sid, group in by_scene.items():
        if len(group) < 2:
            continue
        # 方位只在中景以上的镜头之间比：特写的背景是虚的，
        # 里面顺嘴提到「门内」不代表这一镜真的换到了门里
        texts = [
            (i, (s.get("first_frame") or "")) for i, s in group
            if not any(k in (s.get("shot_type") or "") for k in ("近景", "特写"))
        ]
        # ① 自相矛盾：同一场景里一镜说门内、另一镜说门外
        for a, b in ANCHOR_PAIRS:
            has_a = [(i, t) for i, t in texts if a in t]
            has_b = [(i, t) for i, t in texts if b in t]
            if has_a and has_b:
                issues.append({
                    "level": "警告", "shot": f"镜头{cn_num(has_a[0][0])} / 镜头{cn_num(has_b[0][0])}",
                    "type": "同一场景方位矛盾",
                    "detail": f"「{name_of.get(sid, sid)}」这几镜里，一镜写「{a}」、"
                              f"另一镜写「{b}」。两镜剪在一起观众会觉得换了地方。"
                              f"统一成同一个方位，或者把「{b}」那镜改成同一侧的另一种说法。"
                              f"（如果「{b}」只是在描述门/屋里面的光线、不是人在那儿，可以忽略这条）",
                })
                break

        # ② 缺失：某一镜完全没写人在哪、光从哪来。
        # 近景/特写不查——那种景别本来就只拍一张脸，写方位反而是废话
        miss = [
            i for i, s in group
            if not any(w in (s.get("first_frame") or "") for w in ANCHOR_WORDS)
            and not any(k in (s.get("shot_type") or "") for k in ("近景", "特写"))
        ]
        if miss:
            issues.append({
                "level": "提示",
                "shot": " / ".join(f"镜头{cn_num(i)}" for i in miss),
                "type": "缺空间锚点",
                "detail": f"「{name_of.get(sid, sid)}」这几镜没有写清人在门内还是门外、"
                          f"门在画面哪一侧。生成出来各画各的，背景就对不上。"
                          f"补一句方位（如「站在门外，门在画面左侧」）",
            })
    return issues


def check_hooks(novel: str, script: str) -> list:
    """原文里的钩子事件，改编后还在不在。

    一个妇人抱着孩子上门求医的整段被删，主角就失去了被卷进来的由头。
    模型判断重不重要时看的是出场人物，不是事件改变了什么，所以要拿代码对一遍。
    """
    issues = []
    lost = []
    for label, words in HOOK_GROUPS:
        in_novel = [w for w in words if w in (novel or "")]
        if not in_novel:
            continue
        if not any(w in (script or "") for w in words):
            lost.append(f"{label}（原文用了「{in_novel[0]}」）")
    if lost:
        issues.append({
            "level": "严重", "shot": "剧本", "type": "钩子事件疑似被删",
            "detail": f"{'、'.join(lost)} 在改编后的剧本里找不到对应表述。"
                      f"这类事件往往是主角后面所有行为的动机来源，删了剧情就断了。"
                      f"确认是有意删的，还是漏了——漏了要补回去",
        })
    return issues


def check_ending_coverage(script: str, shots: list) -> list:
    """分镜是不是拍到剧本结尾了。

    常见崩法：剧本四场戏，分镜拍到第三场就用完镜头数，高潮整段没拍，
    前 50 秒全在铺垫，最后什么都没收——这一集等于白拍。

    做法：把剧本结尾切三字词，看有没有一个落在最后两镜里。
    虚词会误命中，但误命中只是漏报，比反过来误报「没拍完」好。
    """
    if not shots or not script:
        return []
    tail = re.sub(r"[\s，。！？、；：「」『』（）]", "", script)[-40:]
    last = "".join(
        (s.get("action") or "") + (s.get("first_frame") or "") for s in shots[-2:]
    )
    grams = {tail[i:i + 3] for i in range(max(0, len(tail) - 2))}
    if not any(g in last for g in grams):
        return [{
            "level": "警告", "shot": "剧本", "type": "分镜可能没拍完",
            "detail": f"剧本结尾（「{tail[-16:]}」）在最后两镜里找不到对应内容。"
                      f"最后一镜现在停在「{(shots[-1].get('action') or '')[:20]}…」。"
                      f"确认是不是镜头数用完就提前收了——结尾的悬念没拍，这一集等于白拍",
        }]
    return []


def check_narration(shots: list) -> list:
    """旁白总量：一集 1 分钟，旁白超过 3 句就变成有声书了"""
    lines = [s for s in shots if (s.get("narration") or "").strip()]
    if len(lines) > 3:
        return [{
            "level": "提示", "shot": "剧本", "type": "旁白过多",
            "detail": f"这一集有 {len(lines)} 句旁白。1 分钟的单集旁白通常不超过 3 句，"
                      f"再多就不是短剧是有声书了。能拍出来的就用画面说",
        }]
    return []


FACE_ABSTRACT = (
    "苦笑", "自嘲", "得意", "不甘", "冷笑", "笑意", "微笑", "笑容",
    "复杂", "隐忍", "悲凉", "凄凉", "无奈", "嘲讽", "讥讽", "黯然", "苦涩",
)
# 只认「具体哪块肌肉怎么动」。写「嘴角」但不说它往哪动，等于没写——
# 「嘴角自嘲苦笑」和「嘴角一侧下拉、另一侧勉力上提」在模型眼里是两回事。
FACE_MOVE = (
    "下拉", "下压", "上扬", "压低", "收紧", "绷紧", "拉平", "抿",
    "皱", "眯", "睁大", "抽动", "颤抖", "咬紧", "松开", "牵动", "撇",
)


def check_face(shots: list) -> list:
    """表情词写成情绪名，没有落到肌肉动作。

    首帧写「嘴角自嘲苦笑」「暗藏不甘」，生成出来往往是「友好的微笑」——
    模型把情绪限定词吞掉了，只认「嘴角上扬」。
    稳的写法是翻译成肌肉：哪块动、往哪个方向动、眼睛跟不跟着笑。
    """
    issues = []
    for s in shots:
        t = s.get("first_frame") or ""
        hit = [w for w in FACE_ABSTRACT if w in t]
        if not hit:
            continue
        if any(w in t for w in FACE_MOVE):
            continue
        issues.append({
            "level": "提示", "shot": s.get("no", "?"), "type": "表情写成情绪名",
            "detail": f"首帧里只写了「{hit[0]}」，没有写脸上哪块在动。"
                      f"模型遇到这类词会按最常见的「嘴角上扬」去画——"
                      f"自嘲变友好、不甘变得意、隐忍变高兴。"
                      f"改成肌肉动作：苦笑=嘴角一侧下拉、眉头内侧上提、眼神下垂不看人；"
                      f"不甘=下颌咬紧、咬肌凸起、目光钉住不动",
        })
    return issues


def check_total_duration(shots: list) -> list:
    """总时长：一集 1 分钟，8~12 镜 / 45~65 秒"""
    total = sum(jimeng_duration(s.get("duration")) for s in shots)
    if not shots:
        return []
    issues = []
    if len(shots) > 12:
        # 加「反应镜头」「视线落点镜头」之后，模型容易把补镜头当成额外额度，
        # 一集撑到 16 镜 100 秒。预算是固定的，补了就要从别处省。
        issues.append({
            "level": "严重", "shot": "剧本", "type": "镜头超量",
            "detail": f"共 {len(shots)} 镜，一集的硬上限是 12 镜。补的反应镜头和落点镜头"
                      f"要占用同一份预算，不是额外加——把两个相近的动作合并成一镜，"
                      f"或者删掉信息重复的那镜补回来",
        })
    if total < 40:
        issues.append({
            "level": "提示", "shot": "剧本", "type": "总时长偏短",
            "detail": f"共 {len(shots)} 镜 / {total} 秒，不到 1 分钟。"
                      f"看看是不是漏了反应镜头，或者某段冲突压得太狠",
        })
    if total > 65:
        # 不只是报错，直接算出「砍哪一镜就够」。
        # 台词 18 字以内的 10 秒镜压回 5 秒也说得完，是最安全的砍法。
        over = total - 65
        cut = []
        for i, s in enumerate(shots, 1):
            if over <= 0:
                break
            if jimeng_duration(s.get("duration")) != 10:
                continue
            if len((s.get("line") or "").strip()) <= 18:
                cut.append(f"镜头{cn_num(i)}")
                over -= 5
        tip = (f"最快的改法：把 {'、'.join(cut)} 从 10 秒压回 5 秒——台词字数装得下，"
               f"画面只少半口气。" if cut else "没有能直接降级的 10 秒镜，只能合并两个动作相近的镜。")
        issues.append({
            "level": "严重", "shot": "剧本", "type": "总时长超长",
            "detail": f"共 {len(shots)} 镜 / {total} 秒，超过一集的 65 秒上限。{tip}"
                      f"压时长优先，别砍结尾那个钩子",
        })
    return issues


def check_script(script: str) -> list:
    """代码级校验改编剧本，防止模型「嘴上说删了、实际没删」"""
    issues = []
    hit = [w for w in DAILY_ACTION_WORDS if w in script]
    if hit:
        issues.append({
            "level": "警告", "shot": "剧本", "type": "日常动作未删净",
            "detail": f"改编剧本里还留着 {hit}。说明删减没执行到位，"
                      f"建议手动删掉——这些动作不推进剧情，会拖慢节奏",
        })
    scenes_cnt = len(re.findall(r"【场景", script))
    if scenes_cnt > 8:
        issues.append({
            "level": "提示", "shot": "剧本", "type": "场景过多",
            "detail": f"改编后仍有 {scenes_cnt} 个场景，短剧单集通常 3~6 个场景，"
                      f"考虑合并地点相近的场景",
        })
    return issues


def validate(characters: list, scenes: list, shots: list) -> dict:
    char_map = {c["id"]: c for c in characters}
    scene_ids = {s["id"] for s in scenes}
    issues = []

    for shot in shots:
        no = shot.get("no", "?")
        cid = shot.get("char_id", "")
        sid = shot.get("scene", "")
        prompt = shot.get("prompt", "")
        line = shot.get("line", "") or ""
        dur = shot.get("duration", 0)

        # ① 引用完整性：角色 id 必须是库里真实存在的
        if cid and cid not in char_map:
            issues.append({
                "level": "严重", "shot": no, "type": "角色引用错误",
                "detail": f"引用了不存在的 {cid}，库里只有 {list(char_map)}",
            })

        # ② 引用完整性：场景 id 必须存在
        if sid and sid not in scene_ids:
            issues.append({
                "level": "严重", "shot": no, "type": "场景引用错误",
                "detail": f"引用了不存在的场景 {sid}，库里只有 {sorted(scene_ids)}",
            })

        # ③ 台词时长：字数必须能在时长内说完
        if line:
            n = len(re.sub(r"[，。！？、…—\s\"'（）]", "", line))
            capacity = dur * CHARS_PER_SEC * LINE_CAPACITY_RATIO
            if n > capacity:
                need = round(n / (CHARS_PER_SEC * LINE_CAPACITY_RATIO), 1)
                issues.append({
                    "level": "严重", "shot": no, "type": "台词超时",
                    "detail": f"台词 {n} 字，{dur}s 最多容纳 {capacity:.0f} 字，"
                              f"需延长到约 {need}s 或删减台词",
                })

        # ④ 时长档位：即梦只有 5s / 10s，写别的数在界面上选不到
        try:
            dur_n = float(dur)
        except (TypeError, ValueError):
            dur_n = None
        if dur_n is not None and dur_n not in (5, 10):
            near = 5 if dur_n <= 5 else 10
            issues.append({
                "level": "警告", "shot": no, "type": "时长档位不存在",
                "detail": f"写了 {dur}s，但即梦只有 5s / 10s 两档，"
                          f"实际只能选 {near}s。要么改档，要么按动作节拍拆镜",
            })

        # ⑤ 时长写进了提示词：文案决定不了时长，只会被当成画面内容
        for key, label in (("first_frame", "首帧图"), ("prompt", "视频")):
            txt = shot.get(key) or ""
            if re.search(r"时长\s*\d|[\d.]+\s*秒|\d+\s*s\b", txt):
                issues.append({
                    "level": "警告", "shot": no, "type": f"{label}提示词含时长",
                    "detail": f"{key} 里出现了时长数字，删掉。时长由平台档位和"
                              f"动作节拍决定，写进文案只会被当成要画的内容",
                })
                break

        # ⑥ 外貌污染：prompt 里混入了外貌描述词（会与参考图打架）
        hit = [w for w in APPEARANCE_WORDS if w in prompt]
        if hit:
            issues.append({
                "level": "警告", "shot": no, "type": "提示词含外貌描述",
                "detail": f"prompt 里出现了 {hit}，外貌应由参考图锁定，"
                          f"重复描述可能导致与参考图不一致，建议删掉",
            })

        # ⑦ 首帧图里混了剪辑手法：图片生成画不出叠化/闪回，只会画错
        ff = shot.get("first_frame", "") or ""
        hit_e = [w for w in EDIT_WORDS if w in ff]
        if hit_e:
            issues.append({
                "level": "严重", "shot": no, "type": "首帧含剪辑手法",
                "detail": f"首帧提示词里出现 {hit_e}，这是一张静止图片，"
                          f"即梦会把它理解成要画的内容，直接画出错误画面。"
                          f"把回忆/闪回拆成单独一镜，首帧只写当下表情",
            })

        # ⑧ cast 里编出来的人：模型偶尔会写一个不存在的 id，
        # 导出到即梦时会变成「要挂一个查无此人的主体」，直接卡住
        for x in shot.get("cast") or []:
            if x and x not in char_map:
                issues.append({
                    "level": "严重", "shot": no, "type": "cast 引用错误",
                    "detail": f"cast 里写了不存在的 {x}，角色库里只有 {list(char_map)}。"
                              f"导出即梦包时会挂空主体，改成真实 id",
                })

    return {"issues": issues, "total_shots": len(shots)}


def audit(novel: str, characters: list, scenes: list, shots: list,
          adapted: dict = None, mood: str = "") -> dict:
    """只做校验，不生成。适合「我手上已经有分镜，只想让人检查一遍」。

    跑的是全套规则：引用完整性、台词容量、时长档位、钩子丢失、结尾覆盖、
    空间锚点、反应镜头、姿态、表情写法、基调冲突、旁白串场、总时长。

    novel:    小说原文。姿态核对和钩子核对要拿它当基准，因为改编可能压掉原文动作。
    adapted:  成品剧本（可选）。传了才会检查结尾覆盖和剧本格式。
    mood:     全片基调（可选）。传了才会检查基调冲突。

    返回值与 render()["report"] 完全一致。
    """
    report = validate(characters, scenes, shots)
    extra = []
    if adapted:
        script = adapted.get("script", "") or ""
        extra += check_script(script)
        extra += check_hooks(novel, script)
    extra += check_posture(novel, characters, shots)
    extra += check_reaction(characters, shots)
    extra += check_tone(shots, mood)
    extra += check_anchor(shots, scenes)
    extra += check_face(shots)
    extra += check_duplicate_scene(scenes)
    extra += check_narration(shots)
    extra += check_total_duration(shots)
    if adapted:
        extra += check_ending_coverage(adapted.get("script", "") or "", shots)

    if extra:
        # 严重问题排前面，打开报告第一眼看到的就是最该改的
        order = {"严重": 0, "警告": 1, "提示": 2}
        report["issues"] = sorted(
            extra + report["issues"],
            key=lambda x: order.get(x.get("level"), 9),
        )
    report["mood"] = mood
    return report


# ---------------- 第 4 步：导出「即梦操作单」----------------
# 分镜 JSON 是给程序看的；人拿着它去即梦，会卡在「一镜四块文本该粘哪几块」
# 和「时长只有 5s / 10s 两档」上，所以这里重排成照着做就行的操作单。
# 实拍结论：图生视频三段一起粘最稳（红线是不改词），三视图可直接当主体参考。

THREE_VIEW_CONSTRAINT = "同一角色，三视图展示，正面、侧面、背面，纯色浅灰背景，全身像，细节一致"


# 主体描述里不该出现发型、发色、服装：造型由参考图锁定，
# 写进描述等于把某一套衣服焊死在整部剧里，换装就改不动了。
_LOOK_SEG_WORDS = (
    "发", "髻", "鬓", "刘海", "衣", "裙", "袍", "衫", "装", "袖",
    "鞋", "靴", "冠", "帽", "簪", "钗", "披风", "甲胄",
)


def scrub_subject_desc(desc: str) -> str:
    """把主体描述里混进来的发型 / 发色 / 服装片段摘掉。

    模型哪怕被明确要求，还是爱写「玄色劲装」。这段文字要粘进即梦的主体描述框，
    一旦写死造型，后面换衣服就锁死了。
    按逗号切段、整段命中才删，避免把句子剪碎；全删光就原样返回。
    """
    desc = (desc or "").strip()
    if not desc:
        return ""
    keep = []
    for seg in re.split(r"[，,、；;]", desc):
        seg = seg.strip()
        if not seg:
            continue
        probe = seg
        if "发" in probe:
            # 「散发冷冽气质」说的是气质，不是头发
            probe = probe.replace("散发", "")
        if any(w in probe for w in _LOOK_SEG_WORDS):
            continue
        keep.append(seg)
    return "，".join(keep) or desc


def subject_info(char: dict) -> dict:
    """角色卡 → 即梦「设置主体」要填的三项：名称 / 类型 / 描述。

    长相由参考图锁定，描述只写身份、年龄、体型、气质。
    多写一排发型发色服装，等于把造型焊死在整部剧里，还容易被顺手粘进提示词。
    老数据没有 subject_* 字段时只补名称和类型，描述留空（靠参考图也能跑）。
    """
    name = (char.get("name") or "").strip()
    kind = (char.get("subject_type") or "角色").strip() or "角色"
    sname = (char.get("subject_name") or name).strip() or name
    desc = scrub_subject_desc(char.get("subject_desc"))
    # 即梦「名称」框上限 20 字，超了直接截断，免得粘进去发现填不下
    return {"name": sname[:20], "type": kind, "desc": desc}


def three_view_prompt(char: dict) -> str:
    """三视图提示词，保证第一个词是人物姓名。

    生成记录里全是同一段描述，不带名字就分不清谁是谁；
    参考图按「角色名_三视图.png」上传，提示词和文件名对得上才不会传错。
    这里做代码兜底，不靠模型自觉。
    """
    name = (char.get("name") or "").strip()
    p = (char.get("prompt_3view") or "").strip()
    # 模型爱加的前缀标签，留着会挡在名字前面
    p = re.sub(r"^(?:三视图)?提示词\s*[:：]\s*", "", p)
    p = re.sub(r"^角色\s*[:：]\s*", "", p)
    p = p.lstrip("，,、 ")
    if not p:
        # 没有任何提示词时，用主体描述兜一个底（只有描述、没有三视图时也不至于空着）
        body = subject_info(char)["desc"]
        p = f"{body}，{THREE_VIEW_CONSTRAINT}" if body else THREE_VIEW_CONSTRAINT
    if not name or p.startswith(name):
        return p
    return f"{name}，{p}"


def enrich_character(char: dict) -> dict:
    """补全角色卡：三视图提示词带姓名 + 主体三项字段。

    新生成的角色本来就有这些字段；老项目没有，读的时候现补，
    保证网页、接口、即梦包拿到的是同一份数据。
    """
    info = subject_info(char)
    out = dict(char)
    out["prompt_3view"] = three_view_prompt(char)
    out["subject_name"] = info["name"]
    out["subject_type"] = info["type"]
    out["subject_desc"] = info["desc"]
    return out


def cn_num(n: int) -> str:
    """1 → 一，12 → 十二。

    操作单里一律用「镜头三」「场景一」，不用 SC03 / SCENE_01：
    编号是给代码做关联的，人拿着念、拿着对图只会多一层翻译。
    """
    if n <= 0:
        return str(n)
    if n < 10:
        return "零一二三四五六七八九"[n]
    if n == 10:
        return "十"
    if n < 20:
        return "十" + "零一二三四五六七八九"[n % 10]
    if n < 100:
        tens, ones = divmod(n, 10)
        return "零一二三四五六七八九"[tens] + "十" + ("零一二三四五六七八九"[ones] if ones else "")
    return str(n)


def scene_prompt(scene: dict, style: str = DEFAULT_STYLE) -> str:
    """场景空镜提示词：不带人物，用来当背景板"""
    # desc 结尾常带句号，直接拼会出「昏暗。，空镜」这种双标点
    desc = (scene.get("desc") or "").strip().rstrip("。，、；;,. ")
    name = scene.get("name", "").strip().rstrip("。，、；;,. ")
    return f"{name}，{desc}，空镜，画面中无人物，竖屏构图，{style}"


def jimeng_duration(d) -> int:
    """即梦只有 5s / 10s 两档，把分镜时长映射过去（宁长勿短，后期裁）"""
    try:
        d = float(d)
    except (TypeError, ValueError):
        return 5
    return 5 if d <= 5 else 10


# 「望着林晚」「看向沈砚」这类写法里，人名只是被注视的对象，
# 人未必在画面里。把它当成同框角色去传参考图，会让即梦凭空多画一个人。
GAZE_VERBS = ("望着", "望向", "看向", "看着", "对着", "凝视", "注视", "盯着", "朝向")


def _only_gazed_at(text: str, name: str) -> bool:
    """名字在文中出现，但每次出现都是「望着XX」这种格式 → 说明人不在画面里"""
    i = text.find(name)
    if i < 0:
        return False
    seen = False
    while i >= 0:
        seen = True
        if not text[max(0, i - 2):i].endswith(GAZE_VERBS):
            return False  # 有一处不是「被望着」，那就是真在场
        i = text.find(name, i + len(name))
    return seen


def shot_cast(shot: dict, characters: list) -> list:
    """找出这一镜画面里实际出现了哪些角色。

    char_id 只记一个主角色，但「父亲把退婚书递给跪着的儿子」画面上是两个人，
    只传一张参考图，另一个就会被模型自由发挥。
    优先用分镜给的 cast，文字匹配只作兜底（老数据没有 cast 字段时）。
    """
    want = [x for x in (shot.get("cast") or []) if x]
    if want:
        got = [c for c in characters if c.get("id") in want]
        if got:
            return got

    text = f"{shot.get('first_frame') or ''}{shot.get('action') or ''}"
    found = [
        c for c in characters
        if c.get("name") and c["name"] in text
        and not _only_gazed_at(text, c["name"])
    ]
    if not found:
        cid = shot.get("char_id")
        found = [c for c in characters if c.get("id") == cid][:1]
    return found


def strip_duration(text: str) -> str:
    """删掉提示词里残留的「时长6秒」「6秒」尾巴。

    时长由平台档位和动作节拍决定，写进文案不会让视频变长，
    反而可能被模型当成要画的内容（画面里冒出「6秒」字样）。
    """
    if not text:
        return ""
    t = re.sub(r"[，,、；;\s]*时长\s*\d+(?:\.\d+)?\s*秒?", "", text)
    t = re.sub(r"[，,、；;\s]*\d+(?:\.\d+)?\s*秒", "", t)
    return t.strip(" ，,、；;")


def jimeng_pack(name: str, characters: list, scenes: list, shots: list,
                adapted: dict = None, report: dict = None,
                style: str = DEFAULT_STYLE) -> str:
    """生成一份可直接照着操作的即梦测试单（Markdown）"""
    lines = []
    add = lines.append

    scene_map = {s["id"]: s for s in scenes}

    # 正文用「镜头一」「场景一」，内部 id 只用来查表。
    # 文件名必须唯一，所以重名的场景补一个序号。
    name_count = {}
    for s in scenes:
        n = (s.get("name") or "").strip()
        name_count[n] = name_count.get(n, 0) + 1
    scene_file = {}
    for i, s in enumerate(scenes, 1):
        n = (s.get("name") or "").strip()
        if not n:
            base = f"场景{cn_num(i)}"
        elif name_count[n] > 1:
            base = f"场景{cn_num(i)}_{n}"
        else:
            base = n
        scene_file[s["id"]] = f"{base}_空镜.png"

    shot_label = {s.get("no"): f"镜头{cn_num(i)}" for i, s in enumerate(shots, 1)}

    # 分镜里查出来的问题，挂到对应镜头下面，生成图之前就能看见
    warn_by_shot = {}
    for it in (report or {}).get("issues", []):
        k = it.get("shot", "")
        if k:
            warn_by_shot.setdefault(k, []).append(it)

    add(f"# 即梦测试包 · {name}")
    add("")
    mood = ((adapted or {}).get("mood") or DEFAULT_MOOD).strip()
    ep = ((adapted or {}).get("title") or "").strip()
    if ep:
        add(f"**{ep}**")
        add("")
    add(f"全片基调：**{mood}**。这是整集的光线和节奏基准，"
        f"哪一镜生成出来比这个亮、比这个松，剪进去就会跳。")
    add("")
    add(f"{len(characters)} 个角色 · {len(scenes)} 个场景 · {len(shots)} 个镜头"
        f" · {sum(jimeng_duration(s.get('duration')) for s in shots)} 秒素材")
    add("")

    # ---- 开工前必读 ----
    add("## 开工前：三件事必须搞对，否则后面全废")
    add("")
    add("**① 顺序不能颠倒**：先把所有图生成完，再统一做视频。")
    add("图还没定就去做视频，角色一改，视频全部要重跑。")
    add("")
    add("**② 角色先做成「主体」，后面每镜直接选，不再描述长相。**")
    add("三视图里虽然有正、侧、背三个角度，但参考模式下它提取的是人物特征，")
    add("不会把三个小人一起画进画面。三个角度都喂进去，")
    add("侧脸、背身镜头反而更稳——这是额外的好处，别浪费。")
    add("")
    add("**③ 视频提示词里绝对不要写长相和衣服。**")
    add("首帧图已经定死了画面，视频提示词再写一遍外貌，等于要求它重画，")
    add("画面就会漂。视频提示词只写「怎么动、镜头怎么走」。")
    add("")

    # ---- 第 1 步 ----
    add("---")
    add("")
    add("## 第 1 步：建主体 + 生成三视图（这张三视图就是主体的参考图）")
    add("")
    add("即梦现在能「设置主体」：给个名字、传一张参考图、写一句描述，之后每镜直接")
    add("引用这个主体，不必每次重新描述长相。顺序是：**先出三视图 → 再用它建主体**。")
    add("")
    add("每个角色做三件事：")
    add("")
    add("1. **图片生成**：粘下面的三视图提示词，比例 **16:9 横版**，")
    add("   确认正、侧、背画的是同一个人再往下走。")
    add("2. **设置主体**：名称 / 类型 / 描述照下面填，参考主体上传刚生成的那张图。")
    add("3. **描述建议填一句**：留空只能靠图，遇到侧脸、背影、暗光容易松；")
    add("   但别把发型发色服装逐项罗列进去——那是参考图的活，重复描述反而会打架。")
    add("")
    add("| 要填的框 | 填什么 |")
    add("|---|---|")
    add("| 名称 | 角色名，20 字以内（下面给了现成的，直接抄） |")
    add("| 类型 | 角色 |")
    add("| 参考主体 | 刚生成的三视图 |")
    add("| 描述 | 一句话，见每个角色下面，可直接粘 |")
    add("")
    for i, c in enumerate(characters, 1):
        info = subject_info(c)
        add(f"### {c['name']}（{c.get('role', '')}）→ 存为 `{c['name']}_三视图.png`")
        add("")
        add(f"- 主体名称：`{info['name']}`")
        add(f"- 主体类型：`{info['type']}`")
        if info["desc"]:
            add(f"- 主体描述：`{info['desc']}`")
        else:
            add("- 主体描述：（选填，空着也能跑；想更稳就补一句年龄和气质）")
        add("")
        add("三视图提示词：")
        add("")
        add("```text")
        add(three_view_prompt(c))
        add("```")
        add("")

    # ---- 第 2 步 ----
    add("---")
    add("")
    add("## 第 2 步：场景空镜（图片生成，不带人物）")
    add("")
    add("比例 **9:16 竖版**。一张干净的空镜，后面每一镜的背景都靠它当参考图。")
    add("生成后按下面的文件名存好，第 3 步要按名字上传。")
    add("")
    for i, s in enumerate(scenes, 1):
        add(f"### 场景{cn_num(i)} · {s.get('name', '')} → 存为 `{scene_file[s['id']]}`")
        add("")
        add("```text")
        add(scene_prompt(s, style))
        add("```")
        add("")

    # ---- 第 3 步 ----
    add("---")
    add("")
    add("## 第 3 步：逐镜首帧图（图片生成 + 选主体 / 传场景图）")
    add("")
    add("每镜一张。**这一步决定成片一致性，最花时间但最不能省。**")
    add("")
    add("**每镜要挂两类参考，少一类就会漂：**")
    add("")
    add("| 参考 | 管什么 | 不挂的后果 |")
    add("|---|---|---|")
    add("| 角色主体 | 人长得对不对 | 每镜都是不同的人 |")
    add("| 场景空镜 | 背景是不是同一个地方 | 同一个房间，每镜布局都不一样 |")
    add("")
    add("主体直接选第 1 步建好的「沈九」这种名字；还没建主体的，按名字传三视图，")
    add("别按编号传——编号在界面上是看不见的。")
    add("**单角色镜头别多挂**：多张不同人的脸会互相投票，反而降低相似度。")
    add("")
    add("**两个参数必须调：**")
    add("")
    add("- **智能参考强度 68% 左右**。低于 65% 五官会漂，高于 73% 动作会发僵、"
        "嘴角动不了。（这个区间来自公开经验帖，多篇说法一致，但你自己测一镜确认更稳。）")
    add("- **多角色同框的镜头，把所有出场角色的主体都挂上。** 只挂主角色，"
        "另一个会被模型自由发挥。若这一镜要拍成「望向对方」的过肩镜头，把对方的主体也挂上；"
        "只拍一个人对着空气望，就别挂，否则会多画一个人。")
    add("")
    for shot in shots:
        no = shot.get("no", "?")
        sid = shot.get("scene", "")
        sname_show = scene_map.get(sid, {}).get("name", "")
        cast = shot_cast(shot, characters)

        # 主体是按名字引用的，不再用「图1、图2」：即梦里主体一选，
        # 图片顺序会变，编号一错就传错人。
        refs = [f"- 角色主体：`{c['name']}`" for c in cast]
        if sid:
            refs.append(f"- 场景参考：`{scene_file.get(sid, sname_show + '_空镜.png')}`")

        title = "+".join(c["name"] for c in cast) or "空镜"
        add(f"### {shot_label.get(no, no)} · {title} · {sname_show}")
        add("")
        add(f"`{shot.get('shot_type', '')}` / `{shot.get('move', '')}`")
        add("")
        # 单列一行画面内容：只有眼神的反应镜，光看提示词不知道在拍谁
        act = (shot.get("action") or "").strip()
        if act:
            add(f"> {act}")
            add("")
        if refs:
            lines.extend(refs)
        else:
            add("- 无参考（纯空镜）")
        add("")

        # 绑定语要说清谁是主体、场景是哪张，否则多图会被揉在一起；
        # 又要跟着景别走——特写里要求「放进场景」，等于要画全身。
        body = strip_duration(shot.get("first_frame") or shot.get("prompt") or "")
        # 只有特写才可能是局部细节镜；中景里的「指尖发白」是情绪细节，
        # 判成细节镜会让整镜变成「只参考配色」。
        is_close = "特写" in (shot.get("shot_type") or "")
        is_detail = is_close and any(
            k in body for k in ("手部", "指尖", "局部", "衣角", "鞋", "袖口", "裙摆"))

        if cast:
            who = "、".join(f"「{c['name']}」" for c in cast)
            if is_detail:
                bind = f"服装样式与配色参考主体{who}，画面内容以文字为准。"
            elif is_close:
                bind = f"参考主体{who}的五官与发型，保持是同一个人。"
            elif sid:
                bind = (f"将主体{who}放入场景参考图的场景中，"
                        f"保持人物长相、发型、服装与主体一致。")
            else:
                bind = f"参考主体{who}的长相、发型、服装，保持一致。"
        else:
            bind = ""

        for it in warn_by_shot.get(no, []):
            add(f"> ⚠️ **{it.get('type', '')}**：{it.get('detail', '')}")
            add("")
        add("```text")
        add(f"{bind}{body}" if bind else body)
        add("```")
        add("")

    # ---- 第 4 步 ----
    add("---")
    add("")
    add("## 第 4 步：图生视频（一镜一段）")
    add("")
    add("把上一步生成的图当首帧上传，然后把代码框里那几行**一起**粘进去。")
    add("")
    add("每一段各管一件事，少一段就缺一样东西：")
    add("")
    add("| 第几行 | 写的是什么 | 少了会怎样 |")
    add("|---|---|---|")
    add("| 第 1 行 | 运镜 + 动作节拍 | 画面不动，或者乱动 |")
    add("| 第 2 行 | 这一镜的画面内容 | 模型只按第一行推演，画面里的人和物会慢慢漂走 |")
    add("| 第 3 行 | 台词 | 人物不知道该开口，嘴闭着演完这一镜 |")
    add("")
    add("**真正的坑不是「粘几行」，是「改词」。** 第 2 行必须是这一镜原本的画面描述，")
    add("和首帧图是同一份，一个字都别改。写成「衣服半湿」而图上人已湿透，")
    add("模型就在两个版本之间摇摆——脸和雨湿的程度就是这么变的。")
    add("")
    add("**时长不是靠文案写的，是靠动作多少撑的。** 提示词里写「15 秒」不会让视频变长，")
    add("只会被模型当成要画的内容。真正决定长度的是：这一镜有几个动作节拍。")
    add("")
    add("即梦只有 **5 秒 / 10 秒** 两档，分镜已经按这个对齐好了：")
    add("")
    add("| 这一镜的动作 | 选 |")
    add("|---|---|")
    add("| 1 个动作/表情变化 | 5s |")
    add("| 2 个动作/表情变化 | 10s |")
    add("| 更多 | 说明这一镜装不下，回去拆成两镜 |")
    add("")
    for shot in shots:
        no = shot.get("no", "?")
        lbl = shot_label.get(no, no)
        d = jimeng_duration(shot.get("duration"))
        raw = shot.get("duration", "")
        tail = f"（分镜原写 {raw}s，选 {d}s 那段）" if str(raw) != str(d) else ""
        line = (shot.get("line") or "").strip()
        add(f"**{lbl}** · 首帧 `{lbl}.png` · 时长 **{d}s**{tail}")
        add("")
        add("```text")
        vprompt = strip_duration(shot.get("prompt") or "").strip()
        vact = strip_duration(shot.get("action") or "").strip()
        if vprompt:
            add(vprompt)
        # 第二行是画面锚定，和首帧图同一份描述；已写进 prompt 的不重复贴
        if vact and vact not in vprompt:
            add(vact)
        if line:
            add(f"台词：{line}")
        elif "唇部闭合" not in vprompt:
            # 无台词镜必须显式封嘴，否则模型会自己给人物加口型和配音
            add("唇部闭合，不说话")
        add("```")
        nar = (shot.get("narration") or "").strip()
        if nar:
            # 旁白是画外音，画面里没人说这句话，粘进提示词模型会去画一张嘴在动
            add(f"　旁白（画外音，后期配音，不进提示词）：{nar}")
        add("")

    # ---- 检查清单 ----
    add("---")
    add("")
    add("## 测完回来对这张表")
    add("")
    add("| 要看的 | 合格标准 |")
    add("|---|---|")
    add("| 角色一致性 | 同一个人在不同镜头里，五官/发型/服装没有漂移 |")
    add("| 首帧还原度 | 视频第一帧和上传的图基本一致，没有被重画 |")
    add("| 动作合理性 | 没有多手多脚、穿模、动作反向 |")
    add("| 台词 | 有台词的镜头，人物要真的开口；嘴不动或对不上，走「对口型」或后期配音 |")
    add("| 场景连续性 | 同一场景的几镜，背景布局是同一个地方 |")
    add("| 剪辑连贯 | 两镜剪在一起，视线对得上、反应接得住、光线没跳档 |")
    add("")
    add("**不同的崩法，要改的地方完全不同：**")
    add("")
    add("- 角色漂移 → 重做主体（三视图角度不全 / 描述太空 / 参考强度太低）")
    add("- 首帧被重画 → 查第 2 行有没有改词（必须和首帧图同一份描述）；没改还是漂，就调参考强度往上走一点")
    add("- 动作乱 → 改分镜的 action（一个镜头塞了多个动作）")
    add("- 场景跳 → 改分镜的场景分配（同场景没连续排）")
    add("- 前后不搭 → 三种病，对号入座：")
    add("  · 少了一个人的反应 → 补反应镜头（他看见了吗？没镜就等于没看见）")
    add("  · 同一个地方看着像两个地方 → 统一空间锚点（门在哪、人在里还是外）")
    add("  · 某一段突然变轻快 → 那一镜的光和表演跳出了全片基调，压回去")
    add("")

    # ---- 附：删了什么 ----
    if adapted:
        add("---")
        add("")
        add("## 附：这一版改编删了什么（怕删错伏笔就看这里）")
        add("")
        decisions = adapted.get("decisions") or []
        if decisions:
            add("| 原文 | 类型 | 处理 | 理由 |")
            add("|---|---|---|---|")
            for x in decisions:
                add(f"| {x.get('原文摘要', '')} | {x.get('类型', '')} "
                    f"| {x.get('处理', '')} | {x.get('理由', '')} |")
            add("")
        fores = adapted.get("foreshadows") or []
        if fores:
            add("**疑似伏笔（已保留，请确认不是误判）：**")
            add("")
            for f in fores:
                add(f"- {f}")
            add("")

    return "\n".join(lines)


# ---------------- 跨集角色库 / 场景库 ----------------
# 续写最怕模型把同一个人重新建一遍：新一集里老角色成了 CHAR_05，两集造型立刻不一样。
# 所以按名字合并：老角色原样保留 id 和描述，只补空字段；真正新出现的人才分配新 id。


def _next_id(prefix: str, items: list) -> str:
    used = {x.get("id") for x in items}
    n = 1
    while f"{prefix}_{n:02d}" in used:
        n += 1
    return f"{prefix}_{n:02d}"


def merge_characters(existing: list, new: list) -> list:
    out = [dict(c) for c in (existing or [])]
    by_name = {(c.get("name") or "").strip(): c for c in out if (c.get("name") or "").strip()}
    for c in new or []:
        name = (c.get("name") or "").strip()
        if not name:
            continue
        old = by_name.get(name)
        if old:
            # 老角色：只补空字段，绝不覆盖已有设定（覆盖 = 换脸）
            for k, v in c.items():
                if k in ("id", "name"):
                    continue
                if not old.get(k) and v:
                    old[k] = v
            continue
        c = dict(c)
        c["id"] = _next_id("CHAR", out)
        out.append(c)
        by_name[name] = c
    return out


def merge_scenes(existing: list, new: list) -> list:
    out = [dict(s) for s in (existing or [])]
    by_name = {(s.get("name") or "").strip(): s for s in out if (s.get("name") or "").strip()}
    for s in new or []:
        name = (s.get("name") or "").strip()
        if not name:
            continue
        old = by_name.get(name)
        if old:
            for k, v in s.items():
                if k in ("id", "name"):
                    continue
                if not old.get(k) and v:
                    old[k] = v
            continue
        s = dict(s)
        s["id"] = _next_id("SCENE", out)
        out.append(s)
        by_name[name] = s
    return out


def attach_new_scenes(scenes: list, shots: list, new_scenes: list) -> list:
    """把分镜临时补的场景卡并入场景库，并把镜头里的 id 改成库里真正的 id。

    同名地点一律并到老卡上——同一个房间有两张场景卡，
    镜头三和镜头十一剪在一起就是换了地方。
    """
    remap = {}
    by_name = {(s.get("name") or "").strip(): s for s in scenes if (s.get("name") or "").strip()}
    for ns in new_scenes or []:
        sid = ns.get("id")
        if not sid:
            continue
        name = (ns.get("name") or "").strip()
        old = by_name.get(name) if name else None
        if old:
            remap[sid] = old["id"]
            continue
        ns = dict(ns)
        if any(s.get("id") == sid for s in scenes):
            ns["id"] = _next_id("SCENE", scenes)
        scenes.append(ns)
        if name:
            by_name[name] = ns
        if ns["id"] != sid:
            remap[sid] = ns["id"]
    if remap:
        for sh in shots:
            if sh.get("scene") in remap:
                sh["scene"] = remap[sh["scene"]]
    return scenes


# ---------------- 一键全流程 ----------------

def run_pipeline(novel: str, adapt_first: bool = True,
                 style: str = DEFAULT_STYLE, prev: dict = None, episode: int = 1,
                 characters: list = None, scenes: list = None) -> dict:
    """完整跑一遍：写剧本 → 提取 → 分镜 → 校验。返回结构化结果。

    adapt_first: 是否先写一集成品剧本。默认 True。
                 产物是「1 分钟一集的成品剧本」+「删减决策清单」+「全片情绪基调」，
                 删除/压缩的每一条都带理由，方便核对有没有删错钩子。
    style:       画风，按短剧存。会同时写进角色卡的三视图提示词、场景空镜、
                 每镜首帧图三处，保证同一部剧画风统一。
    prev:        上一集（含 adapted 和 shots）。传了就是续写，会接住上一集结尾。
    episode:     第几集，1 开始。只影响提示词里的措辞。
    characters:  已有的角色库。续写时传进来，老角色原样保留，保证跨集不换脸。
    scenes:      已有的场景库。同上。
    """
    adapted = None
    mood = DEFAULT_MOOD
    if adapt_first:
        adapted = adapt(novel, prev=prev, episode=episode)
        source = adapted["script"]
        mood = adapted.get("mood") or DEFAULT_MOOD
    else:
        source = novel

    data = extract(source, style)
    # 合并必须在分镜之前：分镜只会引用传进去的 id，
    # 先合并再分镜，模型看到的就是整部剧唯一一套角色/场景编号。
    characters = merge_characters(characters or [], data.get("characters", []))
    scenes = merge_scenes(scenes or [], data.get("scenes", []))
    if not characters:
        raise ModelError("没提取到角色，换一段小说或稍后重试")

    sb = storyboard(source, characters, scenes, style, mood, prev=prev, episode=episode)
    shots = sb.get("shots", [])
    if not shots:
        raise ModelError("没生成分镜")

    # 分镜可能为回忆/新地点补了场景卡，合并进场景库并把引用改对
    scenes = attach_new_scenes(scenes, shots, sb.get("new_scenes") or [])

    report = audit(novel, characters, scenes, shots, adapted, mood)

    return {
        "adapted": adapted,
        "characters": characters,
        "scenes": scenes,
        "shots": shots,
        "report": report,
    }


# 对外统一叫 render：把一段小说渲染成一套能直接开拍的东西。
render = run_pipeline


def current_config() -> dict:
    """当前生效的接入配置（不回传 Key 本体，只报有没有配）"""
    return {
        "api_url": _CONFIG["api_url"],
        "model": _CONFIG["model"],
        "timeout": _CONFIG["timeout"],
        "use_proxy": _CONFIG["use_proxy"],
        "has_key": bool(_CONFIG["api_key"] or os.environ.get("DEEPSEEK_API_KEY")),
    }
