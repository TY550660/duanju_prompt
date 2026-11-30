# 短剧提示词模块

**一段小说 → 一集可以直接开拍的短剧素材。**

输出成品剧本、角色卡、场景卡、分镜表、首帧 / 视频双提示词和一致性报告，最后排成一份照着点就能用的即梦操作单。

它不生成图片和视频，也不判断画面好不好看。它做的是：**在你去抽卡之前，把能靠文本解决的问题先解决掉。**

```mermaid
flowchart LR
    A[小说原文] --> B[成品剧本<br/>60~65 秒]
    B --> C[角色卡 / 场景卡]
    C --> D[分镜表<br/>不超过 12 镜]
    D --> E[一致性校验<br/>纯代码，不花 token]
    E -. 改完再跑 .-> D
    E --> F[即梦操作单]
```

## 为什么需要它

AI 短剧的成本大头不是模型调用，是返工：即梦一镜 5 秒 70 积分，一集 12 镜，抽错三轮成本就翻倍。而返工通常不是模型不行，是提示词里没写清楚。

| 常见返工 | 根因 | 这里的处理 |
|---|---|---|
| 换脸、多一个人、衣服变色 | 每一镜都重新描述一遍长相 | 角色卡只留身份 / 年龄 / 体型 / 气质，造型交给参考图；提示词里禁止出现发型发色服装 |
| 门里门外、屋里屋外接不上 | 空间没有跨镜约束 | 场景卡写死空间锚点，分镜逐镜带锚点，校验器比对同一场景的相邻镜 |
| 该有反应的地方没有反应 | 只拍「谁在动」，不拍「谁在看」 | 揭示性动作之后强制补反应镜；望向某人必须给落点镜 |

## 输出长什么样

分镜表的一条：

```json
{
  "no": "SC03",
  "scene": "SCENE_01",
  "char_id": "CHAR_01",
  "cast": ["CHAR_01", "CHAR_02"],
  "shot_type": "近景",
  "move": "缓推",
  "action": "沈九抬眼，看清来人手里的药包，指尖停住",
  "line": "",
  "duration": 5,
  "first_frame": "近景，平视，50mm，雨夜药铺前堂，沈九抬眼望向门口，油灯自左侧打光，压抑克制",
  "prompt": "缓推，镜头缓缓靠近沈九，她抬眼后指尖停在药包上"
}
```

导出成操作单后，是这样一段可以直接粘的文本：

```text
缓推，镜头缓缓靠近沈九，她抬眼后指尖停在药包上
近景，平视，50mm，雨夜药铺前堂，沈九抬眼望向门口，油灯自左侧打光，压抑克制
唇部闭合，不说话
```

第一行管运镜，第二行锚定画面，第三行管台词。**三段一起粘，别改词。**

## 快速开始

三种接入方式能力一样，选一种即可。

### A. 拷进项目（零依赖）

把 `duanju/` 整个目录拷进你的项目，不需要 `pip install` —— 核心模块只用 Python 标准库。

```python
from duanju import configure, render

configure(api_key="sk-xxx")          # 也可以设环境变量 DEEPSEEK_API_KEY
r = render("雪连着下了两天，城南当铺的门板只开了半扇……")

print(r["adapted"]["script"])        # 成品剧本
for s in r["shots"]:
    print(s["no"], s["first_frame"])  # 首帧图提示词
    print(s["prompt"])                # 图生视频提示词
print(r["report"]["issues"])         # 校验报告
```

完整示例见 `examples/local_run.py`，它会跑一遍样例小说并把产物写到 `./out/`。

### B. HTTP 服务

```bash
pip install -r requirements.txt
set DEEPSEEK_API_KEY=sk-xxx        # Windows
export DEEPSEEK_API_KEY=sk-xxx     # macOS / Linux
python server.py
```

```bash
curl -X POST http://127.0.0.1:8000/v1/render/async \
  -H "Content-Type: application/json" \
  -d '{"novel":"雪连着下了两天，城南当铺的门板只开了半扇……"}'
```

返回 `task_id`，再轮询 `GET /v1/tasks/{id}`。接口清单与字段契约见 [docs/接口.md](docs/接口.md)。

### C. Docker

```bash
cp .env.example .env      # 填 DEEPSEEK_API_KEY，公网部署再加 MODULE_TOKEN
docker compose up -d
curl http://127.0.0.1:8000/v1/health
```

## 目录结构

```
.
├── duanju/                 智能体本体，纯 Python，零第三方依赖
│   ├── __init__.py         对外 API
│   ├── core.py             流水线、校验器、即梦物料拼装
│   └── prompts.py          全部提示词，改提示词只改这个文件
├── server.py               HTTP 接口层（可选）
├── examples/
│   ├── local_run.py        命令行跑一遍
│   ├── http_client.py      调 HTTP 接口（只用标准库）
│   └── sample_novel.txt    示例小说，能跑满一集
├── tests/
│   └── test_rules.py       校验规则的离线测试，不需要 Key
├── docs/
│   ├── 使用说明.md          安装、配置、调用、排错
│   ├── 接口.md              函数签名、HTTP 接口、字段契约、错误码
│   └── 设计说明.md          流水线约束、校验规则、边界与限制
├── requirements.txt        只有 HTTP 层需要
├── pyproject.toml
├── Dockerfile
└── docker-compose.yml
```

离线测试（不调模型，不需要 Key）：

```bash
python -m unittest discover -s tests
```

## 运行条件

- Python 3.9+，核心模块零第三方依赖
- 模型默认 DeepSeek `deepseek-chat`，`configure()` 可换成任何 OpenAI 兼容接口
- 单集调用 3 次模型，耗时 40~90 秒；成本在几分钱量级
- 模块不写磁盘，产物全在返回值里

## 它不做什么

| 不做 | 原因 |
|---|---|
| 不生成图片、视频 | 到提示词为止，出片是即梦的事 |
| 不做原创故事 | 只做改编，没有原文无从下手 |
| 不判断画面美学 | 只判断结构完整性，好不好看它不知道 |
| 不管用户、权限、计费 | 那是调用方系统的职责 |
| 不保证一次过 | 能挡住结构性问题，挡不住模型随机性 |

## 许可

MIT，见 [LICENSE](LICENSE)。
