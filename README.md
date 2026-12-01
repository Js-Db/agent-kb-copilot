# 云枢 · 知识库客服智能体

**多步推理的客服 Agent：查知识库 → 查订单 → 建工单，答不上来时主动转人工。**

片段级 Recall@1 **1.000** ｜ 测试 **54 passed** ｜ 20 并发 P95 **47.5ms** ｜ 已接 DeepSeek 实测

![四层架构](云枢-架构图.svg)

---

## 项目简介

**解决的问题**：企业客服的知识散在三个系统——产品文档在 Wiki、订单状态在后台、售后流程在工单系统。客服每通对话都要来回切换，新人上手慢、口径不统一，而重复性问题占了绝大多数。

**做了什么**：一个能自主决策的客服 Agent。它先判断问题类型，再调用对应工具（知识库检索 / 订单查询 / 工单创建），拿到结果后组织答案并标注引用；如果检索不到依据，它不会编，而是创建工单转人工，并在响应里标记 `grounded` 与 `needs_human`。

**适用场景**：企业 SaaS 的售后客服、内部 IT 服务台、需要「查系统 + 查文档」双线并行的业务问答。也可作为通用 Agent 骨架，替换 `app/tools/core.py` 里的工具即可接入其他业务系统。

---

## 技术栈

| 层次 | 技术 | 版本 | 用途 |
|---|---|---|---|
| 语言 | Python | 3.10+（实测 3.12.7） | — |
| Web 框架 | FastAPI | 0.115.9 | HTTP 接口、自动 OpenAPI 文档、请求校验 |
| ASGI 服务器 | Uvicorn | 0.55.0 | 进程入口，Docker 内同样用它启动 |
| 数据校验 | Pydantic / pydantic-settings | 2.14.4 / 2.16.3 | 请求响应模型、`.env` 配置加载 |
| 模型接入 | httpx + 原生 Function Calling | 0.27.0 | 直连 OpenAI 兼容协议，不依赖 SDK |
| 检索 | numpy（哈希 TF-IDF + 余弦） | 1.26.4 | 自研轻量向量库，可切 Chroma |
| 对话模型 | DeepSeek `deepseek-v4-flash` / 任意 OpenAI 兼容服务 | — | 生产用真模型，测试用内置 mock |
| 向量模型 | bge-m3（硅基流动）/ 哈希 TF-IDF | 1024 维 | 语义检索，可与其他服务商分开配置 |
| 测试 | pytest + pytest-asyncio | 8.4.2 / 1.5.0 | 54 个用例，四层覆盖 |
| 部署 | Docker / docker compose | — | 非 root 运行 + 健康检查 + 索引数据卷 |

> 运行时只有 6 个必装依赖，每一个都能说清用途——依赖越少，出问题排查面越窄。

---

## 项目亮点

### 1. 模型层抽象成协议：换模型，业务代码零改动

`app/llm/base.py` 定义 `LLMClient` 协议（`chat(messages, tools)` → 带 `tool_calls` 的响应），mock、OpenAI 兼容两个实现都满足它。

实证：把内置 mock 换成 DeepSeek 真模型时，**`app/agent/loop.py` 一行没动**——只改了 `.env` 里的 4 个变量。切换 embedding 模型同理（哈希 TF-IDF → bge-m3），检索层以上全部无感。

### 2. 检索质量靠评测数据驱动，不靠拍脑袋

同一套 16 题评测集上做的三次对比：

| 改动 | 片段级 Recall@1 | 关键动作 |
|---|---|---|
| 定长 320 字切块 + 纯向量 | ≈ 0.75 | 条款被拦腰切断，回答只答一半 |
| 改为按 Markdown 标题切块 | — | 一个条款完整落在一个片段里 |
| 再加 TF-IDF 加权 + 关键词覆盖 | **1.000** | 无关问题的分数被压到阈值以下 |

阈值也不是写死的：`scripts/calibrate.py` 用「16 条命中题 + 10 条无关题」算分数分布，取分界中点。换 bge-m3 后无关题最低分从 0.038 涨到 0.221，阈值随之从 0.16 抬到 **0.508**——**沿用旧值会让任何胡问都被判成「有依据」，而且不报错**。

### 3. Agent 的可靠性来自兜底设计，不是 prompt

三道硬约束写死在循环里，不依赖模型自觉：

| 兜底 | 实现 | 解决什么 |
|---|---|---|
| 步数上限 | `max_steps=5`，超限打 `__guard__` 标记并降级 | 模型反复调同一工具时不会卡死 |
| 工具异常回执 | 失败包装成 `ERROR: ...` 回灌模型，不抛 500 | 单个工具挂了，整轮对话还有其他路径 |
| 三条件转人工 | 已建工单 / 模型失败 / 检索无依据 | 把「不知道」显式建模成正常输出 |

### 4. 可验证：54 个测试 + 三个诊断脚本

- 测试分四层（单元 / 接口 / 编排 / 并发），出问题能立刻定位是分块错了、契约破了还是编排崩了；
- `scripts/doctor.py`：一条命令体检 chat 连通、工具调用支持、embedding 维度、索引一致性；
- `scripts/calibrate.py`：阈值标定；`scripts/eval_rag.py`：检索回归（Recall@1 / MRR）。
- 另有 `scripts/fake_openai_server.py`，断网或没额度时也能验证协议链路。

---

## 快速开始

### 环境要求

- Python 3.10+（实测 3.12.7）
- 可选：Docker 24+（如果走容器方案）
- **不需要任何 API Key**——默认 `LLM_PROVIDER=mock`，用内置确定性策略机 + 哈希向量跑通整条链路

### 安装与启动

```bash
git clone https://github.com/Js-Db/agent-kb-copilot.git
cd agent-kb-copilot

python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -e ".[test]"            # 或用 uv：uv sync（按 uv.lock 锁版本）

cp .env.example .env                # 默认 mock，无需填写
python -m scripts.ingest --rebuild  # 建索引：4 篇文档 → 12 个片段
uvicorn app.main:create_app --factory --port 8000
```

### 访问

| 入口 | 地址 | 说明 |
|---|---|---|
| 演示页 | http://127.0.0.1:8000/ui | 零构建的聊天界面，直接调 `/api/chat` |
| 接口文档 | http://127.0.0.1:8000/docs | FastAPI 自动生成，可直接试调 |
| 健康检查 | http://127.0.0.1:8000/health | 返回 provider / 向量后端 / 片段数 / 版本 |

### Docker 方式

```bash
cp .env.example .env
docker compose up -d --build
docker compose logs -f agent        # 看到「初始化完成：chunks=12」即就绪
```

### 接真实模型

改 `.env` 即可，代码零改动。chat 与 embedding 可分别接不同服务商（DeepSeek 没有 embedding 接口）：

```ini
LLM_PROVIDER=openai
OPENAI_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat

EMBED_PROVIDER=openai
EMBED_BASE_URL=https://api.siliconflow.cn/v1
EMBED_MODEL=BAAI/bge-m3
EMBED_DIM=1024
```

完整步骤（含体检、重建索引、阈值重标、回滚）见 [docs/05-切换真实模型.md](docs/05-切换真实模型.md)。

---

## 演示与测试

### 演示

启动后访问 `/ui`（真模型 + bge-m3 的实际效果）：

![演示：退款问答与引用溯源](docs/images/demo.png)

支持三类问题，分别对应三条链路：

| 提问示例 | Agent 行为 |
|---|---|
| 退款要扣手续费吗 | 检索知识库 → 带 `[1]` 编号引用作答 |
| 帮我查订单 SO202611001 的物流 | 调 `order_query` → 返回状态/运单/售后截止日 |
| 火星殖民地的报销流程 | 检索无命中 → 自动 `ticket_create` → `needs_human=true` |

页面会同时展示引用来源、工具调用链、步数与耗时——**把「思考过程」暴露给使用者，是这个项目区别于「套壳问答」的地方。**

### 测试

```bash
pytest -q                              # 54 passed
pytest tests/test_agent.py -v          # 编排层：多步 / 死循环截断 / 降级
pytest tests/test_openai_provider.py   # openai 链路（MockTransport，不联网）
```

| 层 | 覆盖内容 |
|---|---|
| 单元 | 分块边界与重叠、向量维度、工具参数校验 |
| 接口 | 状态码契约、空/超长输入 422、`grounded` 字段必有 |
| 编排 | 正常问答 2 步、无命中转工单 3 步、步数耗尽降级、模型故障兜底 |
| 并发 | 40 并发进程内压测，无状态串扰 |

```bash
python -m scripts.load_test --url http://127.0.0.1:8000 -n 200 -c 20
```

---

## 实测数据

| 指标 | 结果 | 口径 / 复现方式 |
|---|---|---|
| 检索召回（片段级 Recall@1） | **1.000**（16/16） | `python -m scripts.eval_rag` |
| 检索阈值 | 0.508（bge-m3）/ 0.16（hash） | `python -m scripts.calibrate` |
| 测试 | **54 passed** | `pytest -q` |
| 压测 | 200 请求 / 20 并发，成功率 100%，P95 47.5ms，202 req/s | `scripts/load_test.py` |
| 真模型端到端 | 2 步，约 4.5s（含上游推理） | DeepSeek `deepseek-v4-flash` |

> 压测使用的是 mock 模型，衡量的是**框架与服务层开销**，不包含模型延迟。接真模型后 P95 主要由上游决定，那时的优化方向是流式输出与超时控制。**口径说清楚比报个漂亮数字重要。**

---

## 关键取舍

| 决策 | 放弃了什么 | 为什么这么选 |
|---|---|---|
| 原生 Function Calling，不引 Agent 框架 | 框架带来的便利（重试、状态机、生态） | 控制流只有三个分支，自己写 60 行就能全透明；引入框架要理解几千行封装，收益不抵调试成本 |
| 按 Markdown 标题切块 | 对无标题文档（纯文本 / PDF）效果退化 | 客服知识天然按条款组织，定长切分会把一条规则切断 |
| 自研 numpy 向量库 | 亿级数据下的性能上限 | 千级片段暴力检索 <5ms，上 HNSW 是给自己加运维负担；已留 Chroma 适配 |
| 默认离线向量（哈希 TF-IDF） | 语义泛化能力（不懂同义词） | clone 下来不配 Key 就能跑、结果可复现能写单测；真语义向量是配置项，不是重写 |

---

## 踩坑记录

**① 定长切块把一条条款从中间切断**
「退款扣不扣手续费」时好时坏：好的时候答全，坏的时候只说到「7 天内全退」就停了。原因是 320 字硬切把「超过 7 天扣 10%」切到了下一个片段，Top-K 没召回。改为按标题切块 + 子块带所属小节标题后稳定。
→ **RAG 效果的大头在数据侧，换更大的模型救不了切块错误。**

**② IDF 统计没跟索引一起持久化**
本地调好的阈值，服务重启后同一句话分数对不上。原因是 TF-IDF 的 IDF 只存在内存里，重启后向量用旧权重、查询用默认权重。修法是把统计写进 `.index/embedder.json`，加载索引时一并恢复。
→ **任何影响打分的「训练态」，必须和索引同生共死。**

**③ 换了 embedding 但没重建索引——不报错，只是悄悄变差**
查询向量 1024 维、索引里还是 512 维，检索结果毫无意义，但日志一切正常。后来在索引 meta 里记录 `embedder/model/dim`，`load_index()` 时比对配置，不一致直接抛错并提示重建。
→ **静默错误比崩溃危险，能提前拦住的配置冲突不要留到线上。**

---

## 目录结构

```
agent-kb-copilot/
├── app/
│   ├── main.py            # 入口：create_app 工厂、路由、错误兜底、指标
│   ├── services.py        # 装配层：配置→向量器→向量库→工具→模型→Agent
│   ├── config.py          # 全部配置走环境变量，含 base_url 规范化
│   ├── agent/             # 编排层：loop.py（ReAct）· memory.py · prompts.py
│   ├── llm/               # 模型层：base.py（协议）· openai_compat.py · mock.py
│   ├── rag/               # 能力层：loader · chunker · embedder · store · retriever
│   ├── tools/             # 能力层：registry.py（校验+异常收敛）· core.py（3 个工具）
│   ├── static/index.html  # 演示页 /ui
│   └── data/              # kb/*.md（4 篇示例知识库）+ orders.json
├── tests/                 # 8 个文件 / 54 用例
├── scripts/               # ingest · doctor · calibrate · eval_rag · load_test · fake_openai_server
├── eval/                  # questions.json（16 题）· off_topic.json（10 题负样本）
├── docs/                  # 01 开发 · 02 接口 · 03 部署 · 04 迭代日志 · 05 切模型
└── Dockerfile  docker-compose.yml  .dockerignore  pyproject.toml  uv.lock
```

---

## 已知局限

1. **默认向量是哈希 TF-IDF，不是深度学习 embedding。** 只做字面匹配、不懂同义词；这是为「零配置可跑」保留的降级路径，切 bge-m3 只需改配置 + 重建索引。
2. **单机单进程。** 会话状态在进程内存，多实例需要引入 Redis。
3. **订单 / 工单是 mock 实现。** 接口按真实系统契约设计（查单返回状态与物流、建单返回单号），替换 `app/tools/core.py` 两个函数即可接入。
4. **评测集只有 16 + 10 条。** 足够做回归对比，不足以证明泛化能力；上生产需扩到数百条并覆盖多轮。

---

## 常见问题

**为什么不用 LangChain / LangGraph？**
控制流只有三个分支（有 tool_calls 就执行、没有就收工、超步数就降级），引框架要额外理解几千行封装，收益不抵调试成本。我更需要「每一层都能打断点」的可控性。若要做多 Agent 协作或复杂状态机，我会重新评估——不是框架不好，是这里用不上。

**TF-IDF 也算 RAG？**
算，但只是受限条件下的退路（开发机装不上重型依赖，还要保证 clone 下来零配置可跑）。重点是**评测集与架构没变**：切到 bge-m3 时，`app/agent/loop.py` 一行没动。

**怎么保证不瞎编？**
三道：检索阈值过滤（无依据直接丢）、响应里的 `grounded` 标记、三条件转人工。核心是**把「不知道」显式建模成一种正常输出**，而不是靠 prompt 叮嘱模型别编。

---

## License

MIT
