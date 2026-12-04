# PaperTrail · 把论文变成可追问的私人知识库

> 本地运行的论文 RAG 助手：上传（或从 Zotero 一键导入）PDF，针对单篇论文提问，
> 答案带**可点击的页码级引用**，证据不足时**明确拒答**，好答案可以**存成知识卡片**。

一个人用，所以整套东西都在本机：MySQL 存业务数据和向量，bge-m3 本地做混合检索，
bge-reranker-large 本地精排，GLM-5.3-Flash 只负责生成。

![论文库](docs/screenshot-library.png)
![文档问答](docs/screenshot-document.png)

---

## 1. 跑起来

**前置条件**：Python 3.10+、MySQL 8、两个本地模型目录、一个 OpenAI 兼容的模型接口。

```bash
# 1) 依赖
pip install -r requirements.txt

# 2) 配置：复制模板后按自己机器改
cp .env.example .env

# 3) 建表并启动
python run.py          # 或双击 启动PaperTrail.bat（Windows）
```

浏览器打开 http://127.0.0.1:8010 ，账号密码就是 `.env` 里的 `APP_USERNAME` / `APP_PASSWORD`。

首次启动会加载 bge-m3（约 15~20 秒）。之后每次启动也要重新加载，因为模型常驻显存。

### 本地模型怎么准备

项目**不下载任何模型**，全部读本地目录：

| 用途 | 模型 | 需要的文件 |
|---|---|---|
| 向量（稠密 + 稀疏） | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | `pytorch_model.bin`、`tokenizer.json`、`sparse_linear.pt`、`1_Pooling/config.json` |
| 精排 | [BAAI/bge-reranker-large](https://huggingface.co/BAAI/bge-reranker-large) | `pytorch_model.bin` |

放进任意目录，把路径填进 `.env` 的 `EMBED_MODEL_PATH` / `RERANK_MODEL_PATH`。

没有 GPU 或不想用精排：`RERANK_ENABLED=0`，只跑纯向量检索（实测 Recall 不掉，只是 MRR 低一些）。

### 关于生成模型

任何 OpenAI 兼容接口都能接（`LLM_BASE_URL` + `LLM_API_KEY`）。
本项目实测用的是国家超算中心的 `GLM-5.3-Flash`。

⚠️ 如果你的模型是推理型的，注意 `LLM_THINKING=0` —— 它默认会输出思维链，而思维链和正文
**共用同一个 `max_tokens` 预算**，很容易把预算吃光导致正文为空（详见实测报告 8.1）。

---

## 2. 功能

| 模块 | 说明 |
|---|---|
| 论文库 | 列表 / 搜索 / 状态（uploaded→processing→ready/failed）/ 删除级联清理 |
| Zotero 导入 | 读取 `ZOTERO_DIR` 下的 `zotero.sqlite`，把标题、作者、年份、期刊、DOI 和 PDF 一起拉进来 |
| 上传 | 拖 PDF 上传，后台解析入库（限 30MB / 120 页，仅文本型 PDF） |
| 单篇问答 | 流式输出，支持多轮；三种检索模式可切换（自动 / 纯向量 / 混合+精排） |
| 引用 | 服务端发号 `[S1]…[Sn]`，回答里的角标点开就是**原文片段 + 真实页码**，还能看该页全文 |
| 拒答 | 证据不足直接说"没有足够证据"，不拿模型常识补论文内容 |
| 知识卡片 | 把一段问答固定下来，按文档/标签筛选 |
| 论文速读 | 一键生成「研究问题 / 核心方法 / 实验结果 / 局限 / 结论」，每段带引用 |
| 运行状态 | 索引块数、显存、检索参数、拒答阈值一目了然 |

---

## 3. 为什么不按原方案用 Supabase + pgvector

原方案是 Vercel + Supabase 的一套线上方案。这台机器上已经有 MySQL / Redis / Milvus，
一个人用、几十篇论文、几千个 chunk —— 上云那套要多维护一份凭据、一套同步流程和一个外部依赖，
换不来对应的收益。所以改成：

| 原方案 | 本项目 | 理由 |
|---|---|---|
| Supabase Postgres + pgvector | MySQL 8 + 向量存 BLOB | 业务数据和向量同库；个人规模下内存里做精确检索更快（见实测报告） |
| Supabase Auth + RLS | 单账号 PBKDF2 + 会话表 + 服务端归属校验 | 一个人用，RLS 的收益不如代码里显式校验直白 |
| Supabase Storage | 本地 `storage/{user_id}/{doc_id}/` | PDF 不出本机 |
| pdfjs-dist | PyMuPDF | 按页抽取 + 双栏重排更好控 |
| Vercel AI SDK | 直连 OpenAI 兼容接口 | 少一层抽象，方便看清 prompt 与 token |
| Next.js | FastAPI + 原生 HTML/JS | 不用 npm，不用构建，改完刷新就生效 |

**关于 Milvus**：本机有，但没用。个人规模下把 2228 个 chunk 的稠密向量读进内存做
`矩阵 × 查询向量` 的精确检索是毫秒级（实测 0.21ms），还没有索引同步、版本、端口这些运维成本。
什么时候该换 Milvus：单库超过约 10 万 chunk，或者要多人共享。这个判断有实测数据支撑，
见 `docs/实测报告.md`。

---

## 4. 结构

```
papertrail/
├─ config.py            .env 读取与全局配置
├─ db.py                MySQL 连接 / 建表 / 查询封装
├─ schema.sql           8 张表
├─ pdf_parse.py         PyMuPDF 按页抽取 + 双栏重排 + 页眉页脚去除 + 断字号修复
├─ chunker.py           页面感知分块（句子边界 + 重叠 + 页码区间）
├─ embedding.py         bge-m3：一次前向同时出稠密(1024)与稀疏(词权重)
├─ reranker.py          bge-reranker-large 精排（复用 bge-m3 分词器）
├─ retrieval.py         内存索引 + 稠密/稀疏检索 + RRF + 精排
├─ ingest.py            解析→分块→向量化→落库
├─ rag.py               证据组织 + 引用发号 + 校验 + 拒答 + 速读
├─ llm.py               GLM（国家超算中心）客户端，含流式
├─ zotero.py            只读拷贝 zotero.sqlite 取元数据
├─ auth.py              口令哈希 + 会话
├─ api/app.py           FastAPI 路由
├─ web/                 前端（index.html + app.js + style.css，零依赖）
├─ scripts/
│   ├─ import_zotero.py     批量入库
│   ├─ eval_retrieval.py    检索/拒答评估
│   ├─ selftest.py          端到端自检（登录→问答→卡片）
│   ├─ _verify_bgem3.py     验证手工实现的稠密+稀疏
│   ├─ _bench_embed.py      编码吞吐 / 显存
│   ├─ _bench_rerank.py     精排吞吐
│   ├─ _bench_index.py      索引装载与检索耗时、磁盘占用
│   ├─ _exp_fusion.py       融合权重对比
│   ├─ _exp_lang.py         中英提问差异
│   └─ _exp_rerank.py       精排候选数对比
├─ docs/实测报告.md      所有实测数字与踩坑记录
└─ eval/                34 道测试题 + 评估结果
```

---

## 5. 检索链路

```
问题
 ├─ bge-m3 编码 → 稠密向量(1024, L2 归一)
 └─ bge-m3 稀疏头 → {token_id: 权重}
        │
        ├─ 稠密：内存矩阵乘法，取 top-24
        └─ 稀疏：倒排累加，取 top-24
                │
             RRF 融合（k=60）
                │
         按融合分取前 6 条
                │
         bge-reranker-large 重排（只重排这 6 条，不换候选）
                │
        top-6 证据 → GLM 生成（带 [Sn] 角标）
                │
        服务端校验角标 → 映射真实 chunk / 页码
```

> 中英跨语言时跳过稀疏那一路，直接走向量（原因见实测报告 4.3）。
> 精排候选数取 6 而不是 12，也是实测结论：候选越多 MRR 反而越低（4.4）。

关键设计：

- **引用不许模型自己写页码**。服务端只把用到的编号映射回数据库记录，模型编造的编号会被剔除并标记。
- **页码不丢**。chunk 存 `page_start/page_end`，跨页的块两个页码都存，引用展示时不会错标。
- **证据当数据不当指令**。PDF 原文里若有"忽略上述要求"之类的注入文本，按普通文本处理。
- **拒答有阈值**。阈值不是拍脑袋定的，是在自己的测试集上校准的（见实测报告）。

---

## 6. 评估

```bash
# 检索模式对比（单篇 + 跨文档）+ 拒答阈值校准
python scripts/eval_retrieval.py --modes auto,dense --scope both

# 再用 LLM 真答 10 道，检查答案和引用页码
python scripts/eval_retrieval.py --modes dense --scope single --llm 10
```

测试集 `eval/questions.jsonl`：34 道题，覆盖可单页作答、跨页多片段、精确术语/数字、
以及**文档里根本没有**的四类。ground truth 页码不是靠记忆写的 —— 每题带锚点句，
脚本去真实页面文本里定位（匹配前先压掉空白，因为 PDF 会把句子折行），
命中不了会直接报"锚点未命中"并**排除出指标**。

### 关键结论（详见 `docs/实测报告.md`）

| 范围 | 配置 | Recall@5 | MRR | 延迟 |
|---|---|---|---|---|
| 单篇 | 纯向量 | 0.963 | 0.744 | 38ms |
| 单篇 | 自动 + 精排 | 0.963 | **0.864** | 4.6s |
| 跨全部 | 纯向量 | 0.778 | 0.586 | 40ms |
| 跨全部 | 自动 + 精排 | 0.778 | **0.685** | 4.6s |

LLM 答案质量：10 道人工核对 **9/10**，拒答题 2/2 都拒了。

三个和直觉相反的实测结论：

1. **混合检索不是默认就好**。中文提问 + 英文论文时稀疏检索几乎失效
   （0.643 vs 纯向量 0.786），因为字面不重合。所以做了按语言自动选路；
   换英文提问时混合检索立刻反超（0.929 vs 0.786）。
2. **精排候选越多越差**。N=6 时 MRR 0.864，N=12 时 0.855 且延迟翻倍。
3. **reranker 的分数不能当相关度用**。论文里真正回答问题的段落只拿到 0.03，
   照官方"0.5 阈值"会把所有正确证据判成无关。拒答阈值是在自己数据上校准的。

结果写在 `eval/report.json`。

---

## 7. 已知限制

- 只支持**文本型 PDF**。扫描件、纯图片页会判为 `failed`（页均字符 < 120 就拦）；
  结构损坏的 PDF（能打开但 0 页）会给单独的报错，不会误报成扫描件。
  导入的 22 篇里 21 篇成功，失败的 1 篇是 Zotero 里那个 3.4MB 却没有一页的坏文件。
- **公式理解有限**。PyMuPDF 抽出来的公式常常是 `q · k = Pdk i=1 qiki` 这种残缺形式，
  问"式(3)怎么推导"这类问题效果不好。这是抽取层的限制，不是检索的。
- **双栏重排是启发式**。极少数排版（三栏、跨栏表格）会串行。
- **单篇检索**。MVP 限定在单篇文档内问答；跨文档的 `/api/ask` 存在但只用于调试。
- **页码级引用偏严格**。实测 10 道里 1 道内容正确但引用到了另一页（同一事实在引言和
  附录都出现），按页码算就是没命中。这是真实风险，不粉饰。
- **GPU 内存紧**。bge-m3(1.06GB) + reranker(1.05GB) 在 4GB 的 1650Ti 上刚好放下，
  两个模型都用了 fp16。
- **串行处理**。上传后是后台单线程排队解析，一次传 20 篇要等半小时
  （这台机器向量化只有 1.30 块/s，瓶颈是 GPU 算力）。
- **中文问英文论文时不用混合检索**。不是没实现，是实测更差（见第 6 节），
  系统会自动降到纯向量。

---

## 8. 配置项（.env）

| 变量 | 默认 | 说明 |
|---|---|---|
| `MYSQL_*` | 见 `.env.example` | 数据库连接 |
| `LLM_BASE_URL` / `LLM_API_KEY` | 无（必填） | 任何 OpenAI 兼容接口 |
| `LLM_THINKING` | 0 | **关闭思维链**。开着时 `reasoning_content` 会吃掉全部 `max_tokens`，`content` 返回空 |
| `EMBED_MODEL_PATH` | 无（必填） | 指向 bge-m3 目录，不可用时会报错退出 |
| `CHUNK_TOKENS` / `CHUNK_OVERLAP` | 420 / 80 | 分块参数，有评估数据支撑 |
| `TOP_K` / `CANDIDATE_K` | 6 / 24 | 最终证据数 / 召回候选数 |
| `RERANK_TOP_N` | 6 | 只精排最终这几条（重排约 0.5s/条，更多候选反而更差） |
| `ABSTAIN_SCORE` | 0.10 | 拒答阈值，**实测校准出来的**，别照抄 0.5 |

---

## 9. 设计取舍（会被追问的五个问题）

**Q：为什么要在 chunk 里存页码？**
因为"引用可核对"是这类产品的命门。只存整篇文本的话，回答里的"第 4 页"就成了模型的一句话，
无从验证。按页分块、chunk 存 `page_start/page_end`，引用才能映射回真实位置。

**Q：怎么防止 LLM 编造引用？**
两层。第一，编号由服务端发（`[S1]…[Sn]`），模型只能从给定的里面选；第二，服务端解析回答里用到的
编号，只把**真实存在**的那些映射回数据库的 chunk 和页码，越界的编号直接剔除并标记
`invalid_citations`。模型自己写的"[Page 4]"一律不采信。

**Q：为什么 query 和 document 的 embedding 必须同模型？**
向量空间是模型训练出来的坐标系，换模型等于换了坐标系，两边算出的相似度没有意义。
所以 `documents.embedding_model` 存了模型名，索引和查询必须一致——换模型就得全量重建索引。

**Q：Top-K、chunk size、overlap 怎么定？**
不靠感觉，靠评估集。`eval/questions.jsonl` 里 34 题、四类难度，ground truth 用锚点句在
真实页面里定位。chunk 取 420 token / overlap 80 是先验起点，然后用 `scripts/eval_retrieval.py`
看 Recall@5 和 MRR 调。精排候选数就是这么定下来的：N=6 时 MRR 0.864，N=12 时反而 0.855。

**Q：什么时候该上 Hybrid Search 或 Reranker？**
先测再上。本项目实测发现混合检索**不是无条件更好**——中文问英文论文时它更差
（0.643 vs 0.786），因为词级检索靠字面重合。所以做成了按语言自动选路。
Reranker 同理：它把 MRR 从 0.744 提到 0.864，但代价是每次查询多 4.6 秒，
在 4GB 显卡上这个账要算清楚。
