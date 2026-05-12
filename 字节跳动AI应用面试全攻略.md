# 字节跳动 AI 应用开发实习 — 面试全攻略

> 后天面试 | 快速导航：项目深讲 → 拷打 Q&A → 基础知识 → 算法刷题 → 小抄打印

---

# 第一篇：项目核心讲解（面试前 10 分钟的主战场）

## 1.1 开场 30 秒定位

> "我做的这个项目是一个**企业级自反思 RAG 知识库系统**。和普通 RAG 不同，它引入了混合检索 + Rerank 提升召回质量，再用 Agentic 闭环中的双裁判（相关性 + 幻觉）做自纠错——检索后先判断文档是否相关，不相关就重写搜索词，生成后检查幻觉，有幻觉先降温度重试、不行再重写。整个设计对标的是可靠性优先的生产环境，不是 demo。"

## 1.2 普通 RAG 的三大痛点（为什么要做）

1. **检索质量不可控** — 向量搜回来的东西不相关，但系统不感知，直接硬生成答案，产生幻觉
2. **没有自纠错能力** — 搜不到就搜不到了，不会换个角度再搜
3. **删除/更新文档困难** — 很多 demo 只做全量建库，不支持增量更新和真删除

## 1.3 核心架构：混合检索 + 7 节点 Agentic 状态机

```
用户提问
  │
  ▼
① Hybrid Retrieve ─── BM25关键词 + 向量语义 双路召回 (top 10)
  │                   RRF (Reciprocal Rank Fusion) 融合去重
  │
  ▼
② Rerank ─── Cross-Encoder 精排 (BGE-reranker-base), top 10 → top 3
  │
  ▼
③ Build Context ─── 拼接 chunks（带 source/score），8000 字符预算截断
  │
  ▼
④ Relevance Judge ─── LLM 输出 JSON {"decision":"yes/no","confidence":0.9}
  │                    Pydantic 校验 + fail-closed：解析失败 → 默认 no
  ├── yes → 继续
  └── no ──→ ⑤ Rewrite ──→ 回到 ①（最多 3 轮）
                │
                └── 提取核心意图，换关键词重搜
  ▼
⑥ Generate ─── 严格基于 context 生成答案 (temperature=0.3)
  │
  ▼
⑦ Hallucination Judge ─── JSON 检查答案是否编造了 context 以外内容
  │                        fail-closed：解析失败 → 默认 yes（拒答）
  ├── no → 返回答案
  └── yes → 策略1: 降 temperature=0.0 重生成 → 再查
                ├── 通过 → 返回
                └── 未通过 → 策略2: Rewrite → 回到 ①

最多 3 轮，超限 → 返回拒答话术
```

**口述**："检索层做了 BM25+向量双路召回 + Reranker 精排，保证进入裁判环节的文档质量。幻觉处理分两阶段——先降温度重试（快速、同一批文档），失败才走重写检索（慢、但换一批文档）。这是一个分级响应策略，不是一刀切。"

## 1.4 六大关键技术决策

### 决策 1：结构化裁判 + Fail-Closed（[agent.py:134-200](agent.py#L134-L200)）

**JSON 解析五层防御**：

| 层 | 操作 | 应对的问题 |
|---|---|---|
| 1 | 去掉 ` ```json ``` ` 包裹 | LLM 习惯用 markdown 代码块 |
| 2 | 找第一个 `{` 到最后一个 `}` | LLM 在 JSON 前加"好的，以下是结果：" |
| 3 | `json.loads()` 解析 | 正常情况 |
| 4 | 清理 `\r` `\n` 再试 | JSON 内换行被错误转义 |
| 5 | Pydantic 校验 + 兜底 | JSON 合法但字段值域不对 |

**Fail-closed 的不对称逻辑**：
- 相关性解析失败 → 默认 no（不放行，重搜）— 代价是 3-5 秒延迟
- 幻觉解析失败 → 默认 yes（拒答）— 代价远比放出幻觉答案小

### 决策 2：全增量知识库 + 真删除（[kb_incremental.py:74-104](kb_incremental.py#L74-L104)）

**真删除三步，顺序不能错**：
1. `docstore.get_ref_doc_info(doc_id)` → 拿到 node_ids
2. `vector_store.delete_nodes(node_ids)` → 先删向量
3. `docstore.delete_ref_doc(doc_id)` → 再删映射

如果先删 docstore → node_ids 拿不到 → 向量残留 → 幽灵检索 → 检索质量持续下降。

### 决策 3：热更新（[agent.py:212-220](agent.py#L212-L220)）

`reload_index()` — 用户通过 Web UI 上传文档后，直接从 `./storage` 重载索引，无需重启服务。

### 决策 4：上下文预算控制（[agent.py:224-263](agent.py#L224-L263)）

8000 字符预算，实时累计截断。每个 chunk 带 score + source，可解释可调试。

### 决策 5：混合检索 + Rerank 精排（[agent.py:219-245](agent.py#L219-L245)）

旧版纯向量检索存在问题：语义理解强但精确匹配弱（如产品型号、编号），且 top-3 直接截断可能漏掉好结果。

新版做了三件事：
1. **BM25 + 向量双路召回**（`QueryFusionRetriever`）：BM25 专攻关键词精确匹配，向量专攻语义匹配，两路各取 top-10，用 **RRF**（Reciprocal Rank Fusion）融合去重
2. **Cross-Encoder Reranker**（`BAAI/bge-reranker-base`）：对融合后的结果做精排，top-10 → top-3。Reranker 比向量检索的 Bi-Encoder 更精准，因为它对 query-document 对做联合编码
3. **top_k=10 → Rerank → 3**：这就是 coarse-to-fine 策略——粗筛用快方法大范围覆盖，精排用慢方法精准收敛

### 决策 6：幻觉分级响应——先降温度再重写（[agent.py:344-369](agent.py#L344-L369)）

旧版幻觉检测后直接重写搜索词重搜。但很多幻觉不是检索问题，而是生成时 temperature=0.3 引入的随机性。

新版分两阶段：
- **策略 1（快）**：用独立的 `llm_low_temp`（temperature=0.0）重新生成。同一批 context，几乎无额外延迟，能解决因随机性导致的措辞幻觉
- **策略 2（慢）**：降温重试仍被检测到幻觉 → 说明可能是 context 本身有问题 → 走重写检索路径

**关键细节**：不能用 `llm.predict(prompt, temperature=0.0)` 传参——LlamaIndex 的 `predict()` 会把 kwargs 传给 prompt 格式化而非 `chat()`。必须创建独立的低温 LLM 实例。

## 1.5 评测体系：用数据说话

### 实验设计

- 50 题评测集：40 可答（answerable）+ 10 不可答（unanswerable）
- 两阶段实验：旧版（纯向量检索）+ 新版（混合检索 + Rerank + 降温重试）
- 底层模型：deepseekV4pro + BAAI/bge-small-zh-v1.5

### 旧版实验（纯向量检索）

| 配置 | Answer Rate | Over-refusal | False Answer | Avg Time |
|---|---|---|---|---|
| Baseline tau=0.45 | **66%** | 20% | 10% | 6.88s |
| Agentic retries=3 | 56% | 32.5% | 10% | 30.46s |
| Agentic vs Baseline 最大优势 | +12pp (tau=0.55: 58% vs 46%) | — | — | — |

### 新版实验（混合检索 + Rerank + 降温重试）

| 配置 | Answer Rate | Over-refusal | False Answer | Avg Time |
|---|---|---|---|---|
| Baseline tau=0.0 | 74% | 12.5% | 20% | 13.40s |
| Baseline tau=0.98 | 40% | 52.5% | 10% | 7.45s |
| **Agentic retries=3** | **62%** | **25%** | 10% | 37.31s |

### 新旧对比核心发现

| 指标 | 旧版（纯向量） | 新版（混合+Rerank） | 变化 |
|---|---|---|---|
| Agentic vs Baseline 最大差距 | +12pp | **+22pp** | ⬆ 提升 83% |
| Agentic over_refusal | 32.5% | **25%** | ⬇ 少拒 7.5% 可答题 |
| Hallucination 检测率 | 6% (3次/50题) | **2%** (1次/50题) | ⬇ 降低 67% |
| Agentic 延迟 | ~30s | ~37s | ⬆ 增 7s (Rerank 推理开销) |
| Agentic avg rewrites | 0.94 | 0.70 | ⬇ 检索效率提升 |

### 三个核心发现

**发现 1：混合检索+Rerank 让 Agentic 优势翻倍。**
旧版 Agentic 比 Baseline 最多抢回 12pp，新版抢回 22pp。更好的 context → Rewrite 更有效 → 数字验证假设。

**发现 2：检索质量是幻觉控制的第一道防线。**
Hallucination 检测率从 6% 降到 2%。context 可靠 → 生成不容易编造 → 幻觉裁判几乎没活干。

**发现 3：延迟涨了，但换来了质量。**
Agentic +7s，换来 over_refusal 降 7.5pp、幻觉率降 67%。生产场景下这个 trade-off 是可接受的。

---

# 第二篇：项目深度拷打 15 问

> 面试官最关心的是"这代码是不是你自己写的"。以下问题及其回答，是你证明自己的主要武器。

---

### Q1: "你用了 LLM 当裁判来判断 LLM 生成的答案有没有幻觉——让犯人当法官，怎么保证裁判是对的？"

"这个问题我认真想过。LLM-as-judge 确实没有 100% 可靠性，但我做了几层缓解：

1. temperature=0.3，让输出更稳定；裁判和生成是独立 API 调用，不是同一个上下文
2. fail-closed 是最关键的安全网——裁判解析失败时系统宁可保守也不冒险
3. 结构化 JSON 约束让裁判必须给出 decision + confidence + reason，比自由文本更可靠
4. 诚实说，前沿做法是用更强模型当裁判、人工标注校准裁判准确率、最终上线用引用标注让用户自己判断"

---

### Q2: "50 道题、单文档——评测有统计意义吗？"

"不够做统计显著性检验。但价值不在于发论文，在于建立反馈闭环——40 可答 + 10 不可答题同时测正向召回和负向拒答。跑出来的 over-refusal=32.5% 告诉我幻觉裁判太严格了，这就是评测的指导价值。"

---

### Q3: "chunk_size=512, overlap=50 哪来的？做消融实验了吗？"

"512 匹配 BGE-small 的 max_length（512 tokens），中文约 350-400 字，一个段落大小。overlap=50（约 10%）防边界切断。诚实说没做消融实验，单文档场景下 chunk_size 不敏感。文档量大了必须做。"

---

### Q4: "30 秒延迟都花在哪？能优化吗？"

"延迟分解：LLM 裁判 ~40%，LLM 重写 ~25%，LLM 生成 ~20%，LLM 幻觉裁判 ~15%，向量检索 <1%。优化优先级：分级路由（80% 流量走 Baseline 7s 快通道）→ 裁判用小模型 → 并行化 → 缓存。核心不是让所有 query 变快，而是让大部分 query 走快通道。"

---

### Q5: "为什么用 BGE-small 而不是 BGE-large 或 text2vec？"

"中文优先（BGE 在 C-MTEB 榜单前列），small 本地部署快（100MB vs 1.3GB），512 维足够当前场景。Embedding 模型对系统的影响是根本性的——如果 embedding 不行，整套 Agentic 闭环的上限就被锁死了。"

---

### Q6: "为什么说是'企业级'？哪些做到了，哪些还差得远？"

"做到的：fail-closed 可靠性、真删除 + 增量更新可运维性、带 source/score 的可解释性。
差得远的：并发控制、可观测性（无 Prometheus/tracing）、安全（无输入校验/速率限制）、存储（JSON 文件不可扩展）、测试（零测试）。
最实至名归的是 fail-closed 和真删除——很多生产系统这两点都没做好。"

---

### Q7: "删除文档的步骤顺序为什么重要？反了会怎样？"

"正确顺序：拿 node_ids → 删向量 → 删映射。反了：先删映射则 node_ids 拿不到 → 向量残留 → 用户搜到向量但 docstore 找不到原文 → 幽灵检索。代码里还有兜底 `vs.delete(ref_doc_id=doc_id)` 但 SimpleVectorStore 不一定支持这个签名。"

---

### Q8: "Pydantic 校验失败后 fail-closed 是硬编码的——线上怎么动态调整？"

"当前硬编码 `default_decision="no"/"yes"`。线上方案：配置化（改环境变量不重启）、利用 confidence 字段做分级（>0.8 才信裁判、0.5-0.8 降级重试、<0.5 触发 fail-closed）、监控 over-refusal 告警并自动降级到 Baseline。"

---

### Q9: "文档里有矛盾信息怎么办——前面说成立于 2020，后面说 2021？"

"当前没有专门处理。实际表现取决于检索命中哪个 chunk。这暴露了设计盲区——假设文档内部一致。生产方案：prompt 里加指令'指出矛盾而非强行给答案'，幻觉裁判区分'文档确有矛盾'和'模型自己编的'，最终用句子级引用标注让用户自己看依据。"

---

### Q10: "max_retries=3 为什么不是 5 或 1？"

"1 次没自纠错效果。3 次给两次重写机会，大部分 query 2 轮内解决。5 次边际收益极低且延迟从 30s 涨到 50s+。更好的方案是自适应终止——重写后 query 和原始高度相似则提前终止，confidence 单调下降则立刻终止。"

---

### Q11: "Lost in the Middle 问题了解吗？你的系统怎么应对？"

"LLM 对上下文中间位置注意力低于开头和结尾。当前 `build_context()` 按分数从高到低拼接，chunk #2/#3 在中间可能被忽视。缓解：关键信息前置 + 末尾重复、减少 top_k、引入 rerank 精排只取最相关的 1-2 个 chunks。"

---

### Q12: "如果给大厂团队接手，你会在 README 写什么'请务必先改'？"

"三件事：加测试（当前零测试，改一行代码只能手动跑 eval）、存储层抽象（换 Milvus 要改代码）、建立 regression test suite（扩展评测集 + CI 自动化）。不做这三件事，项目只能停在 demo 阶段。"

---

### Q13: "temperature=0.3 在整个系统里都用同一个值——合理吗？"

"裁判用 0.3 是对的（要稳定性）。但生成也用 0.3 有争议——可能输出生硬、重试时生成一模一样的答案然后再次被幻觉裁判拒掉。生产环境应该分开实例化：裁判 0-0.2，生成 0.5-0.7。当前共用一个 LLM 实例是工程简化。"

---

### Q14: "从 1 个文档到 1000 个文档，哪些地方先崩？"

"崩溃顺序：SimpleVectorStore（JSON 文件 + 全量内存 + 线性扫描，几十万向量 OOM）→ context budget（top-3 不够覆盖多文档多 chunk）→ 增量更新（全量扫描太慢）→ 评测体系（50 题无法代表 1000 文档）。"

---

### Q15: "说一个你认为做得最好、最值得跟面试官讲的工程细节"

"五层 JSON 解析防御。不假设 LLM 会听话——prompt 写了'只输出 JSON'，但模型经常在 JSON 外裹 markdown、加解释文字、混入不可见字符。每层防御都对应一个真实 bug。这体现了对 LLM 不确定性的敬畏——不是赌模型正确，而是为每种错误准备退路。"

---

### Q16: "为什么用混合检索？BM25 和向量检索各自解决什么问题？"

"纯向量检索的盲区是精确匹配——比如文档里有一个产品型号'XJ-2024-A3'，用户问'XJ2024A3'，从语义角度两个字符串完全不同，向量距离很远。但 BM25 做 n-gram 关键词匹配就能命中。

反过来，BM25 的盲区是语义理解——用户问'公司的创始人'，文档里写的是'公司的创立者是张三'，'创始人'和'创立者'没有共同字符，BM25 直接失败。但向量模型知道它们语义相同。

所以两者互补：BM25 管精确，向量管语义。RRF 融合时对两者排名取倒数求和——无论哪个检索器排名高，都能在融合结果中体现。Reranker 最后做精排把关。"

---

### Q17: "为什么幻觉检测后先降 temperature 而不是直接重写？"

"因为幻觉的原因不是单一的。有两种情况：

1. **检索没问题，是生成时的随机性导致措辞越界**——比如 temperature=0.3 让模型选了一个不太常见但语义擦边的措辞，幻觉裁判认为它超出了 context。这种情况降 temperature 到 0.0 重新生成就够了，同一批 context，几乎零额外成本。

2. **检索有问题，context 本身诱导了幻觉**——比如 context 里信息模糊或有歧义。降 temperature 也没用，必须换一批文档，走重写检索。

先降 temperature 的逻辑是：**用最便宜的方案解决最可能的问题，失败了再用贵的方案。** 这个分级响应比一刀切重写节省 LLM 调用。"

---

### Q18: "为什么 llm_low_temp 是独立实例而不是传参？"

"我在开发时掉进了一个坑——最初用 `llm.predict(prompt, temperature=0.0)` 传参覆盖。但 LlamaIndex 的 `predict()` 把 `**kwargs` 传给 `prompt.format_messages()` 做模板变量替换，而不是传给 `chat()` 做 API 参数。所以 `temperature=0.0` 被静默丢弃了，实际调 API 还是用的实例初始化时的 0.3。

解决方案是创建独立的 `llm_low_temp = OpenAILike(temperature=0.0, ...)` 实例，调用 `.predict()` 时走它自己的 temperature。这个 bug 教会我一件事——框架封装越厚，越要关注参数传递的实际路径。"

---

# 第三篇：补充拷打（字节高频追问）

### Q: "两个 judge 的 prompt 是怎么设计的？"

"设计原则：角色明确 + 输出格式严格约束 + 歧义字段显式定义。幻觉裁判里明确写了 `decision='yes' 表示有幻觉`——不写这句 LLM 可能把 yes 理解成'没问题'，fail-closed 逻辑就全反了。"

### Q: "文档里有表格，SentenceSplitter 会怎么切？"

"SentenceSplitter 基于句子边界切割，不感知表格结构。表格大概率被切碎跨 chunk 分布。后果：用户问表格相关的问题，LLM 看到破碎数据可能编造。改进：用 `MarkdownNodeParser` 或 `Unstructured.io` 做结构感知切割。"

### Q: "整个系统最脆弱的一环是什么？"

"LLM 调用。LLM 服务故障 → 整个系统不可用（当前 `safe_predict()` 有 30s timeout + 1 次重试但扛不住长时间不可用）。JSON 解析连续失败 → 用户收到一连串拒答。向量库文件损坏 → 系统起不来。共同问题：错误能被兜底，但不能被观测。"

### Q: "Baseline Answer Rate 66% 比 Agentic 56% 高——Agentic 不是更高级吗？"

"这个要看跟哪个 Baseline 比。在 tau=0.45 时确实如此——Agentic 多了幻觉裁判，更严格，一些正确但不完美的答案被误判为幻觉被拒。

但更有意思的是 tau=0.55 的数据：Baseline AR 降到 46%，Agentic retries=3 反而达到 58%。为什么？因为高 tau 下 Baseline 靠一个 score 阈值粗暴拒答，把很多'语义相关但向量距离不够近'的可答题也拒了。Agentic 通过 relevance judge + rewrite 闭环，能用不同的搜索词把这些题'救回来'。

两个系统的定位不同：Baseline 追求覆盖，Agentic 追求在严格把关的前提下最大化覆盖。分级路由让它们互补。"

---

# 第四篇：缺陷检测项目（3 道可能追问）

**"你在项目里具体做了什么？"** → 负责数据集构建（清洗 + 标注）和模型微调（SFT），用 Qwen3-VL-8B + LlamaFactory + AutoDL。

**"为什么用 Qwen3-VL-8B？"** → 视觉理解比 2 代改进（小目标/低对比度场景），8B 为了边缘部署可行性。

**"LlamaFactory 用的什么微调方式？"** → LoRA，rank 16-64。8B 全量微调需要很大显存。评估方法：测试集对比微调前后准确率，关注过拟合。

**"怎么评估微调效果？"** → 标注的测试集上对比微调前后识别准确率。同时关注 train/test gap 判断是否过拟合。

---

# 第五篇：基础知识速问

## 5.1 RAG 基础

**Q: 向量检索的原理？为什么比关键词好？**
> 文本映射到高维语义空间中的点，余弦相似度找最近邻居。"毛孩子"和"宠物"关键词无关联但向量距离近。局限：精确匹配（型号编码）不如关键词检索 → 需要混合检索。

**Q: embedding 维度是什么意思？越高越好吗？**
> 每个文本被映射到的向量空间大小。BGE-small=512 维，BGE-large=1024 维。维度越高语义表达越丰富，但检索更慢、存储更大。是精度与效率的 trade-off。

**Q: 什么是 rerank？**
> 二阶段检索：第一阶段向量粗筛（top-100，快），第二阶段 Cross-Encoder 精排（top-3，慢但准）。解决向量检索语义匹配误差。

**Q: 混合检索是什么？**
> 向量检索（语义）+ BM25（关键词）同时搜，RRF（Reciprocal Rank Fusion）融合结果。适用于既需要语义理解又需要精确匹配的场景。

**Q: SFT 和 RLHF 的区别？**
> SFT 用标注 instruction-response 数据微调，教模型"怎么回答"。RLHF 用人类偏好训练奖励模型再用强化学习优化，教模型"怎么回答得好"。LlamaFactory 是做 SFT 的框架。

**Q: Lost in the Middle 是什么？**
> LLM 对上下文中间位置注意度低于开头和结尾。关键信息排在 context 中间可能被忽略。缓解：关键信息前置、减少 context 长度、末尾重复关键 chunk。

## 5.2 Python 工程

**Q: async/await 和线程池的区别？**
> async/await 是协程，单线程内切换，适合 I/O 密集。线程池是多线程，适合 CPU 密集。你的 `main.py` 用 `anyio.to_thread.run_sync` 把同步 LLM 推理包装到线程池，避免阻塞 FastAPI event loop。

**Q: Pydantic model_validate 和 model_validate_json 区别？**
> `model_validate` 接收 Python dict（你已经手动 `json.loads()` 过了）。`model_validate_json` 接收 JSON 字符串，内部自动调 `json.loads()` 并给出更友好的错误信息。

**Q: GIL 是什么？对 FastAPI 项目有什么影响？**
> 同一时刻只允许一个线程执行 Python 字节码。I/O 密集（调 LLM API、读文件）在等待时释放 GIL，影响不大。CPU 密集（本地 embedding）用多进程绕过。

**Q: 深拷贝和浅拷贝？**
> 浅拷贝 `copy.copy()` 只复制对象自身，子对象共享引用。深拷贝 `copy.deepcopy()` 递归复制所有子对象，完全独立。

**Q: 装饰器原理？**
> 接收函数作为参数、返回新函数的闭包。`@decorator` 等价于 `func = decorator(func)`。

**Q: Python 内存管理？**
> 引用计数为主 + 标记清除（处理循环引用）+ 分代回收。引用计数归零立即回收。循环引用靠标记清除定期扫描解决。

## 5.3 操作系统（高频八股）

| 考点 | 一句话答案 |
|---|---|
| **进程 vs 线程** | 进程独立内存空间（资源分配单位），线程共享内存空间（CPU 调度单位）。线程切换开销更小 |
| **死锁四条件** | 互斥、持有并等待、不可剥夺、循环等待。破任一条件即可预防 |
| **虚拟内存** | 磁盘当内存用。进程有独立虚拟地址空间，页表映射到物理内存。隔离 + 突破内存限制 |
| **用户态/内核态** | 用户态不能直接访问硬件，系统调用（read/write/fork）陷入内核态，切换有开销 |
| **堆 vs 栈** | 栈自动管理、存局部变量、速度快空间小。堆手动管理、存动态对象、速度慢空间大 |
| **上下文切换** | CPU 切换进程/线程时保存/加载状态。时机：时间片耗尽、I/O 阻塞、高优先级就绪 |

## 5.4 计算机网络（中频八股）

| 考点 | 一句话答案 |
|---|---|
| **TCP 三次握手** | SYN → SYN+ACK → ACK。两次不可靠：服务端不知客户端是否收到自己的 SYN |
| **TCP 四次挥手** | FIN→ACK→FIN→ACK。四次因为全双工——A 说完不代表 B 也说完了 |
| **HTTP vs HTTPS** | HTTP 明文，HTTPS=HTTP+TLS。端口 80/443。HTTPS 多了 CA 证书验证 + 密钥协商 |
| **TCP vs UDP** | TCP 面向连接、可靠、慢。UDP 无连接、不可靠、快、适合实时通信 |
| **URL 到页面** | DNS → TCP 三次握手 → TLS(HTTPS) → HTTP 请求 → 服务端处理 → 浏览器渲染 → 挥手 |
| **DNS 协议** | 主要用 UDP（端口 53），查询小且快。超过 512 字节或区域传输用 TCP |

## 5.5 数据库（低频八股）

| 考点 | 一句话答案 |
|---|---|
| **索引原理** | B+ 树索引，查询 O(log n)，全表扫描 O(n)。像书的目录 |
| **B+ 树 vs Hash** | B+ 树有序、支持范围查询。Hash 等值 O(1) 但不支持范围 |
| **最左前缀** | 联合索引 (a,b,c) 中查询必须含 a 才走索引。WHERE b=2 不走 |
| **SQL 注入** | 用户输入恶意 SQL 拼接。防御：参数化查询，永远不拼字符串 |

---

# 第六篇：算法刷题单（12 道，按优先级）

> 2 天时间：Tier 1 必须手写 5 道，Tier 2 至少能手写核心逻辑 3 道，Tier 3 看题解能口述思路 4 道。

## Tier 1 — 必写（每道写完后盖住重写一遍）

### 1. 两数之和 (LC 1) — 哈希表
```python
def twoSum(nums, target):
    seen = {}
    for i, num in enumerate(nums):
        if target - num in seen:
            return [seen[target - num], i]
        seen[num] = i
```

### 2. 反转链表 (LC 206) — 链表
```python
def reverseList(head):
    prev, curr = None, head
    while curr:
        nxt = curr.next
        curr.next = prev
        prev = curr
        curr = nxt
    return prev
```

### 3. 无重复字符的最长子串 (LC 3) — 滑动窗口
> 右指针扩展，左指针收缩去重，哈希表记录字符最后位置。

### 4. 二叉树最大深度 (LC 104) — 递归
```python
def maxDepth(root):
    if not root: return 0
    return 1 + max(maxDepth(root.left), maxDepth(root.right))
```

### 5. 合并两个有序链表 (LC 21) — dummy 头节点
> dummy + 双指针比较 + 拼接剩余

## Tier 2 — 能手写核心逻辑

### 6. 环形链表 (LC 141) — 快慢指针
```python
slow = fast = head
while fast and fast.next:
    slow = slow.next; fast = fast.next.next
    if slow == fast: return True
```

### 7. 爬楼梯 (LC 70) — DP，f(n) = f(n-1) + f(n-2)
### 8. 有效的括号 (LC 20) — 栈，左括号入栈右括号匹配

## Tier 3 — 看题解能口述思路

9. 二叉树的层序遍历 (LC 102) — BFS
10. 三数之和 (LC 15) — 排序 + 双指针
11. 最大子数组和 (LC 53) — DP/贪心
12. LRU 缓存 (LC 146) — 哈希表 + 双向链表（字节超爱考）

### 面试写代码卡住了怎么办

1. 先说思路，再写注释，最后填代码
2. 卡住就说"我用例子推一下"
3. **不要在沉默中挣扎**——面试官想看的是思考过程

---

# 第七篇：场景设计 + 行为问题 + 反问

## 场景 1: "用户反馈总是答不对，怎么排查？"

按链路逐段排查：先看检索（打印 top-3 chunks，人工判断是否包含答案）→ 看裁判（检索到了但裁判判 no？prompt 太严？）→ 看生成（context 太长丢失信息？）→ 看幻觉裁判（生成对了但被误拒？）。查 request_id 日志复现那条 query。

## 场景 2: "知识库 100 万篇文档，哪些地方要改？"

向量库换 Milvus/Qdrant（ANN 索引），检索升级为 coarse-to-fine（粗筛 top-100 + rerank 精排 top-3），增量更新换事件驱动（inotify/消息队列），chunking 做分布式处理（Spark/MapReduce）。

## 场景 3: "怎么设计多轮对话 RAG？"

Query 改写（把"它的价格"改写为"iPhone 15 的价格"）+ 对话记忆（最近 N 轮摘要作为 context）+ 上下文窗口管理（摘要压缩或滑动窗口截断）。

## 行为问题

**"为什么做 AI 应用？"** → "对把模型能力落地成产品更感兴趣。AI 应用开发需要同时理解模型能力和工程约束，这个交叉点最有挑战。"

**"遇到的最大技术困难？"** → 讲 JSON 五层防御的故事——从假设 LLM 完美输出 JSON 到被现实教育，一层层加防御。

**"最大技术短板？"** → "分布式系统。目前项目都是单机部署，对微服务、消息队列、容器化还在学习。"

## 反问（准备 2-3 个）

1. "团队目前在 AI 应用方向主要用哪些技术栈？LangChain/LangGraph 还是自研框架？"
2. "对于实习生，前三个月最需要快速上手的是什么？"
3. "团队做的 AI 应用主要面向内部提效还是外部产品？"

---

# 第八篇：考前速记（面试当天路上看）

## 必须脱口而出的数字

| 项 | 值 | | 项 | 值 |
|---|---|---|---|---|
| chunk_size | 512 | | BGE-small dims | 512 |
| overlap | 50 | | BGE max_length | 512 tokens |
| max_retries | 3 | | LLM timeout | 30s |
| 初始召回 top_k | **10** (混合检索) | | Reranker top_n | **3** |
| temperature (裁判/生成) | 0.3 | | temperature (降温重试) | **0.0** |
| MAX_CONTEXT_CHARS | 8000 | | Reranker 模型 | BGE-reranker-base |
| 混合检索模式 | BM25+向量, RRF融合 | | 幻觉策略 | 先降温度 → 再重写 |
| 旧版实验数据（纯向量） | 见上文 | | 新版实验 | 待重跑 |

**实验数据**：

| 项 | 旧版(纯向量) | 新版(混合+Rerank) |
|---|---|---|
| Baseline AR | 66% (6.88s) | 74% (13.40s, tau=0.0) |
| Agentic AR (retries=3) | 56% (30.46s) | 62% (37.31s) |
| Agentic vs Baseline 优势 | +12pp | **+22pp** |
| Agentic over_refusal | 32.5% | **25%** |
| Hallucination 检测率 | 6% (3/50) | **2%** (1/50) |
| Agentic avg rewrites | 0.94 | 0.70 |

## 必须能画出来的图

- 7 节点 Agentic 状态机：Hybrid Retrieve(BM25+向量,top10) → Rerank(top3) → Relevance Judge → [no→Rewrite→Retrieve] → Generate → Hallucination Judge → [no→返回 / yes→降温度重试→[通过→返回 / 未通过→Rewrite]]
- 真删除三步：①拿 node_ids → ②删向量 → ③删映射
- 幻觉分级响应流程：幻觉 detected → temp=0.0 重生成 → 再查 → 通过/未通过 → 重写

## 必须能解释的关键词

| 关键词 | 一句话 |
|---|---|
| **Fail-closed** | 对两种错误的不对称风险管理——相关性默认 no（不放行），幻觉默认 yes（拒答） |
| **幽灵向量** | 删除顺序错误导致向量残留但 docstore 无映射，用户搜到却拿不到原文 |
| **热更新** | `reload_index()` 不停服更新索引 |
| **sha256 幂等检测** | 增量更新的关键——文件内容没变则跳过 |
| **分级路由** | 高置信走 Baseline 快通道，低置信走 Agentic 闭环 |
| **混合检索** | BM25（关键词精确匹配）+ 向量（语义匹配）双路召回，RRF 融合 |
| **Rerank** | Cross-Encoder 对粗筛结果精排，比 Bi-Encoder 更精准 |
| **分级幻觉响应** | 先降 temperature 重生成（快），失败再重写检索（慢） |
| **llm_low_temp** | 独立低温实例而非传参——因为 LlamaIndex predict() 不把 kwargs 传给 chat() |

---

# 附：面试桌面小抄（打印放旁边）

```
╔══════════════════════════════════════════════════════════════════╗
║              🚀 面试快速参考 — 扫一眼就抬头                        ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  【项目数字】 chunk=512 ov=50 retries=3 ctx=8000                 ║
║  混合检索: top_k=10(BM25+向量,RRF) → Reranker → top_n=3         ║
║  temp=0.3(裁判/生成) temp=0.0(幻觉降温重试) timeout=30s          ║
║  幻觉策略: 先降温度重生成 → 再查 → 未通过才重写检索              ║
║  旧版数据: Baseline AR=66%(6.88s) Agentic AR=56%(30.46s)        ║
║  关键发现: tau=0.55时Agentic 58% > Baseline 46%                 ║
║  评测: 50题(40可答+10不可答) | 新版待重跑                        ║
║                                                                  ║
║  【架构】 Hybrid检索(BM25+向量,top10)→Rerank(top3)→             ║
║  RelevanceJudge→[no→Rewrite]→Generate→HalluJudge                ║
║  →[no→返回 / yes→降温temp=0重生成→再查→[通过/未通过→Rewrite]]  ║
║                                                                  ║
║  【删除三步】 ①node_ids → ②删向量 → ③删映射 (顺序!)             ║
║  【Fail-closed】 相关性→no(不放行) | 幻觉→yes(拒答)             ║
║  【热更新】 reload_index() 不停服                                 ║
║  【降温重试】 llm_low_temp独立实例，不用predict(temperature=0.0)  ║
║                                                                  ║
║  【算法】 哈希: seen={} if t-n in seen                           ║
║  反转链表: prev/curr/nxt | 滑动窗口: right扩left缩               ║
║  二叉树: 1+max(L,R) | 快慢指针: slow/fast                       ║
║  DP: dp[i]=f(dp[i-1]) | LRU: hash+双向链表                      ║
║                                                                  ║
║  【八股】 进程=独立内存 线程=共享内存                             ║
║  死锁: 互斥 持有等待 不可剥夺 循环等待                           ║
║  TCP三次: SYN→SYN+ACK→ACK  GIL: 同一时刻一个线程执行            ║
║  B+树: 范围查询O(logn)  Hash: 等值O(1)                          ║
║  HTTPS=HTTP+TLS(CA+密钥协商)  端口80/443                        ║
║                                                                  ║
║  【卡住了】 "我不确定，但可以推理一下……"                         ║
║  "让我用例子推……"  "从XX角度考虑……"  ← 不要沉默!               ║
║                                                                  ║
║  【反问】 "团队技术栈？" "实习生上手什么？" "内部还是产品？"      ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
```

### 面试当天 checklist

- [ ] 提前 30min 打开 agent.py 第 268 行
- [ ] 小抄打印或开第二屏
- [ ] 确保摄像头/麦克风正常
- [ ] 准备好反问问题
- [ ] 心态：面试官要的是"这人能学会、值得带"，不是"这人什么都会"
