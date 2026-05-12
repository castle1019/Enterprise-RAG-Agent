# Enterprise Agentic RAG（企业级自反思知识库系统）

> **定位（给面试官/评审的第一句话）**  
> 一个可维护、可评测、可解释的本地文档智能知识库：离线构建向量索引，在线通过 **检索→相关性裁判→重写→生成→幻觉核查** 的 Agentic 闭环降低幻觉；支持知识库 **新增/覆盖/删除** 的全增量更新与 **热更新**；提供离线评测脚本对比 **Baseline RAG vs Agentic RAG**，量化质量-覆盖率-延迟的工程权衡。

---

## 1. 功能概览

### 1.1 在线问答（Agentic RAG 闭环）
- Retrieve：向量检索 top-k 文本块
- Relevance Judge（JSON）：判断证据是否足够回答（结构化输出 + Pydantic 校验）
- Rewrite：无关则自动重写检索 query，再检索
- Generate：严格基于证据回答，证据不足则输出“不知道”
- Hallucination Judge（JSON）：核查答案是否越界（结构化输出 + fail-closed）

### 1.2 知识库维护（全增量）
- **新增**：将新文件放入 `./data`，增量入库（仅处理新增内容）
- **覆盖**：同名文件内容变更，先真删除旧向量再插入新版本
- **删除**：按 doc_id 真删除（docstore + vector_store），不残留旧向量
- **sync_data_dir**：扫描 `./data` 目录差异，同步到 `./storage`（增量）

### 1.3 工程化能力
- **结构化裁判**：裁判严格输出 JSON；解析容错；fail-closed 回退
- **热更新**：更新索引后 `reload_index()` 无需重启服务
- **可解释检索**：打印 chunk 的 score/source，并做上下文 budget 截断
- **异步 API**：FastAPI async + threadpool，避免阻塞 event loop
- **离线评测**：50 问评测集（40 可答/10 不可答），A/B 对比 Baseline vs Agentic

---

## 2. 技术栈
- Web/API：**Gradio**（Web UI）、**FastAPI**（REST API）
- RAG 框架：**LlamaIndex**
- Embedding：**BAAI/bge-small-zh-v1.5**
- LLM（OpenAI-like 接口）：**deepseekV4pro**（或其他兼容模型，通过 env 配置）
- 结构化输出：**Pydantic**
- 向量存储：**SimpleVectorStore + SimpleDocumentStore（本地持久化）**

---

## 3. 目录结构（建议）
> 以下为推荐/常见结构，按你的仓库文件名对应即可。

- `indexer.py`：离线全量建库（chunk + embed + persist 到 `./storage`）
- `agent.py`：在线 Agentic RAG 核心（safe_predict/judge_json/build_context/pipeline/reload_index）
- `kb_manifest.py`：manifest（doc_id、sha256、mtime、size）读写
- `kb_incremental.py`：增量更新（upsert/delete/sync_data_dir）
- `web_ui.py`：Gradio UI（上传增量同步 + 删除 doc + 热更新）
- `main.py`：FastAPI API（async endpoint）
- `eval.py`：离线评测（agentic）
- `eval_compare.py`：Baseline vs Agentic A/B 对比评测
- `eval_questions_xingchen.jsonl`：50 问评测集（40 answerable / 10 unanswerable）
- `./data`：待导入文档目录
- `./storage`：LlamaIndex 持久化索引目录（向量+docstore+index_store+manifest）

---

## 4. 环境准备

### 4.1 Python 环境
建议 Python 3.10+（3.11 也可）。

```bash
python -m venv venv
# Windows:
# venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### 4.2 必要环境变量（LLM 推理使用）
本项目通过环境变量配置 OpenAI-like 接口：

- `OPENAI_API_KEY`
- `OPENAI_API_BASE`（例如 `https://xxx/v1`）
- `OPENAI_MODEL`（例如 `deepseekV4pro`）

#### Windows PowerShell
```powershell
$env:OPENAI_API_KEY="sk-313068d0870e4b43bd9888ac3bafc070"
$env:OPENAI_API_BASE="https://api.deepseek.com"
$env:OPENAI_MODEL="deepseek-v4-pro"
```

#### macOS/Linux
```bash
export OPENAI_API_KEY="YOUR_KEY"
export OPENAI_API_BASE="https://YOUR_BASE/v1"
export OPENAI_MODEL="deepseekV4pro"
```

> Embedding 模型从 HuggingFace 下载，建议设置 `HF_TOKEN` 提升下载速度（非必须）。

---

## 5. 快速开始

### 5.1 准备文档
将文档（如 `星辰.md`）放入 `./data`：

```text
./data/星辰.md
```

### 5.2 离线全量建库（首次建议做一次）
```bash
python indexer.py
```

### 5.3 启动 Web UI
```bash
python web_ui.py
```

打开：`http://127.0.0.1:7860`

### 5.4 启动 API
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 6. 核心设计说明（面试重点）

### 6.1 Agentic RAG 状态机
1. **Retrieve**：向量检索 top-k chunks  
2. **Build Context**：拼接 chunk（包含 source/score），并做 context budget  
3. **Relevance Judge**（JSON）：证据是否足够回答？  
4. **Rewrite**：无关→重写搜索词→回到 Retrieve  
5. **Generate**：严格基于证据生成；缺证据输出“不知道”  
6. **Hallucination Judge**（JSON）：答案是否越界？越界则重试或拒答  

### 6.2 结构化裁判与可靠性（Engineering for Reliability）
- 裁判提示词要求 **只输出 JSON**（decision/confidence/reason）
- 使用 **Pydantic** 校验字段合法性
- 解析失败：抽取首个 `{...}`，必要时温和修复换行/控制符
- **fail-closed**：
  - relevance 解析失败 → decision=no（不放行）
  - hallucination 解析失败 → decision=yes（拒答）

### 6.3 全增量知识库维护（Add/Overwrite/Delete）
- 用 `manifest.json` 记录 `doc_id`（相对路径）与 sha256 指纹
- `sync_data_dir()` 扫描 `./data`：
  - 新增/变更：`upsert_file(path)`
  - 磁盘删除：`delete_doc(doc_id)`
- 真删除关键步骤（避免残留旧向量）：
  1) `docstore.get_ref_doc_info(doc_id)` 拿到 node_ids  
  2) `vector_store.delete_nodes(node_ids)` 删除向量  
  3) `docstore.delete_ref_doc(doc_id)` 移除 ref_doc 映射  
  4) persist 到 `./storage` 并 `reload_index()` 热更新

---

## 7. 评测与对比实验（可直接写进简历）

### 7.1 数据集
- 单文档：`星辰.md`
- 50 问评测集：`eval_questions_xingchen.jsonl`
  - `answerable`: 40
  - `unanswerable`: 10

字段示例：
```json
{"id":"q01","query":"公司创始人是谁？","label":"answerable"}
{"id":"q45","query":"公司2027年的营收是多少？","label":"unanswerable"}
```

### 7.2 Baseline RAG 定义（工程基线）
Baseline = Retrieve → (score 阈值拒答) → Generate  
- 若 `top1_score < tau`：直接输出 **“不知道”**
- 否则：用检索证据生成答案  
该策略能在“覆盖率 vs 风险”之间用 `tau` 做可解释权衡。

### 7.3 Agentic RAG 定义（闭环）
Agentic = Retrieve → Relevance Judge → Rewrite(loop) → Generate → Hallucination Judge → Retry/Reject

### 7.4 指标定义（LLM 应用岗常用）
- **Answer Rate** = 1 - Reject Rate  
- **Reject Rate**：输出包含 “不知道/抱歉/未找到…” 等拒答 marker 的比例  
- **Over-refusal（过度拒答）**：`answerable` 中的拒答比例  
- **False Answer（不可答误答）**：`unanswerable` 中的非拒答比例  
- **Avg Time**：平均耗时（秒）  
- **Avg Rewrites**：平均重写次数（Agentic）

### 7.5 A/B 对比结果（推荐配置：Baseline tau=0.45 + Agentic retries=3）
> 模型与向量：LLM=**deepseekV4pro**，Embedding=**BAAI/bge-small-zh-v1.5**  
> 说明：不同网络/模型负载会影响延迟，建议以趋势为主。

你已跑出的典型结果（示例，按你的输出填写）：

| System | Params | Answer Rate | Reject Rate | Over-refusal (answerable) | False Answer (unanswerable) | Avg Time |
|---|---|---:|---:|---:|---:|---:|
| Baseline RAG | top_k=3, tau=0.45 | 66% | 34% | 20% | 10% | 6.88s |
| Agentic RAG | top_k=3, retries=3 | 56% | 44% | 32.5% | 10% | 30.46s |

**结论（面试口径）**  
- Baseline 通过 `tau` 可以快速控制风险与覆盖率，延迟低（~5–7s）。  
- Agentic 引入裁判与重写闭环后，能在部分样本上通过多轮检索“救回”可答问题，但带来显著延迟开销（~28–30s）；适合做 **高风险/低置信** 场景的可靠性模式。  
- 实际线上可采用 **分级路由**：高置信（top1_score 高）走 Baseline 快路径；低置信/高风险走 Agentic 闭环。

---

## 8. 如何复现实验

### 8.1 跑 Agentic 单模型评测
```bash
python eval.py
```

### 8.2 跑 Baseline vs Agentic 对比评测
```bash
python eval_compare.py
```

建议参数扫描：
- Baseline：`tau ∈ {0.45, 0.55}`
- Agentic：`max_retries ∈ {1, 3}`

---

## 9. 常见问题（FAQ）
### 9.1 为什么启动时会提示 HF_TOKEN？
HuggingFace 下载模型权重时未认证会有速率限制，不影响功能；可设置 `HF_TOKEN` 提升下载速度。

### 9.2 为什么 Agentic 更慢？
多了 judge/rewrite 调用与多轮 retry。优化方向：分级路由、减少 retries、引入 rerank、缓存、模型分层（judge 用小模型等）。

### 9.3 如何确保删除/覆盖不残留旧向量？
按 docstore ref_doc 映射获取 node_ids，先 delete_nodes 删除向量，再 delete_ref_doc 移除映射，最后 persist 并 reload。

---

## 10. 已知限制与下一步
- **Token 级预算**：当前按字符 budget，后续应升级到 tokenizer 级预算  
- **检索增强**：引入 rerank、hybrid（BM25+向量）提升证据质量，降低 over-refusal  
- **证据对齐**：将 hallucination check 升级为句子级证据对齐/引用输出，提高可解释性  
- **性能优化**：缓存 rewrite/judge、并行化部分链路、模型分层与分级路由落地为可配置策略  

---

## 11. License
仅用于学习与面试展示；如需商用请完善授权与安全策略。