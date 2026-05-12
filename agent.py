import os
import json

from pydantic import BaseModel, Field, ValidationError

from llama_index.core import (
    StorageContext, 
    load_index_from_storage, 
    Settings
)
from llama_index.core.prompts import PromptTemplate
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from openai import APITimeoutError
import httpx
from llama_index.core.retrievers import QueryFusionRetriever, VectorIndexRetriever
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.schema import QueryBundle

MAX_CONTEXT_CHARS = 8000  # 简版预算：按字符控制上下文长度

# ==========================================
# 模块 3：底层配置与大模型路由
# ==========================================
print("⚙️ [系统初始化] 正在加载配置与唤醒大模型...")

# 读取环境变量（纯环境变量方案）
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "").strip()

if not OPENAI_API_KEY:
    raise RuntimeError("Missing env var: OPENAI_API_KEY")
if not OPENAI_API_BASE:
    raise RuntimeError("Missing env var: OPENAI_API_BASE")
if not OPENAI_MODEL:
    raise RuntimeError("Missing env var: OPENAI_MODEL")

# 实例化生成模型 (负责逻辑推理和当裁判)
llm = OpenAILike(
    model=OPENAI_MODEL,
    api_key=OPENAI_API_KEY,
    api_base=OPENAI_API_BASE,
    is_chat_model=True,
    temperature=0.3, # 判定和推理环节，temperature要低一点，保证输出稳定
    timeout=30,          # 单位：秒，单次 HTTP 请求最多等 30 秒
    max_retries=1   # 内部自动重试 1 次，总耗时 ≤ 60 秒
)

# 低温 LLM 实例：用于幻觉发生后降 temperature 重试生成
# 注意：不能通过 predict(..., temperature=0.0) 传参覆盖，
# 因为 LlamaIndex 的 predict() 会把 kwargs 传给 prompt 格式化而非 chat()
llm_low_temp = OpenAILike(
    model=OPENAI_MODEL,
    api_key=OPENAI_API_KEY,
    api_base=OPENAI_API_BASE,
    is_chat_model=True,
    temperature=0.0,
    timeout=30,
    max_retries=1
)

# 实例化向量模型 (必须和 indexer.py 里用的一模一样！)
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5")

Settings.llm = llm
Settings.embed_model = embed_model

# ⚡ 秒级冷启动：直接从硬盘唤醒知识库！不再重新读取文件！
print("📂 [加载知识库] 正在从 ./storage 唤醒离线向量索引...")

# ==========================================
# 模块 4 核心所需的 Prompt 模板定义
# ==========================================
# 1. 文档相关性裁判
RELEVANCE_PROMPT = PromptTemplate(
    "你是严格的检索相关性裁判。请判断参考文档是否包含回答用户问题所需的信息。\n"
    "用户问题: {query}\n"
    "参考文档: {context}\n\n"
    "请只输出一个 JSON，不要输出任何多余文字。JSON 格式如下：\n"
    "{\n"
    '  "decision": "yes" | "no",\n'
    '  "confidence": 0.0-1.0,\n'
    '  "reason": "一句话原因"\n'
    "}\n"
)

# 2. 搜索词重写器
REWRITE_PROMPT = PromptTemplate(
    "你是一个搜索词优化专家。用户原问题是: '{query}'\n"
    "直接使用该问题在向量库中没有检索到相关内容。请提取核心意图，提供1到2个更有利于语义检索的关键词（用空格隔开）。\n"
    "直接输出关键词，不要包含任何解释语！"
)

# 3. 最终问答生成
QA_PROMPT = PromptTemplate(
    "请严格根据以下参考文档回答问题。如果文档中没有相关信息，请直接回答“不知道”。\n"
    "参考文档:\n{context}\n\n"
    "用户问题: {query}\n"
    "你的回答: "
)

# 4. 幻觉核查裁判
HALLUCINATION_PROMPT = PromptTemplate(
    "你是事实核查裁判。请判断生成答案是否完全基于参考文档，是否编造了文档中不存在的信息（幻觉）。\n"
    "参考文档: {context}\n"
    "生成答案: {answer}\n\n"
    "请只输出一个 JSON，不要输出任何多余文字。JSON 格式如下：\n"
    "{\n"
    '  "decision": "yes" | "no",\n'
    '  "confidence": 0.0-1.0,\n'
    '  "reason": "一句话原因"\n'
    "}\n"
    "其中 decision='yes' 表示【有幻觉】，decision='no' 表示【无幻觉】。\n"
)


def safe_predict(prompt: PromptTemplate, *, role: str, default: str | None = None, **kwargs) -> str:
    """
    统一包装 llm.predict：
    - role: 用于日志定位（relevance/rewrite/generate/hallucination）
    - default: 失败时的回退文本；None 表示直接抛出
    """
    try:
        return llm.predict(prompt, **kwargs)
    except (APITimeoutError, httpx.ReadTimeout) as e:
        print(f"⏱️ [LLM timeout] role={role} err={type(e).__name__}: {e}")
        if default is not None:
            return default
        raise
    except Exception as e:
        print(f"❌ [LLM error] role={role} err={type(e).__name__}: {e}")
        if default is not None:
            return default
        raise


class JudgeResult(BaseModel):
    decision: str = Field(..., description="yes/no")
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str = Field(..., description="one-line reason")

    def normalized(self) -> str:
        d = self.decision.strip().lower()
        if d not in {"yes", "no"}:
            raise ValueError(f"invalid decision: {self.decision!r}")
        return d


def _extract_first_json(text: str) -> str:
    """
    从模型输出中提取第一个 JSON 对象字符串。
    处理模型偶尔输出多余前后缀的情况（工程常见）。
    """
    if not text:
        raise ValueError("empty model output")

    s = text.strip()

    # 常见情况：模型用 ```json ... ``` 包裹
    if "```" in s:
        s = s.replace("```json", "").replace("```JSON", "").replace("```", "").strip()

    # 抓取第一个 {...}
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"no json object found in output: {text!r}")

    return s[start : end + 1]


def judge_json(
    prompt: PromptTemplate,
    *,
    max_attempts: int = 1,
    default_decision: str = "no",
    **kwargs,
) -> JudgeResult:
    """
    调用 LLM 裁判并解析 JSON 输出为 JudgeResult。
    - max_attempts: 解析失败时重试次数
    - default_decision: 多次失败后的保守回退（相关性裁判默认 no = 不放行）
    """
    last_err: Exception | None = None

    for attempt in range(max_attempts):
        raw = safe_predict(prompt, role="judge", default="", **kwargs)

        try:
            json_str = _extract_first_json(raw)

            # 先正常解析（最严格、最可靠）
            try:
                data = json.loads(json_str)
            except json.JSONDecodeError:
                # 温和修复：仅在失败时尝试
                fixed = json_str.replace("\r", "").replace("\n", " ")
                data = json.loads(fixed)

            result = JudgeResult.model_validate(data)
            _ = result.normalized()
            return result

        except (ValueError, json.JSONDecodeError, ValidationError) as e:
            last_err = e
            print(
                f"⚠️ [judge_json parse] attempt={attempt+1}/{max_attempts} err={e} raw={raw!r}"
            )

    # fail-closed：返回合法结构，避免下游崩溃
    return JudgeResult(
        decision=default_decision,
        confidence=0.0,
        reason=f"parse_failed: {last_err}",
    )

def _load_index_and_retriever(persist_dir: str = "./storage", top_k: int = 10):
    from llama_index.core import StorageContext, load_index_from_storage
    
    sc = StorageContext.from_defaults(persist_dir=persist_dir)
    idx = load_index_from_storage(sc)
    
    vector_retriever = idx.as_retriever(similarity_top_k=top_k)
    
    nodes = list(idx.docstore.docs.values())
    if nodes:
        bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=top_k)
    else:
        bm25_retriever = vector_retriever
        
    hybrid_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=top_k,
        num_queries=1,
        mode="reciprocal_rerank", # <--- 【修复】：正确的参数名是 reciprocal_rerank
    )
    
    reranker = SentenceTransformerRerank(
        model="BAAI/bge-reranker-base", 
        top_n=3
    )
    
    return idx, hybrid_retriever, reranker

def reload_index(persist_dir: str = "./storage", top_k: int = 5) -> None:
    global index, retriever, reranker
    print(f"♻️ [热更新] 正在从 {persist_dir} 重新加载索引（top_k={top_k}）...")
    index, retriever, reranker = _load_index_and_retriever(persist_dir=persist_dir, top_k=top_k)
    print("✅ [热更新] 索引与混合检索器已更新完成。")

index, retriever, reranker = _load_index_and_retriever(persist_dir="./storage", top_k=10)
def build_context(nodes) -> str:
    print("📌 [检索结果] Top chunks:")
    context_parts = []
    total_chars = 0

    for i, n in enumerate(nodes, start=1):
        score = getattr(n, "score", None)
        node = getattr(n, "node", None)
        content = (node.get_content() if node else "") or ""
        content = content.strip()

        metadata = getattr(node, "metadata", {}) if node else {}
        source = (
            metadata.get("file_name")
            or metadata.get("filename")
            or metadata.get("source")
            or metadata.get("path")
            or "unknown"
        )

        print(f"  - #{i} score={score} source={source} chars={len(content)}")

        if not content:
            continue

        chunk_text = f"[chunk #{i} | score={score} | source={source}]\n{content}"

        if total_chars + len(chunk_text) > MAX_CONTEXT_CHARS:
            remaining = MAX_CONTEXT_CHARS - total_chars
            if remaining <= 0:
                break
            chunk_text = chunk_text[:remaining]
            context_parts.append(chunk_text)
            total_chars += len(chunk_text)
            break

        context_parts.append(chunk_text)
        total_chars += len(chunk_text)

    return "\n\n".join(context_parts)

# ==========================================
# 模块 4：Agentic 自反思工作流 (状态机闭环)
# ==========================================
def agentic_rag_pipeline(user_query: str, max_retries: int = 3):
    current_search_query = user_query
    
    for attempt in range(max_retries):
        print(f"\n🔄 [工作流] 第 {attempt + 1} 轮执行开始...")
        print(f"🔍 [检索] 当前搜索词: '{current_search_query}'")
        
        nodes = retriever.retrieve(current_search_query)
        
        if nodes:
            print("🔀 [重排] 正在使用 Reranker 对混合召回结果进行精准排序...")
            query_bundle = QueryBundle(query_str=current_search_query)
            nodes = reranker.postprocess_nodes(nodes, query_bundle=query_bundle)
        
        context_str = build_context(nodes)

        if not context_str.strip():
            print("⚠️ [警告] 知识库中没有任何内容！")
            return "知识库为空。"

        print("⚖️ [裁判] 正在评估检索到的文档是否相关...")
        relevance = judge_json(RELEVANCE_PROMPT, max_attempts=2, default_decision="no", query=user_query, context=context_str)
        relevance_decision = relevance.normalized()
        print(f"⚖️ [裁判-相关性] decision={relevance_decision} conf={relevance.confidence:.2f} reason={relevance.reason}")

        if relevance_decision == "no":
            print("❌ [反思触发] 检索到的文档与问题【无关】！")
            if attempt < max_retries - 1:
                print("✍️ [重写] 正在请求大模型重写搜索词...")
                rewrite_text = safe_predict(REWRITE_PROMPT, role="rewrite", default=user_query, query=user_query)
                current_search_query = (rewrite_text or user_query).strip()
                continue
            else:
                return "抱歉，经过多次检索与重写搜索词，知识库中仍未找到相关资料。"
                
        print("✅ [裁判] 文档相关性检验通过！")
        
        print("📝 [生成] 正在基于相关文档生成最终答案...")
        # 默认使用类初始化的 temperature (0.3)
        answer = safe_predict(QA_PROMPT, role="generate", default="服务繁忙或超时，请稍后再试。", context=context_str, query=user_query)
        
        print("🕵️ [核查] 正在进行答案幻觉（Hallucination）检测...")
        hallucination = judge_json(HALLUCINATION_PROMPT, context=context_str, answer=answer, default_decision="yes")
        hallucination_decision = hallucination.normalized()
        print(f"🕵️ [裁判-幻觉] decision={hallucination_decision} conf={hallucination.confidence:.2f} reason={hallucination.reason}")

        if hallucination_decision == "yes":
            print("❌ [反思触发] 检测到生成答案存在【幻觉】（编造信息）！")
            
            # ====== 新增：策略 1 先降低温度重试 ======
            print("🧊 [降温重试] 尝试用低温 LLM 实例 (temperature=0.0) 重新生成...")
            try:
                answer_low_temp = llm_low_temp.predict(QA_PROMPT, context=context_str, query=user_query)
            except Exception as e:
                print(f"❌ [降温重试失败] {e}")
                answer_low_temp = "服务繁忙或超时。"
            
            # 再次核查
            hallu_retry = judge_json(HALLUCINATION_PROMPT, context=context_str, answer=answer_low_temp, default_decision="yes")
            if hallu_retry.normalized() == "no":
                print("✅ [核查] 降温重试后未发现幻觉，答案安全！")
                return answer_low_temp
                
            print("❌ [反思触发] 降温重试后依然存在幻觉！说明参考文档可能存在诱导性缺失。")
            # ====== 策略 2 降温失败，走重写逻辑 ======
            if attempt < max_retries - 1:
                print("✍️ [重写] 准备重写搜索词，重新检索新文档...")
                rewrite_text = safe_predict(REWRITE_PROMPT, role="rewrite", default=user_query, query=user_query)
                current_search_query = (rewrite_text or user_query).strip()
                continue
            else:
                return "抱歉，系统为了保证严谨性，拒绝输出可能存在幻觉的答案。"
                
        print("✅ [核查] 未发现幻觉，答案安全！")
        return answer

    return "系统内部流转达到最大重试次数，已终止。"

# ==========================================
# 模块 4.2：离线评测
# ==========================================
def agentic_rag_pipeline_debug(user_query: str, max_retries: int = 3):
    metrics = {
        "attempts": 0,
        "rewrites": 0,
        "relevance_no": 0,
        "hallucination_yes": 0,
        "final": "unknown",  
        "final_search_query": user_query,
        "timeouts": 0,
        "errors": 0,
    }

    current_search_query = user_query

    for attempt in range(max_retries):
        metrics["attempts"] = attempt + 1
        metrics["final_search_query"] = current_search_query

        nodes = retriever.retrieve(current_search_query)
        if nodes:
            query_bundle = QueryBundle(query_str=current_search_query)
            nodes = reranker.postprocess_nodes(nodes, query_bundle=query_bundle)

        context_str = build_context(nodes)

        if not context_str.strip():
            metrics["final"] = "empty_kb"
            return "知识库为空。", metrics

        relevance = judge_json(RELEVANCE_PROMPT, default_decision="no", query=user_query, context=context_str)
        if relevance.normalized() == "no":
            metrics["relevance_no"] += 1
            if attempt < max_retries - 1:
                metrics["rewrites"] += 1
                rewrite_text = safe_predict(REWRITE_PROMPT, role="rewrite", default=user_query, query=user_query)
                current_search_query = (rewrite_text or user_query).strip()
                continue
            metrics["final"] = "reject"
            return "抱歉，经过多次检索与重写搜索词，知识库中仍未找到相关资料。", metrics

        answer = safe_predict(QA_PROMPT, role="generate", default="服务繁忙或超时。", context=context_str, query=user_query)
        hallucination = judge_json(HALLUCINATION_PROMPT, default_decision="yes", context=context_str, answer=answer)
        
        if hallucination.normalized() == "yes":
            metrics["hallucination_yes"] += 1
            
            # --- 离线评测同样增加降温策略 ---
            try:
                answer_low_temp = llm_low_temp.predict(QA_PROMPT, context=context_str, query=user_query)
            except Exception as e:
                print(f"❌ [降温重试失败] {e}")
                answer_low_temp = "服务繁忙或超时。"
            hallu_retry = judge_json(HALLUCINATION_PROMPT, context=context_str, answer=answer_low_temp, default_decision="yes")
            
            if hallu_retry.normalized() == "no":
                metrics["final"] = "success"
                return answer_low_temp, metrics
            
            if attempt < max_retries - 1:
                metrics["rewrites"] += 1
                rewrite_text = safe_predict(REWRITE_PROMPT, role="rewrite", default=user_query, query=user_query)
                current_search_query = (rewrite_text or user_query).strip()
                continue
                
            metrics["final"] = "reject"
            return "抱歉，系统为了保证严谨性，拒绝输出可能存在幻觉的答案。", metrics

        metrics["final"] = "success"
        return answer, metrics

    metrics["final"] = "reject"
    return "系统内部流转达到最大重试次数，已终止。", metrics

# ==========================================
# 模块 4.3：对比评测 (终极修复版)
# ==========================================
def baseline_rag_pipeline_debug(user_query: str, *, top_k: int = 10, rerank_top_n: int = 3, tau: float = 0.0):
    # 【重点修复】：直接借用全局的 retriever 和 reranker，绝对不能在函数内重新初始化模型！
    global retriever, reranker

    t_metrics = {
        "final": "unknown",
        "top_k": top_k,
        "tau": tau,
        "top1_score": None,
        "context_chars": 0,
    }

    # 1. 直接使用全局混合检索召回
    try:
        nodes = retriever.retrieve(user_query)
    except Exception as e:
        t_metrics["final"] = "error"
        t_metrics["error"] = f"Retrieve error: {e}"
        return "", t_metrics

    if not nodes:
        t_metrics["final"] = "empty_kb"
        return "知识库为空。", t_metrics

    # 2. Rerank 重排
    query_bundle = QueryBundle(query_str=user_query)
    
    # 动态借用全局 reranker，并指定保留个数
    original_top_n = reranker.top_n
    reranker.top_n = rerank_top_n
    try:
        nodes = reranker.postprocess_nodes(nodes, query_bundle=query_bundle)
    except Exception as e:
        t_metrics["final"] = "error"
        t_metrics["error"] = f"Rerank error: {e}"
        return "", t_metrics
    finally:
        reranker.top_n = original_top_n

    if not nodes:
        t_metrics["final"] = "empty_kb"
        return "知识库为空。", t_metrics


    top1 = nodes[0]
    top1_score = getattr(top1, "score", None)
    t_metrics["top1_score"] = top1_score

    context_str = build_context(nodes)
    t_metrics["context_chars"] = len(context_str)

    if not context_str.strip():
        t_metrics["final"] = "empty_kb"
        return "知识库为空。", t_metrics

    if top1_score is not None and top1_score < tau:
        t_metrics["final"] = "reject"
        return "不知道", t_metrics

    answer = safe_predict(
        QA_PROMPT,
        role="baseline_generate",
        default="服务繁忙或超时，请稍后再试。",
        context=context_str,
        query=user_query,
    )

    t_metrics["final"] = "success"
    return answer, t_metrics