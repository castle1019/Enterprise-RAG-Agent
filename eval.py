import json
import time
from collections import Counter

from agent import agentic_rag_pipeline_debug


def load_questions(path: str):
    qs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            qs.append(json.loads(line))
    return qs


def is_reject(answer: str) -> bool:
    if not answer:
        return True
    reject_markers = ["不知道", "抱歉", "拒绝输出", "未找到相关资料", "知识库为空", "已终止"]
    return any(m in answer for m in reject_markers)


def main():
    questions = load_questions("eval_questions.jsonl")
    if not questions:
        raise RuntimeError("No questions loaded from eval_questions.jsonl")

    stats = Counter()
    times = []

    for item in questions:
        qid = item.get("id", "")
        query = item["query"]

        t0 = time.perf_counter()
        try:
            answer, metrics = agentic_rag_pipeline_debug(query, max_retries=3)
            cost = time.perf_counter() - t0
        except KeyboardInterrupt:
            raise
        except Exception as e:
            cost = time.perf_counter() - t0
        # 评测不应该被外部超时打断：记录错误并继续
            answer = ""
            metrics = {
                "attempts": 0,
                "rewrites": 0,
                "relevance_no": 0,
                "hallucination_yes": 0,
                "final": "error",
                "final_search_query": query,
                "error": f"{type(e).__name__}: {e}",
            }

        times.append(cost)
        stats["total"] += 1
        stats[f"final_{metrics['final']}"] += 1
        stats["attempts_sum"] += metrics["attempts"]
        stats["rewrites_sum"] += metrics["rewrites"]
        stats["relevance_no_sum"] += metrics["relevance_no"]
        stats["hallucination_yes_sum"] += metrics["hallucination_yes"]
        if metrics["final"] == "error":
            stats["errors"] += 1

        if is_reject(answer):
            stats["rejects"] += 1

        print(f"[{qid}] cost={cost:.2f}s final={metrics['final']} rewrites={metrics['rewrites']} answer={answer[:60]!r}")

    avg_time = sum(times) / len(times)
    avg_attempts = stats["attempts_sum"] / stats["total"]
    avg_rewrites = stats["rewrites_sum"] / stats["total"]

    print("\n==== EVAL SUMMARY ====")
    print(f"total: {stats['total']}")
    print(f"avg_time(s): {avg_time:.2f}")
    print(f"avg_attempts: {avg_attempts:.2f}")
    print(f"avg_rewrites: {avg_rewrites:.2f}")
    print(f"relevance_no_sum: {stats['relevance_no_sum']}")
    print(f"hallucination_yes_sum: {stats['hallucination_yes_sum']}")
    print(f"rejects: {stats['rejects']}")
    print(f"final_success: {stats['final_success']}")
    print(f"final_reject: {stats['final_reject']}")
    print(f"final_empty_kb: {stats['final_empty_kb']}")
    print("======================\n")
    print(f"errors: {stats['errors']}")

if __name__ == "__main__":
    main()