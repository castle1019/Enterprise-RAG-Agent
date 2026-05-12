import json
import time
from collections import Counter, defaultdict

from agent import agentic_rag_pipeline_debug, baseline_rag_pipeline_debug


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


def _rate(n, d):
    return 0.0 if d == 0 else n / d


def label_rates(by_label):
    """返回 (over_refusal, false_answer)"""
    ans = by_label.get("answerable", Counter())
    unans = by_label.get("unanswerable", Counter())

    over_refusal = _rate(ans["rejects"], ans["total"])
    false_answer = 1.0 - _rate(unans["rejects"], unans["total"])  # 不拒答=误答
    return over_refusal, false_answer


def run_baseline(questions, *, top_k=10, rerank_top_n=3, tau=-10.0):
    stats = Counter()
    times = []
    by_label = defaultdict(Counter)

    for item in questions:
        label = item.get("label", "unknown")
        qid = item.get("id", "")
        query = item["query"]

        t0 = time.perf_counter()
        try:
            answer, metrics = baseline_rag_pipeline_debug(
                query, 
                top_k=top_k, 
                rerank_top_n=rerank_top_n, 
                tau=tau
            )
        except Exception as e:
            answer = ""
            metrics = {"final": "error", "error": f"{type(e).__name__}: {e}"}
        cost = time.perf_counter() - t0

        times.append(cost)
        stats["total"] += 1
        stats[f"final_{metrics['final']}"] += 1

        if is_reject(answer):
            stats["rejects"] += 1
            by_label[label]["rejects"] += 1

        by_label[label]["total"] += 1
        by_label[label][f"final_{metrics['final']}"] += 1

        print(f"[baseline {qid}] cost={cost:.2f}s final={metrics['final']} answer={answer[:60]!r}")

    avg_time = sum(times) / len(times)
    return stats, by_label, avg_time


def run_agentic(questions, *, max_retries=3):
    stats = Counter()
    times = []
    by_label = defaultdict(Counter)

    for item in questions:
        label = item.get("label", "unknown")
        qid = item.get("id", "")
        query = item["query"]

        t0 = time.perf_counter()
        try:
            answer, metrics = agentic_rag_pipeline_debug(query, max_retries=max_retries)
        except Exception as e:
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
        cost = time.perf_counter() - t0

        times.append(cost)
        stats["total"] += 1
        stats[f"final_{metrics['final']}"] += 1
        stats["attempts_sum"] += metrics.get("attempts", 0)
        stats["rewrites_sum"] += metrics.get("rewrites", 0)
        stats["relevance_no_sum"] += metrics.get("relevance_no", 0)
        stats["hallucination_yes_sum"] += metrics.get("hallucination_yes", 0)

        if is_reject(answer):
            stats["rejects"] += 1
            by_label[label]["rejects"] += 1

        by_label[label]["total"] += 1
        by_label[label][f"final_{metrics['final']}"] += 1
        by_label[label]["rewrites_sum"] += metrics.get("rewrites", 0)
        by_label[label]["hallucination_yes_sum"] += metrics.get("hallucination_yes", 0)

        print(
            f"[agentic {qid}] cost={cost:.2f}s final={metrics['final']} "
            f"rewrites={metrics.get('rewrites', 0)} answer={answer[:60]!r}"
        )

    avg_time = sum(times) / len(times)
    avg_attempts = stats["attempts_sum"] / stats["total"]
    avg_rewrites = stats["rewrites_sum"] / stats["total"]
    return stats, by_label, avg_time, avg_attempts, avg_rewrites


def label_report(name, by_label, is_agentic=False):
    print(f"\n== {name} BY LABEL ==")
    for label, s in sorted(by_label.items()):
        total = s["total"]
        rejects = s["rejects"]
        succ = s["final_success"]
        rej = s["final_reject"]
        hallu = s.get("hallucination_yes_sum", 0)
        rw = s.get("rewrites_sum", 0)
        if is_agentic:
            print(
                f"{label}: total={total} success={succ} reject={rej} "
                f"rejects(marker)={rejects} halluc_yes={hallu} rewrites_sum={rw}"
            )
        else:
            print(f"{label}: total={total} success={succ} reject={rej} rejects(marker)={rejects}")


def main():
    questions = load_questions("eval_questions_xingchen.jsonl") # 你的测试集
    if not questions:
        raise RuntimeError("No questions loaded")

    # === 修改这里的参数 ===
    baseline_top_k = 10        # 初始召回 10 个
    baseline_rerank_n = 3     # 重排后保留 3 个
    baseline_tau = 0.98        # reranker 的截断阈值，通常 > 0 表示相关
    agentic_retries = 3

    # 注意这里的传参变化
    b_stats, b_by_label, b_avg = run_baseline(
        questions, 
        top_k=baseline_top_k, 
        rerank_top_n=baseline_rerank_n,
        tau=baseline_tau
        # 注意：run_baseline 内部的签名你可能需要加一个 rerank_top_n=baseline_rerank_n，
        # 或者直接在上面 baseline_rag_pipeline_debug 里用 kwargs 接收。
    )
    a_stats, a_by_label, a_avg, a_avg_attempts, a_avg_rewrites = run_agentic(questions, max_retries=agentic_retries)

    print("\n==== BASELINE SUMMARY ====")
    print(f"total: {b_stats['total']}")
    print(f"avg_time(s): {b_avg:.2f}")
    print(f"rejects(marker): {b_stats['rejects']}")
    print(f"final_success: {b_stats['final_success']}")
    print(f"final_reject: {b_stats['final_reject']}")
    print(f"errors: {b_stats['errors']}")

    print("\n==== AGENTIC SUMMARY ====")
    print(f"total: {a_stats['total']}")
    print(f"avg_time(s): {a_avg:.2f}")
    print(f"avg_attempts: {a_avg_attempts:.2f}")
    print(f"avg_rewrites: {a_avg_rewrites:.2f}")
    print(f"relevance_no_sum: {a_stats['relevance_no_sum']}")
    print(f"hallucination_yes_sum: {a_stats['hallucination_yes_sum']}")
    print(f"rejects(marker): {a_stats['rejects']}")
    print(f"final_success: {a_stats['final_success']}")
    print(f"final_reject: {a_stats['final_reject']}")
    print(f"errors: {a_stats['errors']}")

    # EXTRA METRICS（分标签）
    b_over_refusal, b_false_answer = label_rates(b_by_label)
    a_over_refusal, a_false_answer = label_rates(a_by_label)

    print("\n== EXTRA METRICS ==")
    print(f"Baseline over_refusal(answerable): {b_over_refusal:.2%}")
    print(f"Baseline false_answer(unanswerable): {b_false_answer:.2%}")
    print(f"Agentic over_refusal(answerable): {a_over_refusal:.2%}")
    print(f"Agentic false_answer(unanswerable): {a_false_answer:.2%}")

    # 明细
    label_report("BASELINE", b_by_label, is_agentic=False)
    label_report("AGENTIC", a_by_label, is_agentic=True)

    # MARKDOWN TABLE：用 Answer Rate / Reject Rate（marker 口径）
    b_rej_rate = _rate(b_stats["rejects"], b_stats["total"])
    a_rej_rate = _rate(a_stats["rejects"], a_stats["total"])
    b_ans_rate = 1.0 - b_rej_rate
    a_ans_rate = 1.0 - a_rej_rate
    a_hallu_rate = _rate(a_stats["hallucination_yes_sum"], a_stats["total"])

    print("\n==== MARKDOWN TABLE (COPY TO README) ====\n")
    print("| Setting | Answer Rate | Reject Rate | Hallucination(yes)/Q | Avg time(s) | Avg rewrites |")
    print("|---|---:|---:|---:|---:|---:|")
    print(
        f"| Baseline top_k={baseline_top_k} tau={baseline_tau:.2f} | "
        f"{b_ans_rate:.2%} | {b_rej_rate:.2%} | - | {b_avg:.2f} | 0.00 |"
    )
    print(
        f"| Agentic retries={agentic_retries} top_k=3 | "
        f"{a_ans_rate:.2%} | {a_rej_rate:.2%} | {a_hallu_rate:.2%} | {a_avg:.2f} | {a_avg_rewrites:.2f} |"
    )
    print("\n=========================================\n")


if __name__ == "__main__":
    main()