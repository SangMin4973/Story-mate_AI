import argparse
import os
from collections import Counter
from pathlib import Path

from run_chunk_experiment import DEFAULT_INPUT, RESULT_DIR, STORYMATE_DIR, score_query, summarize
from evaluate_retriever import load_evalset, write_json, write_jsonl
from final_retriever import FinalRerankRetriever
from utils import EMBEDDING_MODEL


def run(args):
    questions, qrels, _ = load_evalset(args.input)
    if args.limit:
        questions = questions[:args.limit]
    retriever = FinalRerankRetriever(str(STORYMATE_DIR), "운수좋은날", "김첨지")
    rows = []
    metrics_by_mode = {"rrf": [], "rerank": []}
    changes = Counter()
    pool_counts = Counter()
    for question in questions:
        question_id = question["query_id"]
        query = question["query"]
        labels = qrels.get(question_id, {})
        gold = {chunk_id for chunk_id, relevance in labels.items() if relevance >= 3}
        candidates = retriever.hybrid_candidates(query)
        pool_counts[len(candidates)] += 1
        rankings = {
            "rrf": candidates[:retriever.final_k],
            "rerank": retriever.reranker.rerank(query, candidates, retriever.final_k),
        }
        row = {
            "query_id": question_id, "query": query, "category": question["category"],
            "primary_chunk_ids": sorted(gold),
            "candidate_ids_in_rrf_order": [item["chunk_id"] for item in candidates],
        }
        for mode, ranking in rankings.items():
            metrics = score_query(question, labels, ranking, [1, 3, 5])
            covered = {source for item in ranking for source in item["source_chunk_ids"]}
            metrics["evidence_recall@5"] = len(covered & gold) / len(gold) if gold else None
            metrics_by_mode[mode].append({"category": question["category"], "metrics": metrics})
            row[mode] = {"top5": ranking, "metrics": metrics}
        before = row["rrf"]["metrics"]["recall@5"]
        after = row["rerank"]["metrics"]["recall@5"]
        changes[f"{before}->{after}"] += 1
        rows.append(row)
        if len(rows) % 15 == 0:
            print(f"{len(rows)}/{len(questions)}", flush=True)

    summaries = {}
    for mode, results in metrics_by_mode.items():
        summaries[mode] = summarize(results, [1, 3, 5])
        evidence = [result["metrics"]["evidence_recall@5"] for result in results]
        evidence = [score for score in evidence if score is not None]
        summaries[mode]["all"]["evidence_recall@5"] = sum(evidence) / len(evidence) if evidence else None
        summaries[mode]["all"]["evidence_recall_denominator"] = len(evidence)
        complete = [result["metrics"]["complete_recall@5"] for result in results]
        summaries[mode]["all"]["complete_recall_hits"] = sum(score == 1 for score in complete)
        summaries[mode]["all"]["complete_recall_denominator"] = sum(score is not None for score in complete)
    write_jsonl(args.output / "rankings.jsonl", rows)
    write_json(args.output / "summary.json", {
        "embedding": EMBEDDING_MODEL, "experiment": "chunk_larger",
        "embedding_snapshot": Path(os.environ["STORYMATE_SNOWFLAKE_MODEL_PATH"]).name
        if os.getenv("STORYMATE_SNOWFLAKE_MODEL_PATH") else None,
        "reranker": retriever.reranker.model_name, "pool_size": retriever.hybrid_pool_size,
        "reranker_snapshot": Path(os.environ["STORYMATE_RERANKER_MODEL_PATH"]).name
        if os.getenv("STORYMATE_RERANKER_MODEL_PATH") else None,
        "per_doc_k": retriever.per_doc_k, "final_k": retriever.final_k,
        "candidate_count_distribution": dict(sorted(pool_counts.items())),
        "primary_hit_counts": {
            mode: sum(row[mode]["metrics"]["recall@5"] for row in rows) for mode in metrics_by_mode
        },
        "primary_hit_transitions": dict(changes), **summaries,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="같은 후보에서 RRF Top-5와 재정렬 Top-5를 비교합니다.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=RESULT_DIR / "paired_rrf_rerank")
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())
