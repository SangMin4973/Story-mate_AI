"""Compare dialogue retrieval on official LongMemEval-S and local story fixtures."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from evaluate_dialogue_memory import generate, numbered_rounds, read_cases, save_rows
from dialogue_memory import (
    ROLES, adjacent_rounds, clarification_evidence, cosine_scores, dialogue_rounds, following_rounds,
    grounded_messages, memory_reply, rank_dialogue_rounds, rank_exchanges, recheck_messages, round_search_keys,
)
from utils import initialize_embeddings, initialize_llm


DATASET_SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"


def sample_questions(dataset, per_type):
    groups = defaultdict(list)
    for item in dataset:
        category = "abstention" if item["question_id"].endswith("_abs") else item["question_type"]
        groups[category].append(item)
    return [
        (category, item) for category, group in sorted(groups.items())
        for item in sorted(group, key=lambda row: hashlib.sha256(row["question_id"].encode()).digest())[:per_type]
    ]


def load_official(path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != DATASET_SHA256:
            raise ValueError("Expected the pinned official LongMemEval-S cleaned dataset")
        source.seek(0)
        return json.load(source)


def public_rounds(case):
    rounds = []
    gold = {"user": set(), "assistant": set()}
    sources = zip(case["haystack_sessions"], case["haystack_dates"], case["haystack_session_ids"], strict=True)
    for history, date, session in sources:
        offset = len(rounds)
        current = dialogue_rounds(history)
        for item in current:
            item.update(round=offset + item["round"], session=session, date=date)
        round_numbers = (item["round"] for item in current for _ in item["messages"])
        labeled_messages = (message for message in history if message["role"] in ROLES)
        for number, message in zip(round_numbers, labeled_messages, strict=True):
            if message.get("has_answer"):
                gold[ROLES[message["role"]]].add(number)
        rounds.extend(current)
    return rounds, gold


def encode_keys(embeddings, all_keys):
    keys = list(dict.fromkeys(all_keys))
    return dict(zip(keys, embeddings.embed_documents(keys), strict=True))


def contexts(rounds, user_keys, exchange_keys, vectors, query):
    user_vectors = [vectors[key] for key in user_keys]
    exchange_vectors = [vectors[key] for key in exchange_keys]
    baseline = rank_dialogue_rounds(rounds, user_vectors, query, top_k=10)
    enriched = rank_exchanges(rounds, cosine_scores(user_vectors, query), cosine_scores(exchange_vectors, query), top_k=10)
    return {
        "baseline": (baseline, adjacent_rounds(rounds, baseline[:3])),
        "follow_user": (baseline, following_rounds(rounds, baseline[:3])),
        "follow_exchange": (enriched, following_rounds(rounds, enriched[:3])),
    }


def benchmark_retrieval(args):
    sampled = sample_questions(load_official(args.input), args.per_type)
    embeddings = initialize_embeddings()
    embeddings.model.max_seq_length = 192
    if os.getenv("STORYMATE_EMBEDDING_DEVICE") == "cuda":
        embeddings.model.half()
    rows = []
    for category, case in sampled:
        rounds, gold = public_rounds(case)
        user_gold = gold["user"] if category != "abstention" else set()
        assistant_gold = gold["assistant"] if category == "single-session-assistant" else set()
        user, exchange = round_search_keys(rounds)
        start = perf_counter()
        vectors = encode_keys(embeddings, [*user, *exchange])
        compared = contexts(rounds, user, exchange, vectors, embeddings.embed_query(case["question"]))
        for variant, (ranked, supplied) in compared.items():
            rank_ids = [item["round"] for item in ranked]
            supplied_ids = [item["round"] for item in supplied]
            rows.append({"id": case["question_id"], "category": category, "variant": variant,
                         "evidence_ids": sorted(user_gold), "ranked_ids": rank_ids, "supplied_ids": supplied_ids,
                         "recall_all_at_5": user_gold <= set(rank_ids[:5]) if user_gold else None,
                         "recall_all_at_10": user_gold <= set(rank_ids) if user_gold else None,
                         "all_supplied": user_gold <= set(supplied_ids) if user_gold else None,
                         "assistant_evidence_ids": sorted(assistant_gold),
                         "assistant_recall_all_at_5": assistant_gold <= set(rank_ids[:5]) if assistant_gold else None})
        save_rows(args.output, rows)
        print(f"LongMemEval-S {len(rows) // 3}: {category} ({len(rounds)} rounds, {perf_counter()-start:.1f} s)", flush=True)


def benchmark_public_qa(args):
    sampled = sample_questions(load_official(args.input), args.per_type)
    picked = {(row["id"], row["variant"]): row["supplied_ids"]
              for line in args.retrieval.read_text(encoding="utf-8").splitlines() if (row := json.loads(line))}
    model = initialize_llm()
    rows = []
    candidate = args.variant or "follow_user"
    for variant in dict.fromkeys(("baseline", candidate)):
        inputs = []
        for category, case in sampled:
            rounds, _ = public_rounds(case)
            selected = [{"round": number, "date": rounds[number - 1]["date"], "messages": [
                {**message, "content": message["content"][:2400]}
                for message in rounds[number - 1]["messages"]
            ]} for number in picked[case["question_id"], variant]]
            query = f"Current date: {case['question_date']}\n{case['question']}"
            prompt = grounded_messages("the assistant", query, selected)
            prompt[0].content += "\nUse the same 근거: and 답변: headings, but write the answer itself in English."
            inputs.append((category, case, query, rounds, selected, prompt))
        outputs = generate(model, [prompt for *_, prompt in inputs], args.batch_size, f"public QA: {variant}")
        recheck = []
        for (category, case, query, rounds, selected, _), output in zip(inputs, outputs, strict=True):
            answer, evidence = memory_reply(output, selected)
            row = {"id": case["question_id"], "category": category, "variant": variant, "round_ids": [r["round"] for r in selected],
                   "question": case["question"], "reference": case["answer"], "answer": answer, "output": output}
            rows.append(row)
            if evidence:
                excerpts = clarification_evidence(rounds, evidence)
                row["reviewed_ids"] = [item["round"] for item in excerpts]
                recheck.append((row, recheck_messages(query, rounds, selected, evidence, language="English")))
        if recheck:
            answers = generate(model, [prompt for _, prompt in recheck], args.batch_size, f"public QA recheck: {variant}")
            for (row, _), answer in zip(recheck, answers, strict=True):
                row["rechecked"] = answer
        save_rows(args.output, rows)
    for kind in ("original", "reviewed"):
        hypotheses = []
        for row in rows:
            if row["variant"] != ("baseline" if kind == "original" else candidate):
                continue
            answer = row.get("rechecked", "") if kind == "reviewed" else ""
            answer = answer or row["answer"]
            if not answer or answer.upper().rstrip(".!? ") == "UNKNOWN":
                answer = "I could not verify that from the conversation."
            hypotheses.append({"question_id": row["id"], "hypothesis": answer})
        save_rows(args.output.with_suffix(f".{kind}.jsonl"), hypotheses)


def benchmark_local(args):
    cases = read_cases(args.input)
    items = []
    for case in cases:
        rounds = numbered_rounds(case, range(1, len(case["rounds"]) + 1))
        user, exchange = round_search_keys(rounds)
        items.append((case, rounds, user, exchange))
    embeddings = initialize_embeddings()
    keys = [key for _, _, user, exchange in items for key in (*user, *exchange)]
    vectors = encode_keys(embeddings, keys)
    picked = [contexts(rounds, user, exchange, vectors, embeddings.embed_query(case["query"]))
              for case, rounds, user, exchange in items]
    model = initialize_llm()
    rows = []
    variant_names = ("baseline", "follow_user", "follow_exchange")
    if args.variant:
        variant_names = (args.variant,)
    for variant in variant_names:
        selected = [variants[variant][1] for variants in picked]
        prompts = [grounded_messages("김첨지", case["query"], records)
                   for case, records in zip(cases, selected, strict=True)]
        outputs = generate(model, prompts, args.batch_size, variant)
        rerender = []
        for (case, rounds, _, _), records, output in zip(items, selected, outputs, strict=True):
            answer, evidence = memory_reply(output, records)
            row = {"id": case["id"], "category": case["category"], "variant": variant,
                   "round_ids": [item["round"] for item in records], "gold_ids": case["gold"],
                   "evidence_ids": [item["round"] for item in evidence], "answer": answer, "output": output}
            rows.append(row)
            if evidence and case["category"] not in ("general", "mixed"):
                excerpts = clarification_evidence(rounds, evidence)
                row["reviewed_ids"] = [item["round"] for item in excerpts]
                rerender.append((row, recheck_messages(case["query"], rounds, records, evidence)))
        if rerender:
            concise = generate(model, [prompt for _, prompt in rerender], args.batch_size, f"{variant}: cite then answer")
            for (row, _), answer in zip(rerender, concise, strict=True):
                row["rechecked"] = answer
        save_rows(args.output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("longmemeval", "longmemeval-qa", "local"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-type", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--variant", choices=("baseline", "follow_user", "follow_exchange"))
    parser.add_argument("--retrieval", type=Path, help="Ranked contexts recorded by the longmemeval suite")
    args = parser.parse_args()
    if args.per_type < 1 or args.batch_size < 1:
        parser.error("Sampling and batch sizes must be positive")
    if args.suite == "longmemeval":
        benchmark_retrieval(args)
    elif args.suite == "longmemeval-qa":
        if not args.retrieval:
            parser.error("--retrieval is required for longmemeval-qa")
        benchmark_public_qa(args)
    else:
        benchmark_local(args)


if __name__ == "__main__":
    main()
