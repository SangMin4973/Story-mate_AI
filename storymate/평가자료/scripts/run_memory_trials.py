"""Paired memory reading trials over a pinned public split and StoryMate fixtures."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from langchain_core.messages import HumanMessage, SystemMessage

from evaluate_dialogue_memory import EVAL_DIR, generate, numbered_rounds, read_cases, save_rows
from evaluate_memory_benchmark import load_official, public_rounds, sample_questions
from dialogue_memory import (
    adjacent_rounds, cosine_scores, grounded_messages, memory_reply, prompt_records, rank_dialogue_rounds,
    rank_exchanges, recheck_messages, round_search_keys,
)
from memory_recovery import (
    exact_span, extract_span_prompt, fused_rank, lexical_rank, normalize, span_confirmed, verify_span_prompt, wide_context,
)
from utils import initialize_embeddings, initialize_llm


def cite_and_answer(query, records, language, *, quoted, draft=None, compact=False):
    instructions = (
        "Read the conversation records and answer the current question. In the records, user is the person asking "
        "now and assistant is the one they are addressing. Match the people, object, event, location and timeframe "
        "actually asked about. Check whether a later record replaces an earlier value. Give all requested details, "
        "including qualifying words like inside, underneath or early, and keep units. For a relative time question "
        "use the supplied reference date. For a count or comparison, combine the relevant records. "
        "If the exact event or detail is missing, or the question presupposes something different from the record, "
        "return UNKNOWN. Never fill missing facts with general knowledge. For preferences give one concrete suggestion "
        "using the recorded preference. For other questions answer briefly; leave out unrelated details and pronouns "
        "when the speaker is already clear. "
    )
    if compact:
        instructions += (
            'Output a single-line JSON object with no commentary: {"answer":"short answer",'
            '"evidence":[[2,"user","exact words"]]}. Put the answer first. Cite the most relevant exact fragment '
            'from at most two messages. Each quote should be short. When evidence is missing use '
            '{"answer":"UNKNOWN","evidence":[]}. '
        )
    elif quoted:
        instructions += (
            'Return one JSON object with "evidence" and "answer". Evidence is an array of objects with "round" '
            '(integer), "role" (user or assistant), and "quote" (a short exact substring of that message). '
            'Put up to three supporting quotes before the answer, and use [] for missing evidence. '
        )
    else:
        instructions += "Write only the final answer. "
    if draft is not None:
        instructions += (
            "Treat the draft as an unverified candidate. Keep a correct value in the draft if the record supports it. "
            "Fix a wrong referent, add missing requested attributes, and replace unsupported facts with UNKNOWN. "
        )
    data = json.dumps(prompt_records(records), ensure_ascii=False, separators=(",", ":"))
    prior = "" if draft is None else f"\n\nUnverified draft:\n{json.dumps(draft, ensure_ascii=False)}"
    return [SystemMessage(content=instructions + f"Write the answer in {language}."),
            HumanMessage(content=f"Current question:\n{query}\n\nConversation in chronological order:\n{data}{prior}")]


def parse_quoted(output, records):
    try:
        start, end = output.index("{"), output.rindex("}")
        payload = json.loads(output[start:end + 1])
    except (ValueError, TypeError):
        return "", [], []
    if not isinstance(payload, dict):
        return "", [], []
    answer = payload.get("answer")
    citations = payload.get("evidence")
    if not isinstance(answer, str) or not isinstance(citations, list):
        return "", [], []
    available = {(r["round"], m["role"]): normalize(m["content"]) for r in records for m in r["messages"]}
    ids = []
    validated = []
    for cite in citations:
        if isinstance(cite, dict):
            number, role, excerpt = cite.get("round"), cite.get("role"), cite.get("quote")
        elif isinstance(cite, list) and len(cite) == 3:
            number, role, excerpt = cite
        else:
            continue
        if isinstance(number, int) and isinstance(role, str) and isinstance(excerpt, str):
            fragment = normalize(excerpt)
            if len(fragment) >= 3 and fragment in available.get((number, role), ""):
                ids.append(number)
                validated.append(excerpt)
    return answer.strip(), sorted(set(ids)), validated


def literal_support(answer, quotes):
    def fold(text):
        return re.sub(r"[^\w]", "", text.casefold(), flags=re.UNICODE)
    core = fold(answer)
    return bool(core and core != "unknown" and any(core in fold(quote) for quote in quotes))


def linked_context(rounds, ranking, *, anchors=5, budget=8):
    selected = dict.fromkeys(ranking[:anchors])
    for number in ranking[:anchors]:
        for neighbor in (number - 1, number + 1):
            if len(selected) >= budget:
                break
            if 1 <= neighbor <= len(rounds) and rounds[neighbor - 1].get("session") == rounds[number - 1].get("session"):
                selected[neighbor] = None
    for number in ranking:
        if len(selected) >= budget:
            break
        selected[number] = None
    return [rounds[number - 1] for number in sorted(selected)]


def concentrate(text, query, limit=650):
    """Bound the prompt and prefer a verbatim window near specific query words."""
    if len(text) <= limit:
        return text
    words = set(re.findall(r"\b[a-z0-9]{4,}\b", query.casefold())) - {
        "about", "conversation", "could", "current", "date", "from", "have", "mentioned", "that", "their",
        "there", "these", "this", "what", "when", "where", "which", "were", "would", "your",
    }
    matches = list(re.finditer(r"\b[a-z0-9]{4,}\b", text.casefold()))
    hits = [match.start() for match in matches if match.group() in words]
    starts = [0, len(text) - limit, *(min(len(text) - limit, max(0, hit - limit // 3)) for hit in hits)]
    start = max(starts, key=lambda pos: sum(pos <= hit < pos + limit for hit in hits))
    return text[start:start + limit]


def public_data(output_dir, dataset, split, sample_size):
    offset = 0 if split == "development" else 4
    per_type = defaultdict(list)
    for category, case in sample_questions(load_official(dataset), offset + sample_size):
        per_type[category].append(case)
    retrieval = {(row["id"], row["variant"]): row for row in read_lines(output_dir / "longmemeval_s_stratified_retrieval.jsonl")}
    fusion_path = output_dir / "memory_trials_retrieval.jsonl"
    fusion = {row["id"]: row["ranked"]["exchange_lexical_fusion"] for row in read_lines(fusion_path)} if fusion_path.exists() else {}
    records = []
    for category, cases in per_type.items():
        for case in cases[offset:]:
            rounds, truth = public_rounds(case)
            case_id = case["question_id"]
            row = retrieval[case_id, "baseline"]
            assistant = retrieval[case_id, "follow_exchange"]
            def clipped(source):
                return [{**r, "messages": [{**m, "content": concentrate(m["content"], case["question"])}
                                              for m in r["messages"]]} for r in source]
            base_rounds = [rounds[index - 1] for index in row["supplied_ids"]]
            baseline = [{**r, "messages": [{**m, "content": m["content"][:1000]} for m in r["messages"]]} for r in base_rounds]
            narrowed = clipped(base_rounds)
            widened = clipped(wide_context(rounds, row["ranked_ids"]))
            hybrid = clipped(wide_context(rounds, [*row["ranked_ids"][:4], *[i for i in assistant["ranked_ids"] if i not in row["ranked_ids"][:4]][:3]]))
            fused = clipped(wide_context(rounds, fusion.get(case_id, row["ranked_ids"])))
            records.append({"id": case_id, "category": category, "language": "English", "query": f"Current date: {case['question_date']}\n{case['question']}",
                            "reference": case["answer"], "history": rounds, "baseline": baseline, "narrow": narrowed, "wide": widened,
                            "hybrid": hybrid, "fused": fused, "gold": sorted(truth["user"] | truth["assistant"])})
    return records


def local_data(path):
    cases = [case for case in read_cases(path) if case["category"] not in ("general", "mixed")]
    embeddings = initialize_embeddings()
    prepared = [(case, numbered_rounds(case, range(1, len(case["rounds"]) + 1))) for case in cases]
    keys = list(dict.fromkeys(key for _, rounds in prepared for pool in round_search_keys(rounds) for key in pool))
    vectors = dict(zip(keys, embeddings.embed_documents(keys), strict=True))
    records = []
    for case, rounds in prepared:
        users, exchanges = round_search_keys(rounds)
        user_vectors = [vectors[key] for key in users]
        query_vector = embeddings.embed_query(case["query"])
        ranking = rank_dialogue_rounds(rounds, user_vectors, query_vector, top_k=10)
        narrow = adjacent_rounds(rounds, ranking[:3])
        wide = wide_context(rounds, [r["round"] for r in ranking])
        exchange_ranking = rank_exchanges(rounds, cosine_scores(user_vectors, query_vector),
                                          cosine_scores([vectors[key] for key in exchanges], query_vector), top_k=10)
        lexical = lexical_rank(exchanges, rounds, case["query"])
        fused = wide_context(rounds, fused_rank((1, [r["round"] for r in exchange_ranking]), (0.65, lexical)))
        records.append({"id": case["id"], "category": case["category"], "language": "Korean", "query": case["query"],
                        "reference": case["rubric"], "history": rounds, "narrow": narrow, "wide": wide,
                        "hybrid": wide, "fused": fused, "gold": case["gold"]})
    return records


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def retrieval_sweep(dataset, output):
    suite = EVAL_DIR / "results" / "dialogue_memory"
    source = {(r["id"], r["variant"]): r for r in read_lines(suite / "longmemeval_s_stratified_retrieval.jsonl")}
    rows = []
    offsets = defaultdict(int)
    for category, case in sample_questions(load_official(dataset), 12):
        rounds, marked = public_rounds(case)
        case_id = case["question_id"]
        dense = source[case_id, "baseline"]["ranked_ids"]
        exchange = source[case_id, "follow_exchange"]["ranked_ids"]
        original, combined = round_search_keys(rounds)
        query = case["question"]
        user_lexical = lexical_rank(original, rounds, query)
        exchange_lexical = lexical_rank(combined, rounds, query)
        rankings = {"dense": dense, "exchange": exchange, "lexical_user": user_lexical, "lexical_exchange": exchange_lexical,
                    "dense_lexical": fused_rank((1, dense), (0.65, user_lexical)),
                    "exchange_lexical_fusion": fused_rank((1, exchange), (0.65, exchange_lexical)),
                    "three_way": fused_rank((1, dense), (0.5, exchange), (0.65, exchange_lexical))}
        gold = sorted(marked["user"] | marked["assistant"]) if category != "abstention" else []
        rows.append({"id": case_id, "category": category, "gold": gold, "ranked": rankings,
                     "split": "development" if offsets[category] < 4 else "heldout"})
        offsets[category] += 1
    save_rows(output, rows)


def link_sweep(dataset, output):
    suite = EVAL_DIR / "results" / "dialogue_memory"
    source = {r["id"]: r for r in read_lines(suite / "memory_trials_retrieval.jsonl")}
    rows = []
    for _, case in sample_questions(load_official(dataset), 12):
        rounds, _ = public_rounds(case)
        result = source[case["question_id"]]
        dense = result["ranked"]["dense"]
        fused = result["ranked"]["exchange_lexical_fusion"]
        variants = {"dense8": dense[:8], "fused8": fused[:8]}
        for name, rank in (("dense", dense), ("fused", fused)):
            for n in (3, 4, 5):
                records = linked_context(rounds, rank, anchors=n, budget=8)
                variants[f"{name}_linked_{n}"] = [r["round"] for r in records]
        rows.append({"id": result["id"], "category": result["category"], "split": result["split"],
                     "gold": result["gold"], "selected": variants})
    save_rows(output, rows)


def run_trials(model, cases, variants, output, batch_size, drafts):
    rows = []
    for variant in variants:
        if variant == "baseline":
            prompts = []
            for case in cases:
                english = case["language"] == "English"
                baseline = case.get("baseline", case["narrow"])
                prompt = grounded_messages("the assistant" if english else "김첨지", case["query"], baseline)
                if english:
                    prompt[0].content += "\nUse the same 근거: and 답변: headings, but write the answer itself in English."
                prompts.append(prompt)
            first = generate(model, prompts, batch_size, variant)
            pending = []
            for output_text, case in zip(first, cases, strict=True):
                baseline = case.get("baseline", case["narrow"])
                answer, evidence = memory_reply(output_text, baseline)
                row = make_row(case, variant, baseline, answer, output_text, [r["round"] for r in evidence])
                rows.append(row)
                if answer and evidence:
                    pending.append((row, recheck_messages(case["query"], case["history"], baseline, evidence,
                                                           language=case["language"])))
            save_rows(output, rows)
            second = generate(model, [messages for _, messages in pending], batch_size, "baseline review")
            for (row, _), answer in zip(pending, second, strict=True):
                row["answer"] = answer or row["answer"]
            drafts.update({row["id"]: row["answer"] for row in rows if row["variant"] == "baseline"})
        else:
            compact = variant.startswith("short_")
            reviewed = variant.startswith(("review_", "short_review_"))
            quoted = compact or reviewed or variant.startswith("quote_")
            scope = variant.split("_")[-1]
            extractive = variant.startswith("span_")
            prompts = [extract_span_prompt(c["query"], c[scope], c["language"]) if extractive else
                       cite_and_answer(c["query"], c[scope], c["language"], quoted=quoted,
                                       draft=drafts[c["id"]] if reviewed else None, compact=compact) for c in cases]
            reader = model.model_copy(update={"max_new_tokens": 64}) if extractive else model
            pending = []
            for start in range(0, len(cases), batch_size):
                batch = cases[start:start + batch_size]
                results = reader.generate_answers(prompts[start:start + batch_size])
                for c, output_text in zip(batch, results, strict=True):
                    answer, evidence, quotes = parse_quoted(output_text, c[scope]) if quoted else (output_text.strip(), [], [])
                    if extractive:
                        answer, evidence = exact_span(output_text, c[scope])
                    row = make_row(c, variant, c[scope], answer if not quoted or evidence else "", output_text, evidence)
                    if quoted:
                        row["unvalidated_answer"] = answer
                        row["literal_support"] = literal_support(answer, quotes)
                    rows.append(row)
                    if extractive and answer:
                        sources = [record for record in c[scope] if record["round"] in evidence]
                        pending.append((row, verify_span_prompt(c["query"], answer, sources)))
                save_rows(output, rows)
                print(f"{variant}: {start + len(batch)}/{len(cases)}", flush=True)
            if pending:
                verifier = model.model_copy(update={"max_new_tokens": 12})
                verdicts = generate(verifier, [prompt for _, prompt in pending], batch_size, f"{variant}: verify")
                for (row, _), verdict in zip(pending, verdicts, strict=True):
                    row["verified"] = span_confirmed(verdict)
        save_rows(output, rows)


def reverify_trials(model, cases, input_path, output, batch_size):
    by_id = {case["id"]: case for case in cases}
    rows = [r for r in read_lines(input_path) if r["variant"] == "span_fused" and r["answer"]]
    prompts = []
    for row in rows:
        case = by_id[row["id"]]
        records = case["fused"]
        if [record["round"] for record in records] != row["rounds"]:
            raise ValueError(f"The candidate evidence pool changed: {row['id']}")
        prompts.append(verify_span_prompt(case["query"], row["answer"], records))
    model = model.model_copy(update={"max_new_tokens": 12})
    verdicts = generate(model, prompts, batch_size, "full-context verification")
    for row, verdict in zip(rows, verdicts, strict=True):
        row["full_context_verified"] = span_confirmed(verdict)
    save_rows(output, rows)


def make_row(case, variant, records, answer, output, evidence):
    return {"id": case["id"], "language": case["language"], "category": case["category"], "variant": variant,
            "query": case["query"], "reference": case["reference"], "answer": answer, "output": output,
            "rounds": [record["round"] for record in records], "evidence": evidence, "gold": case["gold"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(".benchmark-cache/longmemeval_s_cleaned.json"))
    parser.add_argument("--local", type=Path, action="append", default=[])
    parser.add_argument("--public", choices=("development", "heldout"))
    parser.add_argument("--public-per-type", type=int, default=4)
    parser.add_argument("--variants", nargs="+", choices=("baseline", "direct_narrow", "direct_wide", "direct_fused",
                                                          "quote_narrow", "quote_wide", "quote_hybrid", "quote_fused",
                                                          "review_narrow", "review_fused", "short_narrow", "short_fused",
                                                          "short_review_narrow", "short_review_fused", "span_narrow", "span_fused"))
    parser.add_argument("--drafts", type=Path, help="JSONL of preexisting {id, answer} drafts")
    parser.add_argument("--case-ids", nargs="+")
    parser.add_argument("--retrieval-sweep", action="store_true")
    parser.add_argument("--link-sweep", action="store_true")
    parser.add_argument("--reverify-input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=5)
    args = parser.parse_args()
    if args.retrieval_sweep:
        retrieval_sweep(args.dataset, args.output)
        return
    if args.link_sweep:
        link_sweep(args.dataset, args.output)
        return
    records = [record for path in args.local for record in local_data(path)]
    if args.public:
        if not 1 <= args.public_per_type <= (4 if args.public == "development" else 8):
            parser.error("Public sample size exceeds the selected split")
        records.extend(public_data(EVAL_DIR / "results" / "dialogue_memory", args.dataset, args.public, args.public_per_type))
    if args.case_ids:
        ids = set(args.case_ids)
        records = [record for record in records if record["id"] in ids]
        if {record["id"] for record in records} != ids:
            parser.error("A selected case ID was absent from the requested split")
    if not records or args.batch_size < 1 or (not args.variants and not args.reverify_input):
        parser.error("Supply at least one dataset, a positive batch size and one or more variants")
    if args.reverify_input:
        reverify_trials(initialize_llm(), records, args.reverify_input, args.output, args.batch_size)
        return
    drafts = {row["id"]: row["answer"] for row in read_lines(args.drafts)} if args.drafts else {}
    run_trials(initialize_llm(), records, args.variants, args.output, args.batch_size, drafts)


if __name__ == "__main__":
    main()
