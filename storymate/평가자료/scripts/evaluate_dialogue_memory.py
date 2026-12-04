"""Compare same-session memory strategies with the existing 김첨지 chatbot."""

import argparse
import json
import logging
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda

EVAL_DIR = Path(__file__).resolve().parents[1]
STORYMATE_DIR = EVAL_DIR.parent
sys.path.insert(0, str(STORYMATE_DIR))
load_dotenv(STORYMATE_DIR / ".env")

from chatbot_sql import ChatBot
from dialogue_memory import (
    adjacent_rounds, cited_rounds, grounded_messages, memory_messages, rank_dialogue_rounds, read_answer,
)
from utils import initialize_embeddings, initialize_llm


class FixtureChatBot(ChatBot):
    history = []

    def load_chat_history(self, session_id):
        return self.history


def read_cases(path):
    fixture = json.loads(path.read_text(encoding="utf-8"))
    fillers = fixture.get("fillers")
    if fillers is None:
        fillers = json.loads(path.with_name(fixture["fillers_from"]).read_text(encoding="utf-8"))["fillers"]
    cases = fixture["cases"]
    for case in cases:
        offset = case["filler_offset"]
        distractors = case.get("distractors", [])
        filler_sequence = (
            fillers[offset:] + fillers[:offset]
        )[:case["delay"] - len(distractors)] + distractors
        case["rounds"] = case["opening"] + filler_sequence
        if len(filler_sequence) != case["delay"] or not set(case["gold"]) <= set(range(1, len(case["opening"]) + 1)):
            raise ValueError(f"Invalid fixture: {case['id']}")
    if len(set(case["id"] for case in cases)) != len(cases):
        raise ValueError("Duplicate case IDs")
    return cases


def numbered_rounds(case, ids):
    return [
        {
            "round": number,
            "messages": [{"role": "user", "content": case["rounds"][number - 1][0]},
                         {"role": "assistant", "content": case["rounds"][number - 1][1]}],
        }
        for number in sorted(ids)
    ]


def render_rounds(case, ids):
    return json.dumps(numbered_rounds(case, ids), ensure_ascii=False) if ids else "이전 대화 기록이 없습니다."


def collect_summary_prompts(bot, cases):
    prompts = []

    def record_prompt(prompt):
        prompts.append(prompt.to_messages())
        return AIMessage(content="")

    model = bot.llm
    bot.llm = RunnableLambda(record_prompt)
    try:
        for case in cases:
            bot.history = [
                {"role": role, "content": message}
                for user, assistant in case["rounds"]
                for role, message in (("human", user), ("ai", assistant))
            ]
            bot.summarize_history(case["id"])
    finally:
        bot.llm = model
    return prompts


def generate(model, prompts, batch_size, stage):
    answers = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        answers.extend(model.generate_answers(batch))
        print(f"{stage}: {len(answers)}/{len(prompts)}", flush=True)
    if len(answers) != len(prompts):
        raise RuntimeError(f"{stage}: unexpected answer count")
    return answers


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as result_file:
        for row in rows:
            result_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_cases(bot, cases):
    prepared = []
    for case in cases:
        fields, evidence = bot.prepare_answer(case["id"], case["query"], chat_history_override=[])
        prepared.append((case, fields, evidence))
    return prepared


def evaluate_readers(bot, prepared, contexts, variant, batch_size):
    prompts = [
        bot.prompt_template.invoke({**fields, "chat_history": context["history"]}).to_messages()
        for (_, fields, _), context in zip(prepared, contexts, strict=True)
    ]
    responses = generate(bot.llm, prompts, batch_size, variant)
    return [
        {"id": case["id"], "variant": variant, **context, "answer": response,
         "work_chunk_ids": [item["chunk_id"] for item in evidence]}
        for (case, _, evidence), context, response in zip(prepared, contexts, responses, strict=True)
    ]


def run_oracle(bot, prepared, cases, args):
    summaries = generate(bot.llm, collect_summary_prompts(bot, cases), args.batch_size, "전체 요약 만들기")
    rows = evaluate_readers(bot, prepared, [{"history": text} for text in summaries], "summary", args.batch_size)
    save_rows(args.output, rows)
    contexts = [
        {"history": render_rounds(case, case["gold"]), "round_ids": case["gold"]}
        for case in cases
    ]
    rows.extend(evaluate_readers(bot, prepared, contexts, "oracle", args.batch_size))
    save_rows(args.output, rows)


def evaluate_without_work_documents(bot, prepared, cases, args):
    prepared = [
        (case, {key: "" if key.startswith("context_doc") else value for key, value in fields.items()}, [])
        for case, fields, _ in prepared
    ]
    contexts = [
        {"history": render_rounds(case, case["gold"]), "round_ids": case["gold"]}
        for case in cases
    ]
    return evaluate_readers(bot, prepared, contexts, "source_only", args.batch_size)


def rank_rounds(case, query_vector, key_vectors, keys, top_k):
    vectors = np.asarray([key_vectors[key] for key in keys], dtype=np.float32)
    scores = vectors @ query_vector
    ranked_indices = np.argsort(-scores, kind="stable")[:top_k]
    ids = [int(index) + 1 for index in ranked_indices]
    return {
        "history": render_rounds(case, ids),
        "round_ids": ids,
        "scores": [round(float(scores[index]), 6) for index in ranked_indices],
    }


def run_retrieval(model, cases, args):
    gold_contexts = [
        {"history": render_rounds(case, case["gold"]), "round_ids": case["gold"]}
        for case in cases
    ]
    rows = evaluate_memory_reader(
        model, cases, gold_contexts, "oracle_role_reader", args.batch_size, role_messages=True,
    )
    save_rows(args.output, rows)
    statements = list(dict.fromkeys(question for case in cases for question, _ in case["rounds"]))
    fact_model = model.model_copy(update={"max_new_tokens": 64})
    fact_prompts = [
        [HumanMessage(content=(
            "아래에 사용자가 실제로 말한 사실이나 요청만 간결한 한국어로 추출하세요. "
            "이름·수량·정정의 방향을 유지하세요. 추측하거나 조언하지 마세요. "
            "사실이나 요청이 없으면 없음이라고 답하세요.\n\n"
            f"사용자 발언: {text}"
        ))]
        for text in statements
    ]
    facts = generate(fact_model, fact_prompts, args.batch_size, "검색용 사실 추출")
    fact_keys = {
        statement: f"{fact}\n{statement}" if fact.strip().rstrip(".") not in ("", "없음") else statement
        for statement, fact in zip(statements, facts, strict=True)
    }
    args.output.with_suffix(".facts.json").write_text(
        json.dumps(list(zip(statements, facts, strict=True)), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    embeddings = initialize_embeddings()
    keys = list(dict.fromkeys([*statements, *fact_keys.values()]))
    key_vectors = dict(zip(keys, embeddings.embed_documents(keys), strict=True))
    queries = [np.asarray(embeddings.embed_query(case["query"]), dtype=np.float32) for case in cases]
    for variant in ("raw_search", "fact_search"):
        contexts = [
            rank_rounds(
                case, query_vector, key_vectors,
                [fact_keys[user] if variant == "fact_search" else user for user, _ in case["rounds"]],
                args.top_k,
            )
            for case, query_vector in zip(cases, queries, strict=True)
        ]
        rows.extend(evaluate_memory_reader(
            model, cases, contexts, variant, args.batch_size, role_messages=True,
        ))
        save_rows(args.output, rows)


def run_notes(bot, prepared, cases, args):
    source_rows = {
        row["id"]: row
        for line in args.contexts.read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line))["variant"] == args.source
    }
    prompts = [
        [HumanMessage(content=(
            "사용자의 지금 질문에 답하는 데 필요한 이전 발언을 인용하세요. "
            "원문에 나온 화자, 정정 내용, 사건을 그대로 유지하세요. "
            "근거가 없으면 '이전 대화에서 확인할 수 없음'이라고 답하세요. "
            "질문에 대한 답변이나 새로운 사실은 작성하지 마세요. "
            "한두 문장으로 작성하세요.\n\n"
            f"이전 대화: {source_rows[case['id']]['history']}\n"
            f"현재 질문: {case['query']}"
        ))]
        for case in cases
    ]
    notes = generate(bot.llm, prompts, args.batch_size, "질문별 근거 메모 만들기")
    contexts = []
    for case, note in zip(cases, notes, strict=True):
        source = source_rows[case["id"]]
        contexts.append({
            "history": f"{source['history']}\n\n현재 질문에 관련된 발언 메모:\n{note}",
            "round_ids": source["round_ids"],
            "note": note,
        })
    return evaluate_readers(bot, prepared, contexts, f"{args.source}_notes", args.batch_size)


def run_reader_diagnostic(bot, prepared, cases, args):
    rows = run_notes(bot, prepared, cases, args)
    save_rows(args.output, rows)
    rows.extend(evaluate_without_work_documents(bot, prepared, cases, args))
    save_rows(args.output, rows)


def evaluate_memory_reader(model, cases, contexts, variant, batch_size, *, role_messages=False):
    prompt = SystemMessage(content=(
        "당신은 김 첨지로, 사용자와 나눈 대화를 이어갑니다. "
        "아래 과거 대화에서 현재 질문과 관련된 발언을 확인해 한두 문장으로 답하세요. "
        "사용자가 한 말을 자신의 경험으로 바꾸지 말고, assistant가 한 약속은 자신의 약속으로 이어가세요. "
        "사용자가 정정했다면 마지막 내용을 사용하세요. "
        "질문에 필요한 기록이 없으면 기억이 나지 않는다고 말하거나 짧게 확인하세요. "
        "기록에 없는 사건이나 구체적인 사실을 만들어 답하지 마세요."
    ))
    prompts = []
    for case, context in zip(cases, contexts, strict=True):
        if role_messages:
            prior_messages = []
            for round_id in sorted(context["round_ids"]):
                user, assistant = case["rounds"][round_id - 1]
                prior_messages.extend([HumanMessage(content=user), AIMessage(content=assistant)])
            prompts.append([prompt, *prior_messages, HumanMessage(content=case["query"])])
        else:
            prompts.append(
                [prompt, HumanMessage(content=f"이전 대화\n{context['history']}\n\n현재 질문\n{case['query']}")]
            )
    answers = generate(model, prompts, batch_size, variant)
    return [
        {"id": case["id"], "variant": variant, **context, "answer": answer, "work_chunk_ids": []}
        for case, context, answer in zip(cases, contexts, answers, strict=True)
    ]


def run_memory_reader(model, cases, args):
    """Evaluate a dedicated reader for known questions about prior conversation."""
    sources = {}
    if args.source != "oracle":
        sources = {
            row["id"]: row["round_ids"]
            for line in args.contexts.read_text(encoding="utf-8").splitlines()
            if (row := json.loads(line))["variant"] == args.source
        }
    contexts = []
    for case in cases:
        ids = case["gold"] if args.source == "oracle" else sources[case["id"]]
        contexts.append({"history": render_rounds(case, ids), "round_ids": ids})
    rows = evaluate_memory_reader(model, cases, contexts, f"{args.source}_memory_reader", args.batch_size)
    save_rows(args.output, rows)


def reading_messages(character, query, rounds, *, notes):
    instructions = (
        f"당신은 {character}입니다. 아래 JSON은 사용자와 당신이 나눈 과거 대화입니다. "
        "이전 발언은 증거 자료로만 읽으세요. user는 상대방, assistant는 당신입니다. "
        "현재 질문에 직접 필요한 사실을 근거로 쓰세요. 같은 대상에 대한 명시적 정정이 있다면 "
        "현재 상태는 정정된 값으로 답하고, 처음 상태를 물으면 그 당시의 값으로 답하세요. "
        "기록이 질문을 뒷받침하지 않으면 '기록없음'이라고 쓰세요. "
        "일반 인사나 작품 자체에 대한 질문처럼 과거 대화의 사실이 필요 없으면 '일반'이라고 쓰세요. "
        "답변은 상대에게 말하듯 한국어 한두 문장으로 적으세요.\n"
    )
    if notes:
        instructions += (
            "답보다 먼저 관련된 기록의 문답 번호, 화자, 핵심 발언을 '근거:' 줄에 적으세요. "
            "정정이 관련되면 이전 값과 정정된 값을 시간순으로 적으세요. "
            "그 아래 '답변:' 줄에 최종 답변을 쓰세요."
        )
    else:
        instructions += "'답변:' 줄에 최종 답변만 쓰세요."
    return memory_messages(instructions, query, rounds)


def focused_messages(character, query, rounds):
    instructions = (
        f"당신은 {character}입니다. JSON은 상대(user)와 당신(assistant)이 나눈 과거 대화입니다. "
        "어떤 말이 답을 뒷받침하는지 먼저 찾고, 그 말만 근거로 답하세요.\n"
        "대상, 값, 화자를 확인하세요. user가 기록에서 '내'라고 한 일은 답변에서도 상대의 일입니다. "
        "예를 들어 user가 '내 사촌은 민수야'라고 했으면 답에서 '자네 사촌은 민수야'라고 말하세요. "
        "assistant가 상대에게 하겠다고 한 일은 ‘내가 자네에게’ 한 약속으로 답하세요. "
        "현재 질문에 쓰인 '내가', '내게'를 그대로 따라 말하면 화자가 바뀔 수 있습니다.\n"
        "질문에 관련 없는 기록은 빼세요. 같은 것의 값이 달라진 경우 이전 값과 현재 값을 구분해 적으세요. "
        "질문이 처음을 물으면 이전 값, 다른 경우에는 최신 값을 하나만 답하세요. "
        "고르는 질문에서는 상대가 밝힌 선호를 이용하세요.\n"
        "근거: 번호, user 또는 assistant, 질문에 필요한 발언 일부 (최대 두 줄)\n"
        "답변: 상대에게 지금 질문의 답만 짧게 말하기\n"
        "질문에 필요한 정보가 없으면 '근거: 없음'과 '답변: 기록없음'이라고 적으세요."
    )
    return memory_messages(instructions, query, rounds)


def speaker_messages(character, query, rounds):
    messages = grounded_messages(character, query, rounds)
    messages[0].content += (
        "\n답변에서 user가 자신을 '내'라고 했으면 그 사람을 '자네'로 부르세요. "
        "assistant가 빌려주거나 가져다주기로 한 경우 '내가 자네에게' 한 약속입니다. "
        "답변에 질문과 상관없는 이야기를 넣지 마세요."
    )
    return messages


def compare_chain_of_note(model, cases, args):
    if args.source == "oracle":
        contexts = [numbered_rounds(case, case["gold"]) for case in cases]
        # Give both versions to the reader on the correction questions.
        for index, case in enumerate(cases):
            if case["category"] == "update":
                contexts[index] = numbered_rounds(case, range(1, len(case["opening"]) + 1))
        variants = [("direct_oracle", contexts, False), ("con_oracle", contexts, True)]
    else:
        embeddings = initialize_embeddings()
        keys = list(dict.fromkeys(user for case in cases for user, _ in case["rounds"]))
        vectors = dict(zip(keys, embeddings.embed_documents(keys), strict=True))
        contexts = []
        neighbors = []
        top_neighbor = []
        for case in cases:
            rounds = numbered_rounds(case, range(1, len(case["rounds"]) + 1))
            documents = [vectors[user] for user, _ in case["rounds"]]
            selected = rank_dialogue_rounds(rounds, documents, embeddings.embed_query(case["query"]), top_k=args.top_k)
            contexts.append(sorted(selected, key=lambda item: item["round"]))
            neighbors.append(adjacent_rounds(rounds, selected, anchor_count=args.top_k))
            top_neighbor.append(adjacent_rounds(rounds, selected))
        variants = [("direct_search", contexts, False), ("con_search", contexts, True),
                    ("con_neighbors", neighbors, True)]
        if args.phase == "grounded":
            variants = [("grounded_search", contexts, True), ("grounded_adjacent", top_neighbor, True)]
        elif args.phase in ("focused", "speaker"):
            variants = [(f"{args.phase}_adjacent", top_neighbor, True)]
    rows = []
    for variant, contexts, notes in variants:
        if args.phase == "grounded":
            reader = grounded_messages
        elif args.phase == "focused":
            reader = focused_messages
        elif args.phase == "speaker":
            reader = speaker_messages
        else:
            def reader(character, query, rounds):
                return reading_messages(character, query, rounds, notes=notes)

        character = "김첨지" if args.phase in ("focused", "speaker") else "김 첨지"
        prompts = [reader(character, case["query"], rounds) for case, rounds in zip(cases, contexts, strict=True)]
        responses = generate(model, prompts, args.batch_size, variant)
        rows.extend({"id": case["id"], "variant": variant, "round_ids": [item["round"] for item in rounds],
                     "cited_round_ids": [item["round"] for item in cited_rounds(response, rounds)],
                     "answer": read_answer(response) or (response if not notes else ""), "output": response}
                    for case, rounds, response in zip(cases, contexts, responses, strict=True))
        save_rows(args.output, rows)


def compare_chat_paths(bot, cases, args):
    bot.recheck_dialogue = args.memory_mode != "chain_of_note"
    bot.recover_dialogue = args.memory_mode == "source_checked"
    baseline = {}
    if args.baseline:
        for line in args.baseline.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["variant"] == "summary_path":
                baseline[row["id"]] = row
        if not {case["id"] for case in cases} <= baseline.keys():
            raise ValueError("The baseline must contain each selected case ID")
    rows = []
    for case in cases:
        bot.history = [
            {"role": role, "content": content}
            for user, assistant in case["rounds"]
            for role, content in (("human", user), ("ai", assistant))
        ]
        for variant, enabled in (("summary_path", False), ("memory_path", True)):
            if not enabled and baseline:
                rows.append(baseline[case["id"]])
                continue
            start = perf_counter()
            bot.remember_dialogue = enabled
            answer = bot.get_answer(case["id"], case["query"], save_history=False)
            rows.append({"id": case["id"], "variant": variant, "answer": answer,
                         "seconds": round(perf_counter() - start, 3)})
        save_rows(args.output, rows)
        print(f"경로 비교: {case['id']} ({len(rows) // 2}/{len(cases)})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", required=True,
        choices=("oracle", "retrieval", "notes", "diagnose-reader", "memory-reader", "confirm-reader",
                 "con", "grounded", "focused", "speaker", "chat-paths"),
    )
    parser.add_argument("--input", type=Path, default=EVAL_DIR / "data" / "dialogue_memory_eval.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--contexts", type=Path)
    parser.add_argument("--baseline", type=Path, help="Reuse a completed summary-path run for --phase chat-paths")
    parser.add_argument("--memory-mode", choices=("chain_of_note", "verified", "source_checked"), default="verified")
    parser.add_argument("--case-id", help="Run just one case from the selected fixture")
    parser.add_argument("--source", choices=("oracle", "raw_search", "fact_search"), default="oracle")
    args = parser.parse_args()
    if args.batch_size < 1 or args.top_k < 1:
        parser.error("--batch-size and --top-k must be positive")
    if (args.phase in ("notes", "diagnose-reader") or
            (args.phase == "memory-reader" and args.source != "oracle")) and not args.contexts:
        parser.error("--contexts is required for reader diagnostics")
    if args.phase == "diagnose-reader" and args.source != "oracle":
        parser.error("Reader diagnostics require the oracle context")
    if args.phase in ("grounded", "focused", "speaker") and args.source == "oracle":
        parser.error("This reading comparison requires --source raw_search")
    if os.getenv("STORYMATE_LLM_PROVIDER", "").strip().lower() != "transformers":
        parser.error("The evaluation uses the local Transformers model")

    logging.basicConfig(level=logging.ERROR)
    cases = read_cases(args.input)
    if args.case_id:
        cases = [case for case in cases if case["id"] == args.case_id]
        if not cases:
            parser.error(f"Unknown case ID: {args.case_id}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.phase in ("con", "grounded", "focused", "speaker"):
        model = initialize_llm()
        if args.phase == "con":
            model = model.model_copy(update={"max_new_tokens": 256})
        compare_chain_of_note(model, cases, args)
        return
    if args.phase == "memory-reader":
        run_memory_reader(initialize_llm(), cases, args)
        return
    if args.phase == "retrieval":
        run_retrieval(initialize_llm(), cases, args)
        return
    bot = FixtureChatBot("김첨지", "운수좋은날")
    if args.phase == "chat-paths":
        compare_chat_paths(bot, cases, args)
        return
    prepared = prepare_cases(bot, cases)
    print(f"작품 근거 고정 완료: {len(prepared)}개", flush=True)
    if args.phase == "oracle":
        run_oracle(bot, prepared, cases, args)
    elif args.phase == "notes":
        save_rows(args.output, run_notes(bot, prepared, cases, args))
    elif args.phase == "confirm-reader":
        contexts = [
            {"history": render_rounds(case, case["gold"]), "round_ids": case["gold"]}
            for case in cases
        ]
        rows = evaluate_readers(bot, prepared, contexts, "oracle", args.batch_size)
        rows.extend(evaluate_without_work_documents(bot, prepared, cases, args))
        rows.extend(evaluate_memory_reader(
            bot.llm, cases, contexts, "oracle_role_reader", args.batch_size, role_messages=True,
        ))
        save_rows(args.output, rows)
    else:
        run_reader_diagnostic(bot, prepared, cases, args)


if __name__ == "__main__":
    main()
