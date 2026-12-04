"""Look for a short, source-backed answer when dialogue recall comes up empty."""

from collections import defaultdict
import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from dialogue_memory import cosine_scores, prompt_records, rank_exchanges, round_search_keys


def fused_rank(*pools):
    scores = defaultdict(float)
    for weight, pool in pools:
        for position, number in enumerate(pool, start=1):
            scores[number] += weight / (20 + position)
    return sorted(scores, key=scores.get, reverse=True)


def lexical_rank(keys, rounds, query):
    from final_retriever import BM25Index

    index = BM25Index([{"text": key, "number": item["round"]} for key, item in zip(keys, rounds, strict=True)])
    return [row["number"] for row in index.search(query, 12)]


def wide_context(rounds, rank, *, count=7):
    """Preserve the leading match and its original adjacent turns."""
    selected = set(rank[:count])
    top = rounds[rank[0] - 1]
    for neighbor in rounds[max(0, top["round"] - 2):top["round"] + 1]:
        if neighbor.get("session") == top.get("session"):
            selected.add(neighbor["round"])
    return [rounds[index - 1] for index in sorted(selected)]


def recovery_context(rounds, query, embeddings):
    user_keys, exchange_keys = round_search_keys(rounds)
    texts = list(dict.fromkeys([*user_keys, *exchange_keys]))
    vectors = dict(zip(texts, embeddings.embed_documents(texts), strict=True))
    query_vector = embeddings.embed_query(query)
    user_scores = cosine_scores([vectors[key] for key in user_keys], query_vector)
    exchange_scores = cosine_scores([vectors[key] for key in exchange_keys], query_vector)
    exchange_ranking = rank_exchanges(rounds, user_scores, exchange_scores, top_k=10)
    dense = [item["round"] for item in exchange_ranking]
    lexical = lexical_rank(exchange_keys, rounds, query)
    return wide_context(rounds, fused_rank((1, dense), (0.65, lexical)))


def extract_span_prompt(query, records, language):
    data = json.dumps(prompt_records(records), ensure_ascii=False, separators=(",", ":"))
    system = (
        "Find a short span in the records that directly answers the question. Copy the complete value verbatim "
        "from one message on a single line, with no explanations. Include the units, precise position or other "
        "requested qualifiers within the span. If the question asks about the current state, read corrections in order. "
        "If answering requires invention, paraphrase, incompatible people or events, or you cannot copy a complete "
        "value from a message, write UNKNOWN. Answer with the original wording, even if the question uses "
        f"different wording. Use {language}."
    )
    return [SystemMessage(content=system), HumanMessage(content=f"Question:\n{query}\n\nRecords:\n{data}")]


def normalize(text):
    return " ".join(text.casefold().split())


def exact_span(output, records):
    answer = output.strip().strip('"“”\'`').strip()
    if not answer or "\n" in answer or len(answer) > 90 or answer.upper().rstrip(" .!?") == "UNKNOWN":
        return "", []
    folded = normalize(answer).rstrip(" .!?")
    if len(folded) < 2 and not folded.isdecimal():
        return "", []
    pattern = re.compile(r"(?<!\w)" + re.escape(folded) + r"(?!\w)")
    matches = [record["round"] for record in records for message in record["messages"]
               if pattern.search(normalize(message["content"]))]
    return (answer, sorted(set(matches))) if matches else ("", [])


def verify_span_prompt(query, candidate, evidence):
    instruction = (
        "Judge whether the quoted conversation directly supports the candidate as the complete answer to this "
        "question. The user is the person asking now. Check the exact person, relationship, item, time and "
        "quantity requested. A fact about a similar item or different person does not count. If a requested "
        "part is missing, return NO. Compare relevant older and newer records before deciding. When the question "
        "asks for the current value, return NO if a later message changed the candidate value. When it asks for "
        "the original value, check the first applicable record. Never use outside knowledge. Reply only YES or NO."
    )
    data = json.dumps(prompt_records(evidence), ensure_ascii=False, separators=(",", ":"))
    return [SystemMessage(content=instruction), HumanMessage(content=f"Question:\n{query}\nCandidate:\n{candidate}\nRecords:\n{data}")]


def span_confirmed(verdict):
    return verdict.strip().rstrip(".").upper() == "YES"


def recover_answer(rounds, query, embeddings, invoke, *, language="Korean"):
    """Use an extractive recovery answer only when its source and meaning both check out."""
    selected = recovery_context(rounds, query, embeddings)
    answer, evidence = exact_span(invoke(extract_span_prompt(query, selected, language)), selected)
    if not evidence:
        return ""
    if not span_confirmed(invoke(verify_span_prompt(query, answer, selected))):
        return ""
    if language == "Korean" and re.search(r"(?:^|\s)(?:내\s|내가|나는|내게|나한테|우리\s)", answer):
        user_sources = [
            {**record, "messages": [message for message in record["messages"] if message["role"] == "user"]}
            for record in selected if record["round"] in evidence
        ]
        if exact_span(answer, user_sources)[1]:
            return f"네가 이렇게 말했어. “{answer}”"
    return answer
