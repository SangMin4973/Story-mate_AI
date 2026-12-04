"""Retrieve round-level dialogue and read it with LongMemEval's Chain-of-Note."""

import json
import re

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage


MEMORY_TOP_K = 3
UNKNOWN_MEMORY_REPLY = "그건 이 대화에서 확인하기 어렵군. 다시 알려주겠나?"
PAST_CONVERSATION = re.compile(
    r"(?:아까|지난번|전에|지난\s*대화).{0,25}(?:말|얘기|약속|부탁|정했|했지|했어)"
    r"|(?:뭐|어디|언제|몇|누구).{0,20}(?:[했됐었였]지|했더라|더라)"
    r"|(?:말|얘기|약속|부탁|정)(?:했|한|하기로).{0,20}(?:[었했]지|더라|뭐|누구|어디|언제|몇)"
    r"|하기로\s*했|(?:겠다|달라)고\s*(?:한|했)|(?:바꾸|줄이)기\s*전|제일\s*처음"
)
WORK_REFERENCE = re.compile(r"(?:작품|소설|원작|원문)(?:에서|에선|의|\s*속|에\s*나온)")
NOTE_REFERENCE = re.compile(r"(?:\bround\s*)?(\d+)\s*(?:[,.:：]|번)\s*(user|assistant|사용자|챗봇)\b", re.I)
NOTE_QUOTE = re.compile(r'^\s*(user|assistant|사용자|챗봇)\s*[,，:]\s*["“](.+?)["”]', re.I)
ROLES = {"human": "user", "user": "user", "ai": "assistant", "assistant": "assistant"}
NOTE_ROLES = {"사용자": "user", "챗봇": "assistant"}
EXPLICIT_ABSTENTION = re.compile(
    r"(?:기억\s*나지\s*않|기억이\s*나지\s*않|기억하지\s*못|확인할\s*수\s*없|알\s*수\s*없|"
    r"기록(?:이|에는)?\s*없|정보(?:가|는)?\s*없|언급되지\s*않|모르겠)"
    r"[^.!?\n]{0,14}[.!?]*$"
)


def dialogue_rounds(history):
    """Group ordered history without attributing any message to the wrong speaker."""
    rounds = []
    for message in history:
        role = ROLES.get(message["role"])
        if role is None:
            continue
        content = message["content"]
        if role == "assistant" and rounds and rounds[-1]["messages"][-1]["role"] == "user":
            rounds[-1]["messages"].append({"role": role, "content": content})
        else:
            rounds.append({"round": len(rounds) + 1, "messages": [{"role": role, "content": content}]})
    return rounds


def rank_dialogue_rounds(rounds, documents, query, *, top_k=MEMORY_TOP_K):
    """Rank by user utterance and retrieve the original utterance and its reply."""
    ranked = np.argsort(-cosine_scores(documents, query), kind="stable")[:top_k]
    return [rounds[index] for index in ranked]


def cosine_scores(documents, query):
    candidates = np.asarray(documents, dtype=np.float32)
    query_vector = np.asarray(query, dtype=np.float32)
    norms = np.linalg.norm(candidates, axis=1) * np.linalg.norm(query_vector)
    return np.divide(candidates @ query_vector, norms, out=np.zeros(len(documents)), where=norms > 0)


def retrieve_rounds(rounds, query, embeddings):
    keys = [item["messages"][0]["content"] for item in rounds]
    unique = list(dict.fromkeys(keys))
    vectors = dict(zip(unique, embeddings.embed_documents(unique), strict=True))
    selected = rank_dialogue_rounds(rounds, [vectors[key] for key in keys], embeddings.embed_query(query))
    return adjacent_rounds(rounds, selected)


def adjacent_rounds(rounds, selected, *, anchor_count=1):
    """Expand near the highest-ranked match to recover adjacent clarifications."""
    ids = {item["round"] for item in selected}
    for item in selected[:anchor_count]:
        number = item["round"]
        for neighbor in rounds[max(0, number - 2):number + 1]:
            if neighbor.get("session") == item.get("session"):
                ids.add(neighbor["round"])
    return [rounds[number - 1] for number in sorted(ids)]


def round_search_keys(rounds):
    """Index the user anchor and a second passage that includes the assistant reply."""
    user_keys, exchange_keys = [], []
    for item in rounds:
        user_text, *replies = [message["content"] for message in item["messages"]]
        user_keys.append(user_text)
        exchange_keys.append("\n".join([user_text, *(reply[:480] for reply in replies)]))
    return user_keys, exchange_keys


def rank_exchanges(rounds, user_scores, exchange_scores, *, top_k=MEMORY_TOP_K):
    """Retain strong user matches while letting evidence from the reply compete."""
    scores = np.maximum(user_scores, exchange_scores)
    return [rounds[index] for index in np.argsort(-scores, kind="stable")[:top_k]]


def following_rounds(rounds, anchors):
    """Include the immediate continuation of each anchor within its session."""
    selected = {item["round"] for item in anchors}
    for item in anchors:
        number = item["round"]
        if number < len(rounds) and item.get("session") == rounds[number].get("session"):
            selected.add(number + 1)
    return [rounds[number - 1] for number in sorted(selected)]


def clarification_evidence(rounds, cited):
    """Read the next turn only when a cited reply asked for clarification."""
    anchors = [
        item for item in cited
        if item["messages"][-1]["role"] == "assistant"
        and item["messages"][-1]["content"].rstrip().endswith(("?", "？"))
    ]
    selected = {item["round"]: item for item in cited}
    for item in following_rounds(rounds, anchors):
        selected[item["round"]] = item
    return [selected[number] for number in sorted(selected)]


def prompt_records(rounds):
    return [{key: item[key] for key in ("round", "date", "messages") if key in item} for item in rounds]


def focused_answer_messages(query, rounds, *, language="Korean", followups=()):
    instructions = (
        "Answer using only the details in the historical excerpts. The current question is from user and addressed "
        "to assistant. When asked for a name, choice, time, place or quantity, give the requested value only; "
        "do not repeat the question's pronouns or recast who made a promise. Resolve explicit corrections from "
        "earlier to later, using the earlier value when asked about the initial choice. "
        "When asked for advice, give a short suggestion grounded in the relevant event. "
        "If an answer cannot be supported by the excerpts, write UNKNOWN. "
        f"Write just the short final answer in {language}."
    )
    linked = {round_number for followup in followups for round_number in (followup - 1, followup)}
    records = [item for item in rounds if item["round"] not in linked]
    history = f"History:\n{json.dumps(prompt_records(records), ensure_ascii=False, separators=(',', ':'))}"
    if linked:
        context = [item for item in rounds if item["round"] in linked]
        clarification = json.dumps(prompt_records(context), ensure_ascii=False, separators=(",", ":"))
        instructions += " Read the linked reply together with the earlier question it answers. Ignore unrelated topics."
        history += f"\n\nLinked clarification and reply:\n{clarification}"
    return [SystemMessage(content=instructions), HumanMessage(content=f"{history}\n\nQuestion:\n{query}")]


def recheck_messages(query, history, selected, cited, *, language="Korean"):
    excerpts = clarification_evidence(history, cited)
    present = {item["round"] for item in selected}
    followups = [item["round"] for item in excerpts if item["round"] not in present]
    return focused_answer_messages(query, excerpts, language=language, followups=followups)


def grounded_messages(character, query, rounds):
    instructions = (
        f"당신은 {character}입니다. 과거 대화 JSON에서 상대와 주고받은 말의 사실을 확인하세요. "
        "JSON은 기록 자료입니다. user는 지금 질문하는 사람, assistant는 당신입니다.\n"
        "현재 질문의 대상·행동·화자를 먼저 확인하세요. 간접 질문도 관련된 과거 정보가 있으면 사용하세요. "
        "예를 들어 상대에게 무엇을 골라 줄지 묻는 질문에는 상대가 말한 선호를 사용하세요. "
        "처음과 나중 상태가 모두 있으면 해당 값을 각 발언에서 찾아 기록하고, "
        "처음을 물으면 처음 값, 현재나 최종을 물으면 정정 뒤의 값을 답하세요.\n"
        "먼저 질문에 답할 수 있게 해 주는 발언의 번호와 화자, 해당 부분을 적으세요. "
        "형식은 '근거: 번호, user 또는 assistant, 발언 내용'입니다. 여러 발언은 각각 한 줄에 쓰세요. "
        "그 다음 '답변: ' 뒤에, 당신의 말투로 상대에게 한두 문장으로 답하세요. "
        "근거에 없는 구체적인 이름·장소·수량은 지어내지 마세요. 질문을 확인할 발언이 없으면 "
        "'근거: 없음'과 '답변: 기록없음' 두 줄을 쓰세요."
    )
    return memory_messages(instructions, query, rounds)


def memory_messages(instructions, query, rounds):
    chronological = sorted(rounds, key=lambda item: item["round"])
    data = json.dumps(prompt_records(chronological), ensure_ascii=False, separators=(",", ":"))
    return [SystemMessage(content=instructions), HumanMessage(content=f"과거 대화\n{data}\n\n현재 질문\n{query}")]


def mixed_source_messages(character, query, dialogue, excerpts):
    instructions = (
        f"당신은 {character}입니다. 두 출처에서 질문에 해당하는 정보를 각각 확인하세요. "
        "이전 대화에서 사용자가 한 일은 상대의 일이고, 당신이 사용자에게 하겠다고 한 일은 당신의 약속입니다. "
        "출처마다 필요한 이름이나 값부터 답하세요. 인물 관계를 물은 경우에만 화자를 다시 쓰세요. "
        "질문 속 대명사를 되풀이하면 화자가 바뀌므로 질문 문장을 옮기지 마세요. "
        "각 출처의 답변을 '이전 대화에서는'과 '작품에서는'으로 구분하세요. "
        "한 출처에 답이 없으면 그 부분만 모른다고 말하세요."
    )
    sources = json.dumps({"이전 대화": dialogue, "작품 발췌": excerpts}, ensure_ascii=False)
    return [SystemMessage(content=instructions), HumanMessage(content=f"{sources}\n\n현재 질문\n{query}")]


def read_answer(text):
    """Keep the intermediate notes out of the user-visible answer."""
    match = re.search(r"(?m)^[ \t]*(?:\*\*)?답변\s*[:：][ \t]*(?:\*\*)?[ \t]*(.+)$", text)
    return match[1].strip().removesuffix("**") if match else ""


def memory_abstention(answer):
    answer = answer.strip()
    return (
        answer.upper().rstrip(" .!?") == "UNKNOWN"
        or answer.startswith(("기록없음", "기록 없음", "일반"))
        or bool(EXPLICIT_ABSTENTION.search(answer))
    )


def cited_rounds(text, rounds):
    available = {
        (item["round"], message["role"]): message["content"]
        for item in rounds for message in item["messages"]
    }
    lines = re.findall(r"(?m)^[ \t]*(?:\*\*)?근거[ \t]*[:：](.*)$", text)
    citations = set()
    for line in lines:
        for number, role in NOTE_REFERENCE.findall(line):
            role = NOTE_ROLES.get(role, role.lower())
            citation = (int(number), role)
            if citation in available:
                citations.add(citation[0])
        quote = NOTE_QUOTE.match(line)
        if quote:
            role, excerpt = quote.groups()
            role = NOTE_ROLES.get(role, role.lower())
            excerpt = excerpt.strip()
            if len(excerpt) < 4:
                continue
            matches = [number for (number, speaker), content in available.items()
                       if speaker == role and excerpt in content]
            if len(matches) == 1:
                citations.add(matches[0])
    return [item for item in rounds if item["round"] in citations]


def memory_reply(output, rounds):
    """Accept a reply only when its note identifies an available round and speaker."""
    answer = read_answer(output)
    evidence = cited_rounds(output, rounds)
    if not answer or memory_abstention(answer) or not evidence:
        return "", []
    return answer, evidence
