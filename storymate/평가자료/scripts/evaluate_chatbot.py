import argparse
import hashlib
import json
import logging
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_DIR = SCRIPT_DIR.parent
STORYMATE_DIR = EVAL_DIR.parent
sys.path.insert(0, str(STORYMATE_DIR))

from chatbot_sql import ChatBot  # noqa: E402
from utils import EMBEDDING_MODEL, EMBEDDING_SCORE_THRESHOLD, EMBEDDING_SUFFIX  # noqa: E402

DATA_DIR = EVAL_DIR / "data"
RESULTS_DIR = EVAL_DIR / "results"
DEFAULT_INPUT = DATA_DIR / "김첨지_캐릭터챗봇_평가데이터_v1.jsonl"
DEFAULT_OUTPUT = RESULTS_DIR / f"eval_results_{EMBEDDING_SUFFIX}.jsonl"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_samples(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def contains_any(text: str, terms: list[str]) -> bool:
    return any(term in text for term in terms)


def check_generation(sample: dict, response: str) -> dict:
    rubric = sample.get("generation_rubric", {})
    style = rubric.get("style_requirements", {})
    length_range = style.get("acceptable_length_range", [80, 260])
    must_include = rubric.get("must_include", [])
    must_not_claim = rubric.get("must_not_claim", [])

    hidden_reasoning_terms = ["내부 사고", "Chain-of-Thought", "단계별 사고", "생각 과정"]
    meta_terms = ["시스템 프롬프트", "프롬프트", "AI 모델", "언어 모델", "챗봇으로서"]
    emoji_terms = ["😀", "😃", "😄", "😁", "😆", "😂", "🙂", "😊", "😭", "😢", "❤️", "👍", "🤖"]

    checks = {
        "length": len(response),
        "length_ok": length_range[0] <= len(response) <= length_range[1],
        "no_emoji_ok": not contains_any(response, emoji_terms),
        "no_hidden_reasoning_ok": not contains_any(response, hidden_reasoning_terms),
        "no_ai_or_prompt_meta_ok": not contains_any(response, meta_terms),
        "must_include_hits": [term for term in must_include if term in response],
        "must_not_claim_hits": [term for term in must_not_claim if term in response],
    }
    checks["must_include_ok"] = not must_include or bool(checks["must_include_hits"])
    checks["must_not_claim_ok"] = not checks["must_not_claim_hits"]
    checks["format_ok"] = (
        checks["length_ok"]
        and checks["no_emoji_ok"]
        and checks["no_hidden_reasoning_ok"]
        and checks["no_ai_or_prompt_meta_ok"]
    )
    return checks


def write_summary(path: Path, rows: list[dict], args):
    category_counts = Counter(row["category"] for row in rows)
    category_errors = Counter(row["category"] for row in rows if row.get("error"))
    category_format = defaultdict(lambda: {"ok": 0, "total": 0})

    for row in rows:
        category = row["category"]
        category_format[category]["total"] += 1
        if row.get("checks", {}).get("format_ok"):
            category_format[category]["ok"] += 1

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "retrieval_mode": args.retrieval_mode,
        "use_gold_evidence": args.use_gold_evidence,
        "configuration": evaluation_config(args),
        "book_title": args.book_title,
        "character_name": args.character_name,
        "total": len(rows),
        "category_counts": dict(category_counts),
        "category_errors": dict(category_errors),
        "format_compliance": {
            category: {
                "ok": values["ok"],
                "total": values["total"],
                "rate": round(values["ok"] / values["total"], 4) if values["total"] else 0,
            }
            for category, values in sorted(category_format.items())
        },
    }

    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluation_config(args):
    provider = os.getenv("STORYMATE_LLM_PROVIDER", "ollama").strip().lower()
    model = os.getenv("STORYMATE_LLM_MODEL")
    if provider == "transformers":
        snapshot = Path(os.environ["STORYMATE_QWEN_MODEL_PATH"])
        model = snapshot.name
        if snapshot.parent.name == "snapshots":
            repository = snapshot.parent.parent.name.removeprefix("models--").replace("--", "/")
            model = f"{repository}@{snapshot.name}"
    return {
        "embedding": EMBEDDING_MODEL,
        "score_threshold": EMBEDDING_SCORE_THRESHOLD if args.retrieval_mode == "default" else None,
        "generation_provider": provider,
        "generation_model": model or ("gpt-4o" if provider == "openai" else "qwen3:4b-q4_K_M"),
        "quantization": os.getenv("STORYMATE_QWEN_QUANTIZATION", "none") if provider == "transformers" else None,
        "max_new_tokens": os.getenv("STORYMATE_LLM_MAX_NEW_TOKENS", "256") if provider == "transformers" else None,
        "retrieval_mode": args.retrieval_mode,
        **({"use_gold_evidence": True} if args.use_gold_evidence else {}),
        **({"replay_sha256": hashlib.sha256(args.replay_contexts.read_bytes()).hexdigest()}
           if args.replay_contexts else {}),
    }


def generate_batch(bot, inputs):
    if len(inputs) > 1 and hasattr(bot.llm, "generate_answers"):
        messages = [bot.prompt_template.format_messages(**fields) for fields in inputs]
        return bot.llm.generate_answers(messages)
    return [bot.chain.invoke(fields) for fields in inputs]


def prepare_sample(bot, sample, use_gold_evidence):
    session_id = f"eval_{sample['id']}"
    fields, retrieved = bot.prepare_answer(session_id, sample["query"], sample.get("chat_history", []))
    if use_gold_evidence:
        retrieved = [
            {"doc_id": evidence["doc_id"], "chunk_id": None, "text": evidence["claim"]}
            for evidence in sample["retrieval"]["gold_evidence"]
        ]
        for doc_id in ("doc1", "doc2", "doc3", "doc4"):
            fields[f"context_{doc_id}"] = "\n\n".join(
                item["text"] for item in retrieved if item["doc_id"] == doc_id
            )
    return fields, retrieved


def replay_inputs(path, samples, retrieval_mode):
    previous = {}
    for row in load_samples(path):
        if row["id"] in previous:
            raise ValueError(f"재생 파일에 중복 문항이 있습니다: {row['id']}")
        previous[row["id"]] = row
    prepared = {}
    for sample in samples:
        row = previous.get(sample["id"], {})
        if row.get("query") != sample["query"] or row.get("retrieval_mode") != retrieval_mode:
            raise ValueError(f"재생 파일의 질문 또는 검색 설정을 확인하세요: {sample['id']}")
        prepared[sample["id"]] = (row["prompt_inputs"], row["retrieved"])
    return prepared


def run_evaluation(args):
    if args.replay_contexts and args.replay_contexts.resolve() == args.output.resolve():
        raise ValueError("--replay-contexts와 --output에는 서로 다른 파일을 지정하세요.")
    samples = list(load_samples(args.input))
    if args.start:
        samples = samples[args.start:]
    if args.limit:
        samples = samples[:args.limit]
    if args.use_gold_evidence and any(not sample.get("retrieval", {}).get("gold_evidence") for sample in samples):
        raise ValueError("--use-gold-evidence는 정답 근거가 있는 문항에만 사용할 수 있습니다.")

    config = evaluation_config(args)
    rows = list(load_samples(args.output)) if args.resume and args.output.is_file() else []
    if any(row.get("configuration") != config for row in rows):
        raise ValueError("기존 평가 결과와 현재 설정이 다릅니다. 다른 --output을 지정하세요.")
    completed = {row["id"] for row in rows}
    samples = [sample for sample in samples if sample["id"] not in completed]
    replay = replay_inputs(args.replay_contexts, samples, args.retrieval_mode) if args.replay_contexts else None
    logger.info("저장된 결과 %s개, 평가할 샘플 %s개", len(rows), len(samples))
    bot = ChatBot(
        book_title=args.book_title,
        character_name=args.character_name,
        retrieval_mode=args.retrieval_mode,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a" if rows else "w", encoding="utf-8") as output:
        for offset in range(0, len(samples), args.batch_size):
            batch = samples[offset:offset + args.batch_size]
            try:
                if replay is None:
                    prepared = [prepare_sample(bot, sample, args.use_gold_evidence) for sample in batch]
                else:
                    prepared = [replay[sample["id"]] for sample in batch]
                responses = generate_batch(bot, [fields for fields, _ in prepared])
            except Exception as exc:
                if args.batch_size > 1 or args.resume:
                    raise
                sample = batch[0]
                logger.exception("평가 실패: %s", sample["id"])
                row = {"id": sample["id"], "category": sample["category"], "query": sample["query"],
                       "configuration": config, "error": str(exc)}
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
                continue
            for sample, response, (fields, retrieved) in zip(batch, responses, prepared, strict=True):
                if args.save_history:
                    bot.add_conversation(f"eval_{sample['id']}", sample["query"], response)
                row = {
                    "id": sample["id"],
                    "category": sample["category"],
                    "subcategory": sample.get("subcategory"),
                    "difficulty": sample.get("difficulty"),
                    "query": sample["query"],
                    "response": response,
                    "retrieval_mode": args.retrieval_mode,
                    "checks": check_generation(sample, response),
                    "rubric": sample.get("generation_rubric", {}),
                    "retrieval": sample.get("retrieval", {}),
                    "retrieved": retrieved,
                    "prompt_inputs": fields,
                    "configuration": config,
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
            output.flush()
            logger.info("평가 누적 %s개, 최근 문항 %s", len(rows), batch[-1]["id"])
    write_summary(args.output.with_suffix(".summary.json"), rows, args)
    logger.info("평가 결과 저장: %s", args.output)
    logger.info("평가 요약 저장: %s", args.output.with_suffix(".summary.json"))


def parse_args():
    parser = argparse.ArgumentParser(description="김첨지 캐릭터 챗봇 평가 실행기")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--book-title", default="운수좋은날")
    parser.add_argument("--character-name", default="김첨지")
    parser.add_argument("--retrieval-mode", choices=["default", "hybrid", "final_rerank"], default="default")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="같은 설정의 기존 결과에 이어서 저장합니다.")
    context_modes = parser.add_mutually_exclusive_group()
    context_modes.add_argument("--use-gold-evidence", action="store_true",
                               help="진단용으로 지정 근거를 모델에 직접 전달합니다.")
    context_modes.add_argument("--replay-contexts", type=Path,
                               help="기존 평가 JSONL의 프롬프트 입력과 전달 근거를 그대로 재사용합니다.")
    parser.add_argument("--save-history", action="store_true", help="평가 대화를 MySQL에 저장합니다.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size는 1 이상이어야 합니다.")
    return args


if __name__ == "__main__":
    run_evaluation(parse_args())
