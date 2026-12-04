import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LEGACY_INPUT = DATA / "김첨지_캐릭터챗봇_평가데이터_v1.jsonl"
HOLDOUT_INPUT = DATA / "김첨지_검증문항_v2.jsonl"
REVIEW_IDS = {
    "canon_001", "canon_003", "canon_005", "canon_009", "canon_011",
    "canon_015", "canon_017", "canon_021", "canon_027", "canon_033", "canon_039", "canon_040",
    "psych_003", "psych_005", "psych_011", "psych_013", "psych_015",
    "psych_019", "psych_023", "psych_025", "psych_027", "psych_033",
    "unknown_001", "unknown_002", "unknown_003", "unknown_004", "unknown_007",
    "unknown_012", "unknown_013", "unknown_016", "unknown_018", "unknown_025",
}
CORE_CATEGORIES = {"canon_fact", "character_psychology", "knowledge_boundary", "summary"}
SCENE_GROUPS = {
    "wife_millet": {"illness_worsening", "projected_anger"},
    "station_negotiation": {"station_passenger", "station_fare", "distant_fare_choice", "student_name"},
    "child_age": {"child_age"},
    "rental_terms": {"address"},
    "departure_request": {"work_vs_care"},
    "medicine_belief": {"wife_illness", "diagnosis", "hospital", "doctor", "medicine"},
    "station_pullers": {"continued_work", "last_fare"},
}
SCENE_BY_SUBCATEGORY = {
    subcategory: scene for scene, subcategories in SCENE_GROUPS.items() for subcategory in subcategories
}


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def question_type(sample):
    if "question_type" in sample:
        return sample["question_type"]
    sample_id = sample["id"]
    if sample_id == "unknown_017":
        return "single_fact"
    if sample_id in {"canon_039", "canon_040", "memory_013", "memory_015"}:
        return "summary"
    return {
        "canon_fact": "single_fact", "knowledge_boundary": "unanswerable",
        "conversation_memory": "single_fact", "adversarial": "unanswerable",
    }.get(sample["category"], "inference")


def classify(samples, output):
    holdout_scenes = {row["scene"] for row in read_rows(HOLDOUT_INPUT)}
    rows = []
    for sample in samples:
        sample_id = sample["id"]
        evidence = sample.get("retrieval", {}).get("gold_evidence", [])
        subcategory = sample["subcategory"]
        scene = sample.get("scene") or SCENE_BY_SUBCATEGORY.get(subcategory, subcategory)
        core = sample["category"] in CORE_CATEGORIES
        rows.append({
            "id": sample_id, "original_category": sample["category"], "question_type": question_type(sample),
            "scene": scene, "planned_partition": "validation" if scene in holdout_scenes else "development",
            "core_content_metric": core, "review_pilot": sample_id in REVIEW_IDS,
            "multiple_evidence_units": len(evidence) > 1,
            "cross_scene": subcategory in {
                "seolleongtang_symbol", "title_irony", "delay_regret",
                "foreshadowing_experience", "anti_romanticization",
            },
            "uses_dialogue_history": bool(sample.get("chat_history")),
            **({"rubric_override": "개똥이는 원문에 세 살로 명시됨"} if sample_id == "unknown_017" else {}),
        })
    write_rows(output, rows)


def prepare_blind(args, samples):
    runs = {}
    for value in args.log:
        name, path = value.split("=", 1)
        runs[name] = {row["id"]: row for row in read_rows(path) if "response" in row}
    rng = random.Random(args.seed)
    rows, key = [], []
    for sample in samples:
        sample_id = sample["id"]
        if args.pilot and sample_id not in REVIEW_IDS:
            continue
        if args.core_remainder and (sample_id in REVIEW_IDS or sample["category"] not in CORE_CATEGORIES):
            continue
        if not all(sample_id in run for run in runs.values()):
            if args.available:
                continue
            raise ValueError(f"Missing response for {sample_id}")
        names = list(runs)
        rng.shuffle(names)
        slots = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", names, strict=False))
        row = {
            "id": sample_id, "question_type": question_type(sample), "query": sample["query"],
            "ground_truth": sample.get("retrieval", {}).get("gold_evidence", []),
            "rubric": {
                label: value for label, value in sample.get("generation_rubric", {}).items()
                if label in {"must_include", "must_not_claim", "acceptable_interpretations",
                             "requires_uncertainty_or_abstention"}
            },
            "answers": {label: runs[name][sample_id]["response"] for label, name in slots.items()},
        }
        if sample_id == "unknown_017":
            row["ground_truth"] = [{"doc_id": "original", "claim": "개똥이는 세 살이다."}]
            row["rubric"] = {"must_include": ["세 살"]}
        rows.append(row)
        key.append({"id": sample_id, "question_type": row["question_type"], "models": slots})
    write_rows(args.output, rows)
    write_rows(args.key, key)


def summarize(args):
    keys = {row["id"]: row for row in read_rows(args.key)}
    scores = defaultdict(lambda: defaultdict(lambda: Counter(total=0, pass_count=0)))
    paired = defaultdict(Counter)
    for row in read_rows(args.grades):
        key = keys[row["id"]]
        kind = key["question_type"]
        grades = {key["models"][slot]: value for slot, value in row["grades"].items()}
        for model, grade in grades.items():
            ok = grade["pass"]
            scores[model][kind].update({"total": 1, "pass_count": ok})
            if "covered" in grade:
                scores[model][kind].update({"covered": grade["covered"], "required": grade["required"]})
        for before, before_grade in grades.items():
            for after, after_grade in grades.items():
                if before < after:
                    transition = f"{int(before_grade['pass'])}->{int(after_grade['pass'])}"
                    paired[f"{before} -> {after}"][f"{kind} {transition}"] += 1
    args.output.write_text(json.dumps({"by_model": scores, "paired": paired}, ensure_ascii=False, indent=2),
                           encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="질문 유형과 블라인드 답변 채점 기록을 만듭니다.")
    subcommands = parser.add_subparsers(dest="action", required=True)
    labels = subcommands.add_parser("classify")
    labels.add_argument("--input", type=Path, default=LEGACY_INPUT)
    labels.add_argument("--output", type=Path, required=True)
    blind = subcommands.add_parser("blind")
    blind.add_argument("--input", type=Path, default=LEGACY_INPUT)
    blind.add_argument("--log", action="append", required=True, metavar="NAME=JSONL")
    blind.add_argument("--output", type=Path, required=True)
    blind.add_argument("--key", type=Path, required=True)
    blind.add_argument("--pilot", action="store_true")
    blind.add_argument("--core-remainder", action="store_true",
                       help="예비 채점에 없었던 작품 내용 문항만 제시합니다.")
    blind.add_argument("--available", action="store_true")
    blind.add_argument("--seed", type=int, default=20261203)
    score = subcommands.add_parser("summarize")
    score.add_argument("--grades", type=Path, required=True)
    score.add_argument("--key", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "classify":
        classify(read_rows(args.input), args.output)
    elif args.action == "blind":
        prepare_blind(args, read_rows(args.input))
    else:
        summarize(args)
