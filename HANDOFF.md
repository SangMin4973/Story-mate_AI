# StoryMate 작업 인수인계

## 2026-12-03 작업

옆 프로젝트의 Hugging Face 캐시를 재사용하도록 로컬 Snowflake 임베딩과 Qwen3 생성을 연결했다. Snowflake 인덱스 60개에 기존 청크 1,156개를 저장했다. 실험 설정과 기존 답변 재채점, 로컬 검색 결과는 평가 문서에 기록했다. [실행 설정](README.md#로컬-snowflake와-qwen3-캐시-사용) · [김첨지 평가](docs/김첨지_로컬_RAG_평가.md)

기존 작품 내용 100문항을 의미 기준으로 재채점했고, 로컬 Qwen3 답변 200건과 실제 전달 근거를 저장했다. 검색 120문항에서 Snowflake의 같은 후보를 재정렬하니 핵심 근거 Hit@5가 81/120에서 85/120으로 올랐다. 로컬 Qwen3 기본 검색은 작품 내용 43/100, 새 검증의 기본 검색·Hybrid RRF·Hybrid 재정렬은 각각 0/16, 1/16, 2/16이었다. [포트폴리오 2페이지 초안](docs/스토리라인.md#포트폴리오-2페이지-초안)

후속 실험은 원작 본문의 누락과 중복 청크를 보완한 뒤, 같은 근거를 전달한 Qwen3와 GPT-4o의 답변을 비교한다. 현재 PC에서 직접 비교하려면 OpenAI API 키가, 대화 저장을 확인하려면 MySQL 접속 설정이 필요하다.

아래는 11월 26일에 기록한 기존 Ollama·MySQL 구성과 후속 평가 계획이다.

## 11월 26일 실행 구성

| 구성 | 현재 상태 |
| --- | --- |
| 생성 | Ollama `qwen3:4b-q4_K_M`. 캐릭터 대화, 대화 요약, 서술형 퀴즈 채점에 적용했다. `qwen3:1.7b`를 설정으로 선택할 수 있고, GPT-4o는 생성 모델 비교용으로 선택할 수 있다. |
| 검색 | Ollama의 BAAI/bge-m3로 1024차원 밀집 벡터를 만든다. 기존 작품 인덱스 60개에서 청크 1,156개의 ID와 텍스트를 읽어 새 Chroma 인덱스를 생성했다. 현재 서비스의 기본 검색은 코사인 유사도 0.5를 사용한다. |
| 대화 기록 | MySQL 8의 `chatdb.conversations`에 세션별로 저장한다. 한 턴의 질문과 답변은 한 트랜잭션으로 저장하고 `created_at`, `id` 순으로 읽는다. |
| 웹과 API | Flask API와 FastAPI 웹 화면을 제공한다. 일반 채팅은 기본 벡터 검색을 사용한다. `final_rerank`는 챗봇 평가 스크립트에서 선택할 수 있고 별도의 `chunk_larger` 인덱스가 필요하다. |

기존 PC에서 Qwen3와 BGE-M3를 CPU로 실행해 작품 근거 검색과 답변 생성을 확인했다. 별도 MySQL 8.0.46 인스턴스에서 Flask·FastAPI의 질문/답변 저장과 재조회를 확인했고, 기존 PC의 실제 계정으로도 `chatdb.conversations` 접근을 확인했다. 현재 Qwen3 + BGE-M3 조합의 정량 답변 평가가 다음 작업이다.

## 새 PC에서 실행

Windows PowerShell 기준이다. Git, Python, Ollama, MySQL을 준비한다. Dockerfile은 Python 3.12를 사용한다.

```powershell
git clone https://github.com/SangMin4973/Story-mate_AI.git
cd Story-mate_AI
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r storymate/requirements.txt
ollama pull qwen3:4b-q4_K_M
ollama pull bge-m3
.\.venv\Scripts\python.exe storymate/rebuild_chroma_bge_m3.py
```

1. Ollama가 실행 중인 상태에서 모델 다운로드와 인덱스 생성을 진행한다. 재생성 스크립트는 Git에 있는 기존 Chroma에서 청크를 읽고 `data/embedding_bge_m3`에 새 인덱스를 만든다.
2. MySQL에서 사용하려는 데이터베이스를 선택하고 [`schema.sql`](schema.sql)을 실행한다. `storymate/.env`를 새로 만들어 `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`을 입력한다. 로컬 기본값은 `127.0.0.1:3306`과 `chatdb`다. `.env`, 다운로드한 모델, 재생성한 인덱스, MySQL의 실제 대화 데이터는 PC별 설정이다. [환경 변수와 DB 준비 방법](README.md#실행-준비)
3. 다음 명령으로 웹 화면을 띄운다. 같은 세션에서 “집에 뭘 사 갔어?”, “그걸 왜 샀어?”를 보내고 `conversations`에 `human`, `ai`, `human`, `ai` 순서로 기록되는지 확인한다.

```powershell
cd storymate
..\.venv\Scripts\python.exe -m uvicorn fastapi_web:app --host 127.0.0.1 --port 8000
```

[로컬 웹 화면](http://127.0.0.1:8000/)

`final_rerank`를 평가할 때는 저장소 루트에서 아래 명령으로 김첨지의 `chunk_larger` 인덱스를 생성한다. 새 결과에는 실행한 생성 모델과 검색 구성을 함께 기록한다.

```powershell
.\.venv\Scripts\python.exe "storymate/평가자료/scripts/run_chunk_experiment.py" --experiment chunk_larger --build
```

## 지금까지 논의한 평가 방향

받은 피드백은 포트폴리오 2페이지에서 **어떻게 평가했는지**와 **평가 결과를 바탕으로 무엇을 개선했는지**를 보여주자는 것이었다. 대표 수치는 답변 정확도로 잡고, 검색 결과의 변화와 답변의 변화를 같은 문항에서 확인하기로 했다.

| 기존 실험 결과 | 읽는 기준 |
| --- | --- |
| 핵심 근거 Hit@5 69/120 → 85/120 | 예전 결과 파일의 `recall@5` 필드는 상위 5개에 핵심 근거가 하나 이상 포함됐는지를 집계한다. 이 수치를 쓸 때는 핵심 근거 Hit@5로 표기한다. |
| Evidence Recall@5 58.41% → 76.03% | 기존 메타데이터 Chroma와 최종 재정렬 로그를 대상으로, 핵심 근거가 있는 105문항의 근거 회수 비율을 다시 평균한 값이다. |
| Complete Recall@5 5/15 → 9/15 | 여러 근거가 필요한 문항에서 상위 5개가 필요한 근거를 모두 포함한 건수다. 중간 Hybrid 설정에서는 4/15였다. |
| 사실 질문의 필수 표현 통과 14/40 → 21/40 | 기존 GPT-4o 답변의 지정 문자열 검사 결과다. 예를 들어 ‘얼어붙은 비’처럼 의미가 같은 표현도 등록된 문구와 다르면 탈락했다. 의미 기준 답변 정확도는 재채점한다. |

이 표는 기존 OpenAI 임베딩과 GPT-4o를 사용하던 실험을 요약한다. 실험별 설정과 집계 원본은 저장소에서 확인할 수 있다. [실험 기록](ACTIVITY_LOG.md) · [기존 검색 로그](storymate/평가자료/results/retriever_eval_metadata.jsonl) · [최종 검색 로그](storymate/평가자료/result/bm25_experiments/chunk_larger_rerank_top20/retriever_eval.jsonl) · [기존 답변 비교](storymate/평가자료/results/eval_comparison_final_rerank.json)

평가셋은 김첨지 검색 120문항과 답변 200문항이다. COLING 2025의 *Know Your RAG*는 질문을 단일 사실, 요약, 추론, 답변 불가로 나눠 보고하도록 설계할 근거를 제공한다. StoryMate의 기존 분류는 사실, 심리, 지식 경계, 말투, 대화 기억 등을 포함한다. 기존 문항의 요약 유형을 확인하고, 작품에 없는 정보는 답변의 단정 여부로 채점한다. [평가 가이드](storymate/평가자료/김첨지_캐릭터챗봇_평가가이드_v1.md) · [Know Your RAG](https://aclanthology.org/2025.coling-industry.4/)

## 다음 작업

1. **평가 기준을 확정한다.** 기존 200문항에 단일 사실·요약·추론·답변 불가 유형을 붙인다. 유형별 약 10문항에서 정답 근거, 필수 사실, 허용 해석을 먼저 확인한다. 여러 장면이 필요한 문항과 대화 이력이 필요한 문항은 별도로 표시한다.
2. **기존 답변을 다시 채점한다.** 모델 이름을 가리고 타당한 바꿔 말하기를 인정한다. 단일 사실은 사실 정확도, 요약은 핵심 사건 포함률, 추론은 근거 기반 해석 통과율, 답변 불가는 근거 없는 단정률을 기록한다. 작품의 사실은 원문을 우선하고, 인물 해석 자료는 추론 근거로 활용한다. 형식과 말투 점수는 따로 남긴다.
3. **현재 구성에서 검색과 생성을 검증한다.** 같은 질문에 대해 최종 답변과 실제 전달된 청크를 함께 기록한다. 생성 모델 차이를 보려면 GPT-4o와 Qwen3에 동일한 BGE-M3 검색 결과, 프롬프트, 대화 이력을 넣는다. 기존 GPT-4o 로그를 바로 비교하면 임베딩과 검색 설정까지 포함한 시스템 비교가 된다.
4. **개선이 일어난 이유를 확인한다.** 재정렬의 효과를 보려면 동일한 Hybrid 후보 20개에서 RRF 순위 Top-5와 재정렬 Top-5를 비교한다. 해석형 오답은 사람이 표시한 정답 근거를 직접 넣어 다시 답하게 하면 검색에서 비롯된 오류를 진단할 수 있다.
5. **결과를 새 문항에서 확인하고 포트폴리오에 반영한다.** 같은 장면의 변형 질문을 묶어 개발용과 최종 검증용을 나눈다. 유형별 점수에는 분모와 오답→정답, 정답→오답 건수를 함께 쓴다. 1페이지에는 평가 기준을 바꾼 이유, 2페이지에는 개선 결과와 남은 오류를 보여준다.

## 포트폴리오 초안

- [StoryMate 기술 정리와 STAR 초안](docs/storymate.md)
- [StoryMate 포트폴리오 스토리라인](docs/스토리라인.md)
