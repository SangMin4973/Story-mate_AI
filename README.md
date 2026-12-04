# Story-mate AI

동화와 소설 속 캐릭터의 관점으로 대화하고, 작품별 퀴즈를 제공하는 Flask 기반 AI 서버입니다. Ollama에서 Qwen3-4B로 답변을 생성하고 BAAI/bge-m3로 작품 근거를 검색합니다. 작품 인덱스는 Chroma DB, 대화 기록은 MySQL에 저장합니다.

새 PC에서 작업을 이어가려면 [작업 인수인계](HANDOFF.md)에서 실행 순서, 기존 평가 결과, 다음 실험을 확인할 수 있습니다.

## 주요 기능

- 캐릭터 역할 대화 API
- OX, 객관식, 서술형 퀴즈 API
- 작품/캐릭터별 Chroma DB 검색 기반 답변 생성
- MySQL 기반 세션별 대화 기록 저장

## 실행 준비

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r storymate/requirements.txt
```

필요한 환경변수는 `storymate/.env`에 설정합니다.

```env
# 채팅, 대화 요약, 서술형 채점의 생성 모델
STORYMATE_LLM_PROVIDER=ollama
STORYMATE_LLM_MODEL=qwen3:4b-q4_K_M
OLLAMA_BASE_URL=http://localhost:11434

DB_HOST=127.0.0.1
DB_PORT=3306
DB_USER=your_mysql_user
DB_PASSWORD=your_db_password
DB_NAME=chatdb
DB_CHARSET=utf8mb4
```

MySQL에 `chatdb`와 `conversations` 테이블이 필요합니다. 새 데이터베이스를 준비하려면 저장소 루트에서 테이블 생성 권한이 있는 MySQL 계정으로 실행합니다.

```powershell
mysql -h 127.0.0.1 -P 3306 -u root -p -e "CREATE DATABASE IF NOT EXISTS chatdb CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
Get-Content -LiteralPath .\schema.sql -Raw | mysql -h 127.0.0.1 -P 3306 -u root -p chatdb
```

`DB_NAME`에 다른 이름을 지정했다면 해당 데이터베이스에 [schema.sql](schema.sql)을 적용합니다.

같은 세션의 이전 대화를 물으면 관련 원문을 찾아 답변을 다시 확인합니다. 기본 `STORYMATE_DIALOGUE_MEMORY=source_checked`는 근거가 있는 초안을 재검토에서 보류한 경우에만 대화 검색을 넓혀 원문 구절을 확인합니다. `verified`는 기존 재검토 경로, `chain_of_note`는 한 번의 호출, `summary`는 전체 요약을 사용합니다. [대화 기억 실험과 LongMemEval-S 재실행](docs/김첨지_대화기억_실험.md)

## 생성 모델 선택

[Ollama](https://ollama.com/download)를 실행한 상태에서 기본 모델을 내려받습니다.

```powershell
ollama pull qwen3:4b-q4_K_M
```

더 작은 모델로 바꾸려면 `ollama pull qwen3:1.7b`를 실행하고 `STORYMATE_LLM_MODEL=qwen3:1.7b`로 설정합니다. 기존 GPT-4o와 비교 평가할 때는 `STORYMATE_LLM_PROVIDER=openai`, `STORYMATE_LLM_MODEL=gpt-4o`, `OPENAI_API_KEY`를 설정합니다.

Docker Desktop 컨테이너에서 호스트의 Ollama에 연결할 때는 `OLLAMA_BASE_URL=http://host.docker.internal:11434`를 컨테이너 환경 변수로 전달합니다.

## BGE-M3 임베딩 인덱스 만들기

Ollama가 실행 중일 때 저장소 루트에서 다음 명령을 실행합니다.

```powershell
ollama pull bge-m3
.\.venv\Scripts\python.exe storymate/rebuild_chroma_bge_m3.py
```

이 스크립트는 기존 `data/embedding`에서 청크 텍스트, ID, 메타데이터를 읽어 `data/embedding_bge_m3`에 1024차원 밀집 벡터를 저장합니다. 채팅과 서술형 채점은 새 인덱스에서 코사인 유사도 0.5를 기본 기준으로 검색합니다. 기본 Qwen3와 BGE-M3 구성에는 OpenAI API 키가 필요 없습니다.

`storymate` 폴더에서 임베딩만 호출하려면 다음 코드를 사용할 수 있습니다.

```python
from utils import initialize_embeddings

embeddings = initialize_embeddings()
document_vectors = embeddings.embed_documents(["김첨지는 설렁탕을 사 들고 집에 돌아왔다."])
question_vector = embeddings.embed_query("김첨지는 무엇을 사 왔어?")
```

`final_rerank` 모드에 필요한 BGE-M3 청크 인덱스는 저장소 루트에서 다음 명령으로 생성합니다.

```powershell
.\.venv\Scripts\python.exe "storymate/평가자료/scripts/run_chunk_experiment.py" --experiment chunk_larger --build
```

평가 스크립트의 BGE-M3 결과는 새 파일과 디렉터리에 저장됩니다. 이전 OpenAI 임베딩 실험을 재현하려면 변경 전 코드와 인덱스를 사용합니다.

## 로컬 Snowflake와 Qwen3 캐시 사용

기존 Hugging Face 캐시를 사용하려면 `storymate/.env`에 모델 스냅샷 디렉터리를 지정합니다. 스냅샷에는 모델 가중치와 토크나이저 파일이 있어야 합니다. 예시 경로를 실제 절대 경로로 바꿉니다.

```dotenv
STORYMATE_EMBEDDING_PROVIDER=snowflake
STORYMATE_SNOWFLAKE_MODEL_PATH=C:/models/models--Snowflake--snowflake-arctic-embed-l-v2.0/snapshots/<revision>
STORYMATE_LLM_PROVIDER=transformers
STORYMATE_QWEN_MODEL_PATH=C:/models/models--Qwen--Qwen3-4B/snapshots/<revision>
STORYMATE_EMBEDDING_DEVICE=cpu
STORYMATE_LLM_DEVICE=cuda
STORYMATE_QWEN_QUANTIZATION=nf4
```

GPU의 NF4 양자화를 사용하려면 CUDA를 지원하는 PyTorch와 `accelerate`, `bitsandbytes`를 설치합니다. CPU에서는 `STORYMATE_LLM_DEVICE=cpu`와 `STORYMATE_QWEN_QUANTIZATION=none`으로 실행할 수 있으며 메모리와 생성 시간이 늘어납니다. 검색만 실행할 때는 생성 모델을 로드하지 않습니다.

기존 인덱스 재생성 명령을 실행하면 작품 청크가 `data/embedding_snowflake`에 저장됩니다. 질문에는 Snowflake의 검색 프롬프트를 적용합니다. 검색의 코사인 유사도 기준은 기본 0.25이며 `STORYMATE_EMBEDDING_SCORE_THRESHOLD`로 지정할 수 있습니다. 기존 실험 인덱스와 서비스 인덱스 경로는 임베딩 모델마다 다릅니다.

```powershell
.\.venv\Scripts\python.exe storymate/rebuild_chroma_bge_m3.py
.\.venv\Scripts\python.exe "storymate/평가자료/scripts/run_chunk_experiment.py" --experiment chunk_larger --build
.\.venv\Scripts\python.exe "storymate/평가자료/scripts/evaluate_paired_retrieval.py"
.\.venv\Scripts\python.exe "storymate/평가자료/scripts/evaluate_chatbot.py" --batch-size 6 --resume
```

재정렬 모델을 이미 내려받은 경우 `STORYMATE_RERANKER_MODEL_PATH`에 로컬 스냅샷을 지정합니다. 답변 평가 실행기는 실제 프롬프트에 넣은 청크와 대화 이력을 답변과 함께 저장합니다.

## 서버 실행

기존 Flask 서버:

```powershell
cd storymate
..\.venv\Scripts\python.exe app.py
```

FastAPI 웹 화면:

```powershell
cd storymate
..\.venv\Scripts\python.exe -m uvicorn fastapi_web:app --host 0.0.0.0 --port 8000 --reload
```

기본 주소는 `http://localhost:5000`입니다.
FastAPI 웹 화면은 `http://localhost:8000`에서 확인할 수 있습니다.

## API

### POST /

캐릭터와 대화합니다.

```json
{
  "session_id": "test_1",
  "book_title": "운수좋은날",
  "character_name": "김첨지",
  "query": "너는 누구야?"
}
```

### POST /quiz_question

퀴즈 질문을 가져옵니다.

```json
{
  "book_title": "운수좋은날",
  "character_name": "김첨지",
  "quiz_type": "ox"
}
```

`quiz_type`은 `ox`, `multiple_choice`, `essay` 중 하나입니다.

### POST /evaluate_quiz

퀴즈 답안을 평가합니다.

```json
{
  "book_title": "운수좋은날",
  "character_name": "김첨지",
  "quiz_type": "ox",
  "user_answer": "O"
}
```

## 사용 가능한 작품/캐릭터

- `운수좋은날` / `김첨지`
- `인어공주` / `인어공주`
- `성냥팔이소녀` / `성냥팔이소녀`
- `엄지공주` / `엄지공주`
- `동백꽃` / `화자`, `점순이`
- `시골쥐서울구경` / `시골쥐`
- `미운아기오리` / `미운아기오리`, `미운 아기 오리`
- `메밀꽃필무렵` / `허생원`
- `날개` / `화자`
- `심봉사` / `심봉사`

캐릭터명은 공백 차이를 일부 보정합니다. 예를 들어 `미운아기오리`와 `미운 아기 오리`는 같은 이름으로 처리됩니다.

## 파일 역할

- `app.py`: Flask API 진입점
- `chatbot_sql.py`: MySQL 대화 기록을 사용하는 채팅 로직
- `chatbot.py`: JSON 파일 대화 기록을 사용하는 이전/로컬 테스트용 채팅 로직
- `quiz.py`: 퀴즈 질문 조회와 답안 평가
- `template.py`: 캐릭터 대화 프롬프트 생성
- `character.py`: 캐릭터 프롬프트와 퀴즈 데이터
- `utils.py`: BGE-M3 임베딩, Chroma 검색, Ollama/OpenAI 생성 모델 초기화
- `rebuild_chroma_bge_m3.py`: 기존 청크를 BGE-M3 인덱스로 변환
