import os
import logging
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_API_KEY")
if OPENAI_API_KEY:
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

logger = logging.getLogger(__name__)
EMBEDDING_PROVIDER = os.getenv("STORYMATE_EMBEDDING_PROVIDER", "ollama").strip().lower()
SNOWFLAKE_MODEL = "Snowflake/snowflake-arctic-embed-l-v2.0"
EMBEDDING_MODEL = SNOWFLAKE_MODEL if EMBEDDING_PROVIDER == "snowflake" else "bge-m3"
EMBEDDING_SUFFIX = "snowflake" if EMBEDDING_PROVIDER == "snowflake" else "bge_m3"
EMBEDDING_DIR = f"embedding_{EMBEDDING_SUFFIX}"
METADATA_EMBEDDING_DIR = f"embedding_metadata_{EMBEDDING_SUFFIX}"
CHUNK_EXPERIMENT_DIR = f"chunk_experiments_{EMBEDDING_SUFFIX}"
EMBEDDING_SCORE_THRESHOLD = float(os.getenv(
    "STORYMATE_EMBEDDING_SCORE_THRESHOLD", "0.25" if EMBEDDING_PROVIDER == "snowflake" else "0.5"
))


def normalize_name(value: str) -> str:
    return "".join(str(value).split())


def resolve_key(data: dict, key: str):
    if key in data:
        return key

    normalized_key = normalize_name(key)
    for candidate in data:
        if normalize_name(candidate) == normalized_key:
            return candidate

    return None


def find_embedding_base_path(
    base_dir: str,
    book_title: str,
    character_name: str,
    allow_book_fallback: bool = True,
    *,
    directory_name: str = EMBEDDING_DIR,
) -> str:
    normalized_character_name = normalize_name(character_name)
    candidate_paths = [
        os.path.join(base_dir, book_title, character_name, "data", directory_name),
        os.path.join(base_dir, book_title, normalized_character_name, "data", directory_name),
    ]

    if allow_book_fallback:
        candidate_paths.append(os.path.join(base_dir, book_title, "data", directory_name))

    for path in candidate_paths:
        if os.path.isdir(path):
            return path

    raise FileNotFoundError(f"임베딩 데이터 경로를 찾을 수 없습니다: {candidate_paths[0]}")


class SnowflakeEmbeddings(Embeddings):
    def __init__(self, model_path: str, device: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_path, device=device, local_files_only=True)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    @lru_cache(maxsize=512)
    def _embed_query(self, text: str) -> tuple[float, ...]:
        vector = self.model.encode(text, prompt_name="query", normalize_embeddings=True, show_progress_bar=False)
        return tuple(vector.tolist())

    def embed_query(self, text: str) -> list[float]:
        return list(self._embed_query(text))


@lru_cache(maxsize=1)
def load_snowflake_embeddings(model_path: str, device: str) -> SnowflakeEmbeddings:
    return SnowflakeEmbeddings(model_path, device)


def initialize_embeddings() -> Embeddings:
    if EMBEDDING_PROVIDER == "snowflake":
        model_path = os.getenv("STORYMATE_SNOWFLAKE_MODEL_PATH", "").strip()
        if not model_path or not Path(model_path).is_dir():
            raise ValueError("Set STORYMATE_SNOWFLAKE_MODEL_PATH to the local Snowflake snapshot.")
        return load_snowflake_embeddings(model_path, os.getenv("STORYMATE_EMBEDDING_DEVICE", "cpu"))
    if EMBEDDING_PROVIDER != "ollama":
        raise ValueError(f"Unsupported embedding provider: {EMBEDDING_PROVIDER}")
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        client_kwargs={"timeout": 120.0},
    )


def initialize_chroma_db(persist_directory: str | Path, *, create: bool = False) -> Chroma:
    if not create and not (Path(persist_directory) / "chroma.sqlite3").is_file():
        raise FileNotFoundError(f"{EMBEDDING_MODEL} 인덱스를 찾을 수 없습니다: {persist_directory}")

    return Chroma(
        persist_directory=str(persist_directory),
        embedding_function=initialize_embeddings(),
        collection_metadata={"embedding_model": EMBEDDING_MODEL} if create else None,
        collection_configuration={"hnsw": {"space": "cosine"}} if create else None,
        create_collection_if_not_exists=create,
    )


def fetch_data(retriever, query: str, max_docs: int = 2) -> str:
    """
    retriever.invoke(query) 결과에서 최대 max_docs개의 문서만 추출,
    각 문서의 page_content를 하나의 문자열로 반환
    """

    if not isinstance(query, str):
        logger.warning("query 타입 오류: %s, 값: %s", type(query), query)
        return ""
    
    docs = retriever.invoke(query)
    results = []
    for i, doc in enumerate(docs):
        if i >= max_docs:
            break
        results.append(doc.page_content)
    return "\n\n".join(results)

def initialize_retriever(db, k: int = 3):
    """선택한 임베딩의 코사인 유사도로 검색합니다."""
    return db.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"score_threshold": EMBEDDING_SCORE_THRESHOLD, "k": k}
    )

def initialize_llm(temperature: float = 0, *, json_mode: bool = False):
    provider = os.getenv("STORYMATE_LLM_PROVIDER", "ollama").strip().lower()
    model = os.getenv("STORYMATE_LLM_MODEL", "").strip()

    if provider == "ollama":
        return ChatOllama(
            model=model or "qwen3:4b-q4_K_M",
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
            num_ctx=8192,
            reasoning=False,
            format="json" if json_mode else None,
            client_kwargs={"timeout": 120.0},
        )

    if provider == "openai":
        llm = ChatOpenAI(model=model or "gpt-4o", temperature=temperature)
        return llm.bind(response_format={"type": "json_object"}) if json_mode else llm

    if provider == "transformers":
        from local_qwen import LocalQwenChatModel

        model_path = os.getenv("STORYMATE_QWEN_MODEL_PATH", "").strip()
        if not model_path or not Path(model_path).is_dir():
            raise ValueError("Set STORYMATE_QWEN_MODEL_PATH to the local Qwen3 snapshot.")
        llm = LocalQwenChatModel(
            model_path=model_path,
            device=os.getenv("STORYMATE_LLM_DEVICE", "cpu"),
            quantization=os.getenv("STORYMATE_QWEN_QUANTIZATION", "none"),
            max_new_tokens=int(os.getenv("STORYMATE_LLM_MAX_NEW_TOKENS", "256")),
            temperature=temperature,
        )
        return llm.bind(json_mode=True) if json_mode else llm
    raise ValueError(f"지원하지 않는 STORYMATE_LLM_PROVIDER입니다: {provider!r}")
