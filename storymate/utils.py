import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_API_KEY")
if OPENAI_API_KEY:
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

logger = logging.getLogger(__name__)
EMBEDDING_MODEL = "bge-m3"
EMBEDDING_DIR = "embedding_bge_m3"
METADATA_EMBEDDING_DIR = "embedding_metadata_bge_m3"
CHUNK_EXPERIMENT_DIR = "chunk_experiments_bge_m3"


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


def initialize_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        client_kwargs={"timeout": 120.0},
    )


def initialize_chroma_db(persist_directory: str | Path, *, create: bool = False) -> Chroma:
    if not create and not (Path(persist_directory) / "chroma.sqlite3").is_file():
        raise FileNotFoundError(f"BGE-M3 인덱스를 찾을 수 없습니다: {persist_directory}")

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
    """BGE-M3 코사인 유사도로 검색하는 Retriever를 반환합니다."""
    return db.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"score_threshold": 0.5, "k": k}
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

    raise ValueError(f"지원하지 않는 STORYMATE_LLM_PROVIDER입니다: {provider!r} (ollama 또는 openai)")
