"""Re-embed the existing StoryMate chunks with the local BGE-M3 model."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import chromadb

from utils import EMBEDDING_DIR, initialize_chroma_db

STORYMATE_DIR = Path(__file__).resolve().parent
BATCH_SIZE = 32


def read_source_documents(source_file: Path) -> dict:
    # Chroma can upgrade old SQLite schemas on open. Read from a snapshot.
    with TemporaryDirectory() as snapshot:
        with (
            closing(sqlite3.connect(f"{source_file.as_uri()}?mode=ro", uri=True)) as source,
            closing(sqlite3.connect(Path(snapshot) / source_file.name)) as copy,
        ):
            source.backup(copy)

        client = chromadb.PersistentClient(path=snapshot)
        try:
            collection = client.get_collection("langchain", embedding_function=None)
            return collection.get(include=["documents", "metadatas"])
        finally:
            client.close()


def rebuild_collection(source_file: Path) -> int:
    data = read_source_documents(source_file)
    destination = source_file.parents[2] / EMBEDDING_DIR / source_file.parent.name
    db = initialize_chroma_db(destination, create=True)
    existing_ids = set(db.get(include=[])["ids"])
    if existing_ids.difference(data["ids"]):
        raise ValueError(f"원본에 없는 청크 ID가 포함되어 있습니다: {destination}")

    missing = [index for index, chunk_id in enumerate(data["ids"]) if chunk_id not in existing_ids]
    for offset in range(0, len(missing), BATCH_SIZE):
        batch = missing[offset:offset + BATCH_SIZE]
        # Chroma embeds these texts with the BGE-M3 function attached in utils.py.
        db.add_texts(
            texts=[data["documents"][index] for index in batch],
            metadatas=[data["metadatas"][index] or {} for index in batch],
            ids=[data["ids"][index] for index in batch],
        )

    print(f"{destination.relative_to(STORYMATE_DIR)}: {len(missing)}/{len(data['ids'])}개 새로 저장", flush=True)
    return len(data["ids"])


def main():
    sources = sorted(STORYMATE_DIR.glob("**/data/embedding/*/chroma.sqlite3"))
    if not sources:
        raise FileNotFoundError("기존 data/embedding Chroma 인덱스를 찾을 수 없습니다.")

    chunk_count = sum(rebuild_collection(source) for source in sources)
    print(f"BGE-M3 인덱스 {len(sources)}개 준비 완료 ({chunk_count}개 청크).")


if __name__ == "__main__":
    main()
