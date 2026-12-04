import os
import logging
import pymysql
from dotenv import load_dotenv
from character import character_prompts

# .env 파일 로드
load_dotenv()

def get_db_connection():
    db_user = os.getenv("DB_USER")
    db_password = os.getenv("DB_PASSWORD")
    missing_envs = [
        name for name, value in (("DB_USER", db_user), ("DB_PASSWORD", db_password)) if not value
    ]
    if missing_envs:
        raise ValueError(f"MySQL 환경변수가 누락되었습니다: {', '.join(missing_envs)}")

    try:
        port = int(os.getenv("DB_PORT", "3306"))
    except ValueError:
        raise ValueError("DB_PORT는 1~65535 사이의 정수여야 합니다.") from None
    if not 1 <= port <= 65535:
        raise ValueError("DB_PORT는 1~65535 사이의 정수여야 합니다.")

    return pymysql.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=port,
        user=db_user,
        password=db_password,
        database=os.getenv("DB_NAME", "chatdb"),
        charset=os.getenv("DB_CHARSET", "utf8mb4"),
        cursorclass=pymysql.cursors.DictCursor
    )


from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# 모듈에서 필요한 함수들을 임포트
from utils import (
    initialize_chroma_db, initialize_retriever, initialize_llm,
    find_embedding_base_path, initialize_embeddings, resolve_key
)
from dialogue_memory import (
    PAST_CONVERSATION, UNKNOWN_MEMORY_REPLY, WORK_REFERENCE, dialogue_rounds,
    grounded_messages, memory_abstention, memory_reply, mixed_source_messages, recheck_messages, retrieve_rounds,
)
from template import get_character_template

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
logger = logging.getLogger(__name__)




class ChatBot:

    # ✅ ChatBot 클래스 초기화
    def __init__(self, character_name, book_title, retrieval_mode: str = "default"):
        resolved_book_title = resolve_key(character_prompts, book_title)
        if not resolved_book_title:
            raise ValueError(f"'{book_title}' 작품 정보를 찾을 수 없습니다.")
        resolved_character_name = resolve_key(character_prompts[resolved_book_title], character_name)
        if not resolved_character_name:
            raise ValueError(f"'{book_title}'의 '{character_name}' 캐릭터 정보를 찾을 수 없습니다.")

        self.character_name = resolved_character_name
        self.book_title = resolved_book_title
        self.retrieval_mode = retrieval_mode
        self.final_retriever = None
        memory_mode = os.getenv("STORYMATE_DIALOGUE_MEMORY", "source_checked").strip().lower()
        self.remember_dialogue = memory_mode != "summary"
        self.recheck_dialogue = memory_mode != "chain_of_note"
        self.recover_dialogue = memory_mode == "source_checked"

        # 3) DB & 리트리버 초기화
        if retrieval_mode in {"hybrid", "final_rerank"}:
            from final_retriever import FinalRerankRetriever

            self.final_retriever = FinalRerankRetriever(
                base_dir=BASE_DIR,
                book_title=resolved_book_title,
                character_name=resolved_character_name,
                rerank=retrieval_mode == "final_rerank",
            )
        elif retrieval_mode == "default":
            base_path = find_embedding_base_path(BASE_DIR, resolved_book_title, resolved_character_name)
            self.q_db = initialize_chroma_db(f"{base_path}/예상질문_chroma_db")
            self.e_db = initialize_chroma_db(f"{base_path}/인물평가_chroma_db")
            self.n_db = initialize_chroma_db(f"{base_path}/전문_chroma_db")
            self.c_db = initialize_chroma_db(f"{base_path}/인물특성_chroma_db")

            self.q_retriever = initialize_retriever(self.q_db)
            self.e_retriever = initialize_retriever(self.e_db)
            self.n_retriever = initialize_retriever(self.n_db)
            self.c_retriever = initialize_retriever(self.c_db)
        else:
            raise ValueError(f"지원하지 않는 retrieval_mode입니다: {retrieval_mode}")

        # 4) 템플릿 & LLM
        self.prompt_template = get_character_template(resolved_book_title, resolved_character_name)
        self.llm = initialize_llm()

        # 5) 체인 결합 (PromptTemplate → LLM → StrOutputParser)
        self.chain = self.prompt_template | self.llm | StrOutputParser()




    # ✅ DB에서 대화 기록 불러오기
    def load_chat_history(self, session_id):
        """특정 세션의 대화 기록을 MySQL에서 불러옵니다."""
        with get_db_connection() as conn, conn.cursor() as cursor:
            cursor.execute(
                "SELECT role, content FROM conversations WHERE session_id = %s ORDER BY created_at, id",
                (session_id,),
            )
            return cursor.fetchall()

    def _save_messages(self, session_id, messages):
        with get_db_connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO conversations (session_id, role, content) VALUES (%s, %s, %s)",
                [(session_id, role, content) for role, content in messages],
            )
            conn.commit()

    def save_chat_history(self, session_id, role, content):
        self._save_messages(session_id, [(role, content)])

    def add_conversation(self, session_id, user_query, response):
        """질문과 답변을 한 트랜잭션으로 저장합니다."""
        self._save_messages(session_id, [("human", user_query), ("ai", response)])



    # ✅ 대화 내용을 요약하는 함수
    def format_chat_history(self, history):
        role_names = {
            "human": "사용자",
            "user": "사용자",
            "ai": self.character_name,
            "assistant": self.character_name,
        }
        return "\n".join(
            f"{role_names.get(msg.get('role'), msg.get('role', 'unknown'))}: {msg.get('content', '')}"
            for msg in history
        )


    def summarize_history(self, session_id, *, history=None):
        """
        특정 세션의 대화 기록을 MySQL에서 불러와 요약하는 함수
        """

        if history is None:
            history = self.load_chat_history(session_id)


        if not history:
            return "이전 대화 기록이 없습니다."

        # 요약할 텍스트 변환 (role을 붙여서 정리)
        conversation_text = self.format_chat_history(history)

        # 요약 프롬프트 설정
        summary_prompt = (
        """
        [이전 대화 요약]
        - 마크다운 형식으로 작성합니다.
        - 사용자의 정보와 대화 주제를 강조하여 chat_history를 요약합니다.

        chat_history : {conversation_text}"""
        )

        # 요약 실행
        summary_chain = ChatPromptTemplate.from_template(summary_prompt) | self.llm | StrOutputParser()
        summary = summary_chain.invoke({"conversation_text": conversation_text})

        logger.info("[대화 요약]: %s", summary)
        return summary 



    # ✅ 최종 답변 생성 함수
    def get_answer(self, session_id: str, user_query: str, chat_history_override=None, save_history: bool = True) -> str:
        """
        세션 ID 기반으로 DB 검색 후, 캐릭터 템플릿과 LLM으로 답변 생성
            """
        
        if not isinstance(user_query, str) or not user_query.strip():
            return "오류: 질문이 없습니다."

        logger.info("get_answer()에서 user_query 확인: %s (type: %s)", user_query, type(user_query))

        history = None
        response = ""
        memory_context = ""
        if self.remember_dialogue and chat_history_override is None:
            history = self.load_chat_history(session_id)
            response, memory_context = self.answer_from_history(history, user_query)
        if not response:
            input_data, _ = self.prepare_answer(
                session_id, user_query, chat_history_override, history=history, memory_context=memory_context,
            )
            if memory_context:
                excerpts = [input_data[f"context_doc{index}"] for index in range(1, 5)]
                result = self.llm.invoke(mixed_source_messages(
                    self.character_name, user_query, memory_context, excerpts,
                ))
                response = StrOutputParser().invoke(result).strip()
            if not response:
                response = self.chain.invoke(input_data)
        if save_history:
            self.add_conversation(session_id, user_query, response)
        return response

    def answer_from_history(self, history, query):
        asks_about_history = bool(PAST_CONVERSATION.search(query))
        asks_about_work = bool(WORK_REFERENCE.search(query)) or (
            "".join(self.book_title.split()) in "".join(query.split())
        )
        if asks_about_work and not asks_about_history:
            return "", ""
        rounds = dialogue_rounds(history)
        if not rounds:
            return (UNKNOWN_MEMORY_REPLY, "") if asks_about_history and not asks_about_work else ("", "")
        embeddings = initialize_embeddings()
        selected = retrieve_rounds(rounds, query, embeddings)
        parser = StrOutputParser()
        result = self.llm.invoke(grounded_messages(self.character_name, query, selected))
        output = parser.invoke(result)
        answer, evidence = memory_reply(output, selected)
        if asks_about_work:
            memory = self.format_chat_history(message for item in evidence for message in item["messages"])
            return "", memory
        had_grounded_draft = bool(answer)
        if had_grounded_draft and self.recheck_dialogue:
            reviewed = self.llm.invoke(recheck_messages(query, rounds, selected, evidence))
            revised = parser.invoke(reviewed).strip()
            if memory_abstention(revised):
                answer = ""
            elif revised:
                answer = revised
        if answer:
            return answer, ""
        if self.recover_dialogue and had_grounded_draft:
            from memory_recovery import recover_answer

            recovered = recover_answer(rounds, query, embeddings, lambda messages: parser.invoke(self.llm.invoke(messages)))
            if recovered:
                return recovered, ""
        if asks_about_history:
            return UNKNOWN_MEMORY_REPLY, ""
        return "", ""

    def prepare_answer(self, session_id: str, user_query: str, chat_history_override=None, *,
                       history=None, memory_context=""):
        if self.final_retriever is not None:
            contexts = self.final_retriever.retrieve_contexts(user_query)
            retrieved = contexts.pop("retrieved")
        else:
            retrievers = {
                "doc1": self.n_retriever, "doc2": self.e_retriever,
                "doc3": self.c_retriever, "doc4": self.q_retriever,
            }
            contexts = {}
            retrieved = []
            for doc_id, retriever in retrievers.items():
                documents = retriever.invoke(user_query)[:2]
                contexts[f"context_{doc_id}"] = "\n\n".join(doc.page_content for doc in documents)
                retrieved.extend(
                    {"doc_id": doc_id, "chunk_id": doc.metadata.get("chunk_id") or doc.id,
                     "text": doc.page_content}
                    for doc in documents
                )
        # 이전 대화 내용 요약
        if memory_context:
            summarized_history = memory_context
        elif chat_history_override is None:
            summarized_history = self.summarize_history(session_id, history=history)
        elif chat_history_override:
            summarized_history = self.format_chat_history(chat_history_override)
        else:
            summarized_history = "이전 대화 기록이 없습니다."

        return {**contexts, "query": user_query, "chat_history": summarized_history}, retrieved
