import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage

from chatbot_sql import ChatBot
from dialogue_memory import (
    UNKNOWN_MEMORY_REPLY, clarification_evidence, dialogue_rounds, memory_reply, rank_dialogue_rounds, recheck_messages,
)
from memory_recovery import exact_span, recover_answer


class DialogueMemoryTests(unittest.TestCase):
    def setUp(self):
        self.history = [
            {"role": "human", "content": "매화로 해 줘."},
            {"role": "ai", "content": "매화로 적어 둘게."},
            {"role": "user", "content": "매화 대신 소나무로 바꿔 줘."},
            {"role": "assistant", "content": "소나무로 정했네."},
        ]
        self.bot = ChatBot.__new__(ChatBot)
        self.bot.character_name = "김첨지"
        self.bot.book_title = "운수좋은날"
        self.bot.remember_dialogue = True
        self.bot.recheck_dialogue = False
        self.bot.recover_dialogue = False
        self.bot.load_chat_history = Mock(return_value=self.history)
        self.bot.add_conversation = Mock()
        self.bot.llm = Mock()
        self.bot.prepare_answer = Mock(return_value=({f"context_doc{i}": "설렁탕" for i in range(1, 5)}, []))
        self.bot.chain = Mock()
        self.bot.chain.invoke.return_value = "작품 답변"
        self.bot.llm.invoke.return_value = AIMessage(content="근거: 2, user, 소나무로 바꿔 줘.\n답변: 소나무로 하지.")

    def test_rounds_preserve_legacy_roles_and_incomplete_turns(self):
        rounds = dialogue_rounds([self.history[1], self.history[0], *self.history[2:]])
        self.assertEqual([[msg["role"] for msg in item["messages"]] for item in rounds],
                         [["assistant"], ["user"], ["user", "assistant"]])

    def test_citation_must_name_an_available_round_and_speaker(self):
        rounds = dialogue_rounds(self.history[:1])
        self.assertEqual(memory_reply("근거: 1, assistant\n답변: 매화", rounds), ("", []))
        self.assertEqual(memory_reply("근거: 2, user\n답변: 매화", rounds), ("", []))
        self.assertEqual(memory_reply("근거: 1, user\n답변: 매화", rounds), ("매화", rounds))

    def test_cosine_similarity_and_ties_keep_original_candidates(self):
        rounds = dialogue_rounds(self.history)
        ranked = rank_dialogue_rounds(rounds, [[100, 100], [1, 0]], [2, 0])
        self.assertEqual([item["round"] for item in ranked], [2, 1])
        ranked = rank_dialogue_rounds(rounds, [[1, 0], [2, 0]], [2, 0])
        self.assertEqual([item["round"] for item in ranked], [1, 2])

    def test_unnumbered_note_must_quote_the_correct_speaker(self):
        rounds = dialogue_rounds(self.history)
        self.assertEqual(memory_reply('근거: user, "매화 대신 소나무로 바꿔 줘."\n답변: 소나무', rounds), ("소나무", rounds[1:]))
        self.assertEqual(memory_reply('근거: assistant, "매화 대신 소나무로 바꿔 줘."\n답변: 소나무', rounds), ("", []))

    def test_recovery_checks_whole_values(self):
        records = [{"round": 1, "messages": [{"role": "user", "content": "성호는 14개를 받았어."}]}]
        self.assertEqual(exact_span("4", records), ("", []))
        self.assertEqual(exact_span("14개를", records), ("14개를", [1]))

    @patch("memory_recovery.recovery_context")
    def test_recovery_requires_a_source_match_and_a_positive_verdict(self, retrieve):
        rounds = dialogue_rounds(self.history)
        retrieve.return_value = rounds
        invoke = Mock(side_effect=["대나무"])
        self.assertEqual(recover_answer(rounds, "최종 무늬는?", Mock(), invoke), "")
        self.assertEqual(invoke.call_count, 1)
        invoke = Mock(side_effect=["소나무로", "NO"])
        self.assertEqual(recover_answer(rounds, "최종 무늬는?", Mock(), invoke), "")
        invoke = Mock(side_effect=["소나무로", "YES"])
        self.assertEqual(recover_answer(rounds, "최종 무늬는?", Mock(), invoke), "소나무로")
        verifier_payload = invoke.call_args.args[0][-1].content
        self.assertIn("매화로 해 줘.", verifier_payload)
        self.assertIn("매화 대신 소나무로 바꿔 줘.", verifier_payload)

    @patch("chatbot_sql.initialize_embeddings")
    @patch("chatbot_sql.retrieve_rounds")
    @patch("memory_recovery.recover_answer")
    def test_recovery_is_only_called_for_a_grounded_answer_rejected_on_review(self, recover, retrieve, embeddings):
        self.bot.recover_dialogue = True
        self.bot.recheck_dialogue = True
        retrieve.return_value = dialogue_rounds(self.history)
        recover.return_value = "소나무"
        draft = self.bot.llm.invoke.return_value
        self.bot.llm.invoke.side_effect = [draft, AIMessage(content="소나무로 하지."),
                                          AIMessage(content="근거: 없음\n답변: 기록없음"),
                                          draft, AIMessage(content="UNKNOWN")]
        query = "도장 무늬를 뭐라고 정했지?"
        self.assertEqual(self.bot.get_answer("session", query, save_history=False), "소나무로 하지.")
        self.assertEqual(self.bot.get_answer("session", query, save_history=False), UNKNOWN_MEMORY_REPLY)
        recover.assert_not_called()
        self.assertEqual(self.bot.get_answer("session", query, save_history=False), "소나무")
        recover.assert_called_once()

    @patch("chatbot_sql.initialize_embeddings")
    @patch("chatbot_sql.retrieve_rounds")
    def test_a_prose_abstention_is_not_replaced_by_a_guessed_detail(self, retrieve, embeddings):
        self.bot.recheck_dialogue = True
        self.bot.recover_dialogue = True
        retrieve.return_value = dialogue_rounds(self.history)
        self.bot.llm.invoke.return_value = AIMessage(
            content="근거: 1, user, 매화로 해 줘.\n답변: 처음 고른 과일을 뭐라고 했는지 기억하지 못해요."
        )
        self.assertEqual(self.bot.get_answer("session", "처음 고른 과일은 뭐였지?", save_history=False), UNKNOWN_MEMORY_REPLY)
        self.bot.llm.invoke.assert_called_once()

    def test_a_cited_clarification_only_follows_within_its_session(self):
        rounds = dialogue_rounds(self.history)
        self.assertEqual(clarification_evidence(rounds, rounds[:1]), rounds[:1])
        rounds[0]["messages"][1]["content"] = "무엇으로 바꾸고 싶나?"
        self.assertEqual(clarification_evidence(rounds, rounds[:1]), rounds)
        prompt = recheck_messages("최종 무늬는?", rounds, rounds[:1], rounds[:1])[-1].content
        self.assertEqual(prompt.count("소나무로 바꿔 줘."), 1)
        self.assertIn("Linked clarification and reply:", prompt)
        rounds[0]["session"] = "earlier"
        rounds[1]["session"] = "later"
        self.assertEqual(clarification_evidence(rounds, rounds[:1]), rounds[:1])

    @patch("chatbot_sql.initialize_embeddings")
    @patch("chatbot_sql.retrieve_rounds")
    def test_review_can_correct_or_withhold_the_first_answer(self, retrieve, embeddings):
        retrieve.return_value = dialogue_rounds(self.history)
        self.bot.recheck_dialogue = True
        first = AIMessage(content="근거: 2, user, 소나무로 바꿔 줘.\n답변: 매화야.")
        query = "도장 무늬를 뭐라고 정했지?"
        self.bot.llm.invoke.side_effect = [first, AIMessage(content="소나무"), first, AIMessage(content="UNKNOWN.")]
        self.assertEqual(self.bot.get_answer("session", query, save_history=False), "소나무")
        self.assertEqual(self.bot.get_answer("session", query, save_history=False), UNKNOWN_MEMORY_REPLY)
        self.bot.prepare_answer.assert_not_called()

    @patch("chatbot_sql.initialize_embeddings")
    @patch("chatbot_sql.retrieve_rounds")
    def test_memory_response_saves_only_final_answer(self, retrieve, embeddings):
        retrieve.return_value = dialogue_rounds(self.history)
        query = "도장 무늬를 뭐라고 정했지?"
        self.assertEqual(self.bot.get_answer("session", query), "소나무로 하지.")
        self.bot.load_chat_history.assert_called_once_with("session")
        self.bot.add_conversation.assert_called_once_with("session", query, "소나무로 하지.")
        self.bot.prepare_answer.assert_not_called()

    @patch("chatbot_sql.initialize_embeddings")
    @patch("chatbot_sql.retrieve_rounds")
    def test_unsupported_memory_does_not_use_work_documents(self, retrieve, embeddings):
        retrieve.return_value = dialogue_rounds(self.history)
        self.bot.llm.invoke.return_value = AIMessage(content="근거: 없음\n답변: 서울이라고 했어.")
        reply = self.bot.get_answer("session", "내 동생 이름은 뭐였지?", save_history=False)
        self.assertEqual(reply, UNKNOWN_MEMORY_REPLY)
        self.bot.prepare_answer.assert_not_called()
        self.bot.add_conversation.assert_not_called()

    def test_clear_work_question_uses_original_chain(self):
        query = "작품에서 아내에게 준 음식이 뭐야?"
        self.assertEqual(self.bot.get_answer("session", query, save_history=False), "작품 답변")
        self.bot.llm.invoke.assert_not_called()
        self.bot.prepare_answer.assert_called_once_with("session", query, None, history=self.history, memory_context="")

    def test_empty_session_can_decline_explicit_memory_question(self):
        self.bot.load_chat_history.return_value = []
        self.assertEqual(self.bot.get_answer("session", "동생 이름은 뭐였지?", save_history=False), UNKNOWN_MEMORY_REPLY)
        self.bot.llm.invoke.assert_not_called()
        self.bot.prepare_answer.assert_not_called()

    @patch("chatbot_sql.initialize_embeddings")
    @patch("chatbot_sql.retrieve_rounds")
    def test_mixed_question_sends_original_cited_round_to_work_chain(self, retrieve, embeddings):
        retrieve.return_value = dialogue_rounds(self.history)
        query = "내가 바꿔 달라고 한 무늬와 작품에서 아내에게 준 음식이 각각 뭐야?"
        self.bot.llm.invoke.side_effect = [self.bot.llm.invoke.return_value, AIMessage(content="작품과 대화 답변")]
        self.assertEqual(self.bot.get_answer("session", query, save_history=False), "작품과 대화 답변")
        memory_context = self.bot.prepare_answer.call_args.kwargs["memory_context"]
        self.assertIn("사용자: 매화 대신 소나무로 바꿔 줘.", memory_context)
        self.assertIn("김첨지: 소나무로 정했네.", memory_context)
        self.assertNotIn("적어 둘게", memory_context)

    def test_explicit_history_override_keeps_original_path(self):
        reply = self.bot.get_answer("session", "무늬가 뭐였지?", chat_history_override=[], save_history=False)
        self.assertEqual(reply, "작품 답변")
        self.bot.load_chat_history.assert_not_called()
        self.bot.llm.invoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
