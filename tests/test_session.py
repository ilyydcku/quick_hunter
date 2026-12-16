import unittest

from quick_hunter.providers import Message, MockProvider
from quick_hunter.session import Session


class RecordingProvider:
    def __init__(self):
        self.requests = []

    def answer(self, messages):
        self.requests.append(tuple(messages))
        return "Ответ"


class SessionTests(unittest.TestCase):
    def test_mock_is_explicitly_labeled(self):
        self.assertIn("Тестовый ответ", Session(MockProvider(), "").ask("Что такое SQL?"))

    def test_prompt_and_context(self):
        provider = RecordingProvider()
        session = Session(provider, "Кратко")
        session.ask("Первый вопрос")
        session.ask("Второй вопрос")
        self.assertEqual(provider.requests[-1], (
            Message("system", "Кратко"),
            Message("user", "Первый вопрос"),
            Message("assistant", "Ответ"),
            Message("user", "Второй вопрос"),
        ))

    def test_default_prompt(self):
        provider = RecordingProvider()
        Session(provider, " ").ask("Вопрос")
        self.assertIn("русском", provider.requests[0][0].content)

    def test_history_limit(self):
        session = Session(RecordingProvider(), "", max_turns=1)
        session.ask("Первый")
        session.ask("Второй")
        self.assertEqual(session.history, (
            Message("user", "Второй"), Message("assistant", "Ответ")
        ))

    def test_empty_question(self):
        provider = RecordingProvider()
        session = Session(provider, "")
        with self.assertRaises(ValueError):
            session.ask(" ")
        self.assertEqual(provider.requests, [])

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            Session(MockProvider(), "", max_turns=0)

    def test_failed_provider_does_not_mutate_history(self):
        class FailedProvider:
            def answer(self, messages):
                raise RuntimeError("offline")
        session = Session(FailedProvider(), "")
        with self.assertRaises(RuntimeError):
            session.ask("Вопрос")
        self.assertEqual(session.history, ())

    def test_empty_response_does_not_mutate_history(self):
        class EmptyProvider:
            def answer(self, messages):
                return ""
        session = Session(EmptyProvider(), "")
        with self.assertRaises(ValueError):
            session.ask("Вопрос")
        self.assertEqual(session.history, ())


if __name__ == "__main__":
    unittest.main()
