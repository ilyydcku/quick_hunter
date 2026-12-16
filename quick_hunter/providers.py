"""Replaceable answer provider; the mock never performs network requests."""

from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True, slots=True)
class Message:
    role: str
    content: str


class AnswerProvider(Protocol):
    def answer(self, messages: Sequence[Message]) -> str: ...


class MockProvider:
    def answer(self, messages: Sequence[Message]) -> str:
        return f"[Тестовый ответ, не ИИ] Вопрос получен: {messages[-1].content}"
