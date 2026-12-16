"""Session prompt and bounded conversation history."""

from collections import deque

from .providers import AnswerProvider, Message


class Session:
    def __init__(self, provider: AnswerProvider, prompt: str, max_turns: int = 5):
        if max_turns < 1:
            raise ValueError("max_turns must be positive")
        self._provider = provider
        self._prompt = prompt.strip() or "Отвечай на русском языке кратко и понятно."
        self._history: deque[Message] = deque(maxlen=max_turns * 2)

    @property
    def history(self) -> tuple[Message, ...]:
        return tuple(self._history)

    def ask(self, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("Вопрос не может быть пустым.")
        user = Message("user", question)
        messages = (Message("system", self._prompt), *self._history, user)
        response = self._provider.answer(messages)
        if not isinstance(response, str) or not response.strip():
            raise ValueError("Поставщик вернул пустой или некорректный ответ.")
        self._history.extend((user, Message("assistant", response)))
        return response
