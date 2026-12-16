"""Offline command-line demonstration."""

from .providers import MockProvider
from .session import Session


def main() -> None:
    print("Quick Hunter v0.1 — тестовый режим, без подключения к ИИ.")
    try:
        prompt = input("Промпт (Enter — по умолчанию): ")
        session = Session(MockProvider(), prompt)
        print("Введите вопрос. Для выхода введите /exit.")
        while True:
            question = input("\nВопрос: ").strip()
            if question == "/exit":
                break
            if not question:
                continue
            print(session.ask(question))
    except (EOFError, KeyboardInterrupt):
        print("\nСессия завершена.")


if __name__ == "__main__":
    main()
