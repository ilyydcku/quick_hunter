"""Offline command-line demonstration."""

from . import __version__
from .providers import MockProvider
from .session import Session


def main() -> None:
    print(f"Quick Hunter v{__version__} — тестовый режим, без подключения к ИИ.")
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
