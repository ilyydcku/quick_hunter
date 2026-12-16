"""Manual audio diagnostic. No background recording or network requests."""

import argparse
from pathlib import Path

from .audio import capture, rms, save_wav


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка захвата учебного аудио.")
    parser.add_argument("--seconds", type=int, default=5, choices=range(1, 31),
                        metavar="1-30")
    parser.add_argument("--output", type=Path, help="Необязательный новый WAV-файл")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Файл уже существует.")
    try:
        consent = input("Подтвердите разрешение на запись (да/нет): ")
        if consent.strip().lower() != "да":
            print("Запись отменена.")
            return 0
        samples = capture(args.seconds)
        print(f"Получено отсчётов: {len(samples)}; RMS: {rms(samples):.5f}")
        if args.output is not None:
            save_wav(args.output, samples)
            print(f"Сохранено: {args.output}")
        return 0
    except (EOFError, KeyboardInterrupt):
        print("\nЗапись отменена.")
        return 1
    except Exception as exc:
        print(f"Ошибка аудио: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
