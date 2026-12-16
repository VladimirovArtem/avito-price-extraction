"""Обучить модели и извлечь максимальную цену покупателя из каждого диалога."""

import argparse
from collections import defaultdict
from pathlib import Path

from .evaluation import evaluate
from .files import load_chats, save_submission
from .training import fit_predict, fold_split


def report(name, chats, results):
    print(f"{name}, диалогов {len(chats)}")
    for label, preds in results.items():
        scores = evaluate(chats, preds)
        print(f"{label:13s}", "  ".join(f"{key}={score:.6f}" for key, score in scores.items()), flush=True)


def cross_validate(train, model_dir):
    pooled = []
    predictions = defaultdict(list)
    for fold in range(3):
        fit, holdout = fold_split(train, fold)
        results = fit_predict(fit, holdout, model_dir)
        report(f"Группа {fold}", holdout, results)
        pooled.extend(holdout)
        for label, preds in results.items():
            predictions[label].extend(preds)
    report("Все отложенные группы", pooled, predictions)


def main():
    parser = argparse.ArgumentParser(prog="python -m price_extraction", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Каталог с исходными CSV")
    parser.add_argument("--model-dir", type=Path, help="Локальная копия DistilRuBERT с токенизатором")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, default=Path("answer.csv"), help="Путь для записи answer.csv")
    mode.add_argument("--cv", action="store_true", help="Проверка на трёх группах train без записи CSV")
    args = parser.parse_args()
    if args.model_dir and not args.model_dir.is_dir():
        parser.error("Укажите существующий каталог с моделью")
    splits = ["train"] if args.cv else ["train", "val", "test"]
    for name in splits:
        path = args.data_dir / f"{name}.csv"
        if not path.is_file():
            parser.error(f"Отсутствует {path}. Укажите каталог исходных CSV через --data-dir")
        if not args.cv and args.output.resolve() == path.resolve():
            parser.error("Выходной файл совпадает с исходным CSV")

    train = load_chats(args.data_dir, "train")
    if args.cv:
        cross_validate(train, args.model_dir)
        return
    val, test = load_chats(args.data_dir, "val"), load_chats(args.data_dir, "test")
    results = fit_predict(train, val + test, args.model_dir)
    report("Валидация", val, {k: preds[: len(val)] for k, preds in results.items()})
    save_submission(test, results["Итог"][len(val) :], args.output)
    print(f"Проверено и записано {len(test)} строк в {args.output}")


if __name__ == "__main__":
    main()
