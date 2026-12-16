"""Чтение диалогов и проверка готового CSV."""

import csv
import json
import tempfile
from pathlib import Path

from .prices import VERTICALS, Chat

HEADER = ["chat_id", "target_price"]


def load_chats(data_dir, split):
    path = data_dir / f"{split}.csv"
    required = {"chat_id", "vertical", "payload"}
    if split != "test":
        required.add("target")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} — отсутствуют поля {sorted(missing)}")
        chats = []
        for row in reader:
            if not row["chat_id"] or row["vertical"] not in VERTICALS:
                raise ValueError(f"{path.name}, строка {reader.line_num} — неверный chat_id или категория")
            target = row["target"] if split != "test" else None
            chats.append(Chat(row["chat_id"], row["vertical"], json.loads(row["payload"]), target))
    if not chats:
        raise ValueError(f"Файл {path.name} пуст")
    return chats


def save_submission(chats, predictions, path):
    identifiers = [chat.chat_id for chat in chats]
    if not all(identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("Пустой или повторяющийся chat_id в тестовой выборке")
    for chat, text in zip(chats, predictions, strict=True):
        if not text or text != text.strip():
            raise ValueError(f"Пустой ответ или лишние пробелы в строке {chat.chat_id}")
        if text != "NONE" and not any(not m["side"] and text in m["text"] for m in chat.messages):
            raise ValueError(f"Такой цены нет в репликах покупателя в диалоге {chat.chat_id}")

    path.parent.mkdir(parents=True, exist_ok=True)
    # До замены результата перечитываем файл, в том числе цены с запятыми.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w+", encoding="utf-8", newline="", delete=False
    ) as stream:
        tmp = Path(stream.name)
        try:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            writer.writerows(zip(identifiers, predictions, strict=True))
            stream.seek(0)
            reader = csv.reader(stream)
            if next(reader) != HEADER:
                raise ValueError("Ошибочные имена столбцов")
            for row, key, text in zip(reader, identifiers, predictions, strict=True):
                if row != [key, text]:
                    raise ValueError(f"После записи CSV изменилась строка {key}")
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)
