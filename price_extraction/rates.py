"""Ставка за единицу работы в категории услуг."""

import re
from collections import defaultdict

from .prices import candidates
from .speech import normalize

CURRENCY = re.compile(r"(?:руб(?:л(?:ей|я|ь))?|р|₽|€|\$)$", re.IGNORECASE)
PER_UNIT = re.compile(
    r"\s*/\s*(?:кг|килограмм|час|ч|мин|сутки|день|смену|км|шт|штуку|м[²2]?|тонну)\b", re.IGNORECASE
)
BUDGET = re.compile(r"\b(?:бюджет\w*|расс?читыва\w*|уложиться|могу заплатить|готов платить)\b")
REJECTION = re.compile(r"\b(?:дорого|дороговато|не потяну|не готов\w*|не подходит|выше бюджета)\b")


def with_rate(chat, previous):
    """Сохраняем единицу тарифа, только если покупатель назвал бюджет однозначно."""
    if chat.vertical != "Services":
        return previous

    forms = defaultdict(set)
    offers = set()
    for span in candidates(chat):
        if not CURRENCY.search(span.text):
            continue
        text = chat.messages[span.index]["text"]
        unit = PER_UNIT.match(text, span.end)
        if not unit:
            forms[span.text].add(span.text)
            continue
        full = text[span.start : unit.end()]
        forms[span.text].add(full)
        left = normalize(text[: span.start])
        # Бюджет может быть указан в той же фразе или в ответе на вопрос исполнителя.
        last = chat.messages[span.index - 1] if span.index else None
        question = normalize(last["text"]) if last and last["side"] else ""
        answer = (
            not left
            and not text[unit.end() :].strip(" .!?")
            and ("?" in question or "какой" in question)
            and BUDGET.search(question)
        )
        if (BUDGET.search(left[-60:]) or answer) and not REJECTION.search(normalize(text)):
            offers.add((span.text, full))

    if len(offers) != 1:
        return previous
    price, full = offers.pop()
    if previous not in ("NONE", price) or len(forms[price]) != 1:
        return previous
    return full
