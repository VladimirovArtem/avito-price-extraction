"""Проверка спорных предложений с учётом категории и ближайших реплик."""

import re

from .confirmation import check, local
from .negotiation import reconsider
from .offers import amount, money_ratio
from .prices import original_price
from .rates import with_rate

REJECT = re.compile(
    r"не позвол\w*|не (?:потяну|готов\w*|осил\w*|хват\w*|могу)|уже (?:купил\w*|наш\w*)|"
    r"раньше|продам|продавал\w*|брал[аи]?|наш[её]л|прода[ею]т|дорого|доплат\w*|скидк\w*"
)
COMMIT = re.compile(
    r"\b(?:заберу|возьму|куплю|купил[аи]? бы|бы купил[аи]?|готов\w* (?:взять|купить)|"
    r"предлагаю|могу предложить|бюджет\w*|устроит|устраивает|продадите|отдадите|"
    r"договоримся|рассчитываю|в районе|даю)\b"
)


def guarded_goods(chat, spans, base, alternative):
    if alternative == base:
        return base
    if alternative == "NONE":
        # Для удаления цены требуем, чтобы и контекст указывал на уточнение прайса.
        new, reason = reconsider(chat, spans, base)
        return new if reason in {"уточнение прайса", "уточнение стоимости", "наличие"} else base
    for sp in spans:
        if original_price(chat, sp, refine=True, extended_rules=True) != alternative:
            continue
        left, right = local(chat, sp)
        phrase = left[-60:] + " " + right[:55]
        if REJECT.search(phrase) or re.match(r"^(?:час|шт|кг|км|мм|см|гб|gb|лет|год|%|:\d)", right):
            continue
        if base != "NONE":
            # Переписываем прежнюю цену только при уточнении той же суммы.
            if abs(money_ratio(amount(base), amount(alternative)) - 1) > 1e-6:
                continue
            if len(alternative) <= len(base) or not re.search(r"руб|тыс|₽|тр\b", alternative, re.IGNORECASE):
                continue
        if COMMIT.search(phrase) or re.search(r"\b(?:закажу|оплачу|оформлю)\b", right):
            return alternative
    return base


def improve(chat, spans, base, alternative):
    if chat.vertical == "Services":
        return with_rate(chat, base)
    if chat.vertical == "Realty":
        return base
    if base == "NONE":
        updated, reason = check(chat, spans, base)
        if reason == "границы бюджета":
            return updated
    if chat.vertical == "Goods":
        return guarded_goods(chat, spans, base, alternative)
    updated, reason = reconsider(chat, spans, base)
    if reason in {
        "уточнение суммы",
        "уточнение прописью",
        "вопрос о доплате",
        "доплата при обмене",
        "разница в цене",
        "цена встречного товара",
        "чужое предложение",
    }:
        return updated
    return base
