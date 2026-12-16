"""Сравнение разных записей одной суммы и встречных предложений в диалоге."""

import math
import re

from .prices import value


def amount(text):
    lower = text.lower()
    m = re.fullmatch(r"(\d+)\s*м\.?\s*(\d{2,3})(?:\s*(?:т|тыс|тысяч))?", lower)
    if m:
        return int(m[1]) * 1_000_000 + int(m[2]) * 1000
    return value(lower)


def money_ratio(a, b):
    if not a or not b:
        return 0
    ratio = a / b
    return ratio / 1000 ** round(math.log(ratio, 1000))


EVIDENCE = re.compile(
    r"(?:на руках|бюджет|мой (?:предел|потолок)|(?:это )?максим(?:ум|ально)|все что могу|"
    r"наличными|наличка|даю\b|заберу|предложить|куплю|давайте|готов[ыа]? (?:купить|забрать)|"
    r"по рукам|собрал\w*|набрали сумм\w*|возьму\b|беру за|больше нет|готов[аы]? дать)"
)
NOT_CURRENT = re.compile(
    r"(?:(?:вчера|в прошлом году|раньше|уже) (?:брал|взял|покупал|предлагал)|"
    r"приедут (?:смотреть|забирать)|предлагают|продавал[аи]?|покупал[аи]?|"
    r"предлагали|другие заберут|хотят забрать|уйд[её]т|можно (?:продать|реализовать)|"
    r"на перепродажу|вложени\w*|оценка авито|авито оценивает)"
)


def rank(chat, spans, prob):
    """Меняем оценки на месте. Исходная запись цены сохраняется."""
    active = [i for i, p in enumerate(prob) if p >= 0.31]
    if len(active) < 2:
        return
    amounts = {i: amount(spans[i].text) for i in active}
    previous = prob.copy()
    for i in active:
        s = spans[i]
        t = chat.messages[s.index]["text"].lower()
        left = t[max(0, s.start - 35) : s.start]
        right = t[s.end : s.end + 40]
        context = left + " " + right
        if NOT_CURRENT.search(left):
            prob[i] *= 0.55
            continue
        if re.search(
            r"^(?:[\s.!,-]+(?:это|мой|у меня|но)){0,2}[\s.!,-]+(?:максимально|максимум|потолок|не больше|край)\b",
            right,
        ):
            prob[i] += 0.32
        bonus = 0
        for j in active:
            if j == i:
                continue
            ratio = money_ratio(amounts[i], amounts[j])
            if s.index == spans[j].index and 1 < ratio <= 2:
                # Границы диапазона могут быть записаны в любом порядке.
                a, b = sorted((s, spans[j]), key=lambda sp: sp.start)
                if t[a.end : b.start].strip() in {"-", "–", "—", "до"}:
                    bonus = max(bonus, 0.35)
            if abs(ratio - 1) < 0.00001 and len(s.text) > len(spans[j].text):
                detail = chat.vertical in ("Goods", "Services") or (
                    re.search(r"[а-яё₽$€]", s.text.lower())
                    and not re.search(r"[а-яё₽$€]", spans[j].text.lower())
                )
                if previous[i] >= 0.45 and detail:
                    bonus = max(bonus, 0.21 if i < j else 0.06)
            if 1.001 < ratio <= 1.55 and s.index > spans[j].index and previous[i] >= 0.44:
                higher = any(
                    1.001 < money_ratio(amounts[k], amounts[i]) <= 1.55 and previous[k] > 0.42 for k in active
                )
                if not higher and (EVIDENCE.search(context) or not re.sub(r"\W", "", context)):
                    bonus = max(bonus, 0.26)
        prob[i] += bonus
