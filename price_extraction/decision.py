"""Общие для четырёх категорий правила корректировки оценок."""

import re

import numpy as np

from .intent import refine
from .offers import rank
from .prices import ARTIFACT, value

# Проверяем слова рядом с суммой. Скидка в другой части диалога
# не должна отменять предложение покупателя.
DISCOUNT = re.compile(
    r"(?:скидк[аиу]|скин(?:ете|уть|ьте)|сбросите|сторгуете|уступите на|поднять цену на|"
    r"сверху|доплат\w*|надбавк\w*|на доставку|первый взнос|выше рынка)"
    r"(?:\s+(?:в|на|максимум|примерно|почти|около)){0,2}$"
)
REJECTED = re.compile(
    r"^[\s,!.()–-]*(?:это\s+|я\s+|уже\s+|мне\s+|очень\s+){0,3}"
    r"(?:дорог[оав]|много\b|не (?:готов[а]?\b|куплю|заберу|возьму|потяну|смогу|устраива|осил[ию])|"
    r"допла[тч]|скидк|скин[еу]|наш[её]л уже|выходит за рамки)"
)
BUDGET = re.compile(
    r"(?:бюджет|рас+чит\w*|располага\w*|максимум|потолок|в пределах|ближе к|"
    r"не больше|не более|денег всего|у меня только|готов[ыа]? (?:на|платить)|"
    r"предлагаю|могу предложить|цену вижу|хотел[аи]? бы|хочется)"
    r"(?:[\s,:—-]+(?:на|до|за|в|около|примерно|только|это|у нас|в районе|не более))?[\s:,+≈-]*$"
)
ACCEPTABLE = re.compile(
    r"^[\s,!.–-]*(?:это\s+|сегодня\s+|я\s+|мы\s+|сейчас\s+|сразу\s+|не\s+){0,3}"
    r"(?:максимум|потолок|бюджет|на руках|наличк|готов (?:купить|забрать)|"
    r"куплю|заб[еи]р|возьму|даю\b|договоримся|отдадите|уступите|рассмотрите|сможем договориться|уложиться)"
)
PAST = re.compile(
    r"(?:покупал[аи]?|брал[аи]?|продан[аоы]?|стоил[аои]?|заплатил[аи]?|уехал[аои]?)\s+(?:за\s*)?$"
)
LIMIT = re.compile(r"^(?:это )?(?:край\b|не\s?больше|последняя цена|могу предложить|что есть налич\w*)")
ESTIMATE = re.compile(
    r"(?:авито[ -]?оценк[аи]|оценка авито|рыночная стоимость)"
    r"(?: у вас| от| в районе| примерно|[\s:–—-]|\d|[.,]|до)*$"
)
UPPER_BUDGET = re.compile(
    r"\b(?:макс(?:имум)?|бюджет|в пределах|могу предложить|рассчитываю на)"
    r"[\s:]*\d+(?:[.,]\d+)?\s*[-–—]$"
)


def adjust(chat, span, score):
    raw = chat.messages[span.index]["text"].lower()
    left = ARTIFACT.sub(" ", raw[: span.start])[-70:].rstrip()
    right = ARTIFACT.sub(" ", raw[span.end :])[:70].lstrip()
    if ESTIMATE.search(left):
        return score * 0.25
    if DISCOUNT.search(left) or REJECTED.search(right) or re.match(r"^.{0,28}\bдоплатить", right):
        return score * 0.12
    if re.search(r"(?:дорого|дороговато|не готов|не буду)\s*(?:покупать\s*)?за$", left):
        return score * 0.15
    if re.match(r"^уступите на (?:доставку|транспорт|дорогу)", right):
        return score * 0.08
    if re.search(r"\b(?:скидк[аиу]|уступите|скинете)\b", left[-20:]) and re.match(r"^на доставку", right):
        return score * 0.08
    if re.match(r"^.{0,20}\bост[ао]льн\w* (?:до|по|в |отдам|дашь|раскидаю|через|потом)", right):
        return score * 0.15
    if re.search(r"\b(?:мне|нам)$", left) and re.match(r"^,? (?:планиру|живу|работаю)|^лет\b", right):
        return score * 0.05
    if re.search(r"\b(?:залог|депозит|аванс|сумма кредита|получить кредит)\b.{0,10}$", left):
        return score * 0.2
    if re.search(r"\b(?:ваз|айфон|iphone|тойот[уа]|тойот[еы]|та[её]ту|телефон модели)\s*$", left):
        return score * 0.1
    if re.search(r"(?:что входит|в объявлении указано|у вас написано|сколько стоит)\b.{0,23}$", left):
        return score * 0.45
    if re.search(r"(?:не будь|если бы|была бы|был бы).{0,14}$", left) and "бы" in right[:14]:
        return score * 0.35
    if PAST.search(left) or re.match(r"^(?:это )?за (?:какую|что|какие)\b", right):
        return score * 0.25
    if re.search(r"(?:до конца|с начала|в конце|в начале)$", left) and re.fullmatch(r"20\d\d", span.text):
        return score * 0.05
    if re.search(r"рассроч", raw) and re.search(r"\bпо$", left):
        return score * 0.18
    if re.match(r"^(?:[.:]\d\d\b|%|мм\b|км\b|метров|см\b|человек|час[ао]?|лет\b|сотк|недел|месяц[аев])", right):
        return score * 0.15
    if re.match(r"^(?:но|а)\s+(?:могу|готов|сейчас|теперь)\b", right):
        return score * 0.45
    if re.search(r"\bошиб\w*[^.]{0,20}$", left) and score > 0.15:
        return 1.05
    if UPPER_BUDGET.search(left):
        return max(score, 0.75)
    if LIMIT.search(right) or re.search(r"\bинтерес(?:ен|на|но) за$", left):
        return score + 0.17
    if re.search(
        r"\b(?:цену вижу в|у нас только|не более|на руках есть|готов заплатить|могу собрать)$", left
    ) or re.match(r"^(?:потолок|на руках есть|есть наличными|мой максимум)\b", right):
        return max(score, 0.65)
    if re.search(r"\bза$", left) and re.match(r"^.{0,12}(?:сможем )?договори[мт]", right):
        return max(score, 0.70)
    if re.search(r"\b(?:у нас|у меня)$", left) and re.match(r"^есть\b", right):
        return min(1.0, score + 0.16)
    if re.search(r"\b(?:все|всё|оба|обе|вместе)\s*(?:\w+\s+)?за$", left):
        return min(1.0, score + 0.18)
    if re.search(r"\b(?:предложили|предлагают|предлагали)\s+за$", left) or re.match(
        r"^(?:за \w+ )?предложили\b", right
    ):
        return min(1.0, score + 0.14)
    if BUDGET.search(left) or ACCEPTABLE.search(right):
        return min(1.0, score * 1.12 + 0.12)
    if re.search(r"\bза\s*[+±-]+$", left):
        return max(score, 0.60)
    if re.search(r"\bза$", left) and re.search(
        r"сделать|сможете|возможность|давайте|готов|хочу|можно|куплю|сниму|поедете|арендовал", raw
    ):
        if re.search(r"\b(?:можно|можете|возможность|сможете)\b.{0,75}\bсделать\b.{0,38}\bза$", left):
            return max(score, 0.58)
        return min(1.0, score * 1.1 + 0.08)
    return score


def compare_offers(spans, scores):
    """При повторе суммы предпочитаем полную запись, при торге учитываем повышение ставки."""
    active = [i for i, p in enumerate(scores) if p >= 0.25]
    if len(active) < 2:
        return
    unadjusted = scores.copy()
    amounts = {i: value(spans[i].text.lower()) for i in active}
    for i in active:
        if not amounts[i]:
            continue
        higher_bonus = 0.0
        detail_bonus = 0.0
        for j in active:
            if i == j or not amounts[j]:
                continue
            ratio = amounts[i] / amounts[j]
            if ratio in (1, 1000, 1_000_000) and len(spans[i].text) > len(spans[j].text):
                detail_bonus = 0.10
            if min(unadjusted[i], unadjusted[j]) < 0.30:
                continue
            # В ответе на предыдущее предложение покупатели часто опускают слово «тысяч».
            if 500 < ratio < 2000:
                ratio /= 1000
            elif 0.0005 < ratio < 0.002:
                ratio *= 1000
            if 1.001 < ratio < 1.65:
                higher_bonus = max(higher_bonus, 0.15 if i > j else 0.06)
        scores[i] += higher_bonus + detail_bonus


def rescore(chats, groups, raw, thresholds):
    """Поднимаем оценку слабого кандидата, только если первый проход дал бы NONE."""
    result = np.array(raw, copy=True)
    offset = 0
    for chat, spans in zip(chats, groups, strict=True):
        parts = result[offset : offset + len(spans)]
        if not spans:
            continue
        boosts = []
        for i, sp in enumerate(spans):
            base = parts[i]
            score = adjust(chat, sp, base)
            refined = refine(chat, sp, base, score)
            parts[i] = min(score, refined)
            if refined > score:
                boosts.append((i, refined))
        compare_offers(spans, parts)
        if boosts and max(parts) < thresholds[chat.vertical]:
            i, floor = max(boosts, key=lambda pair: parts[pair[0]] + 0.3 * pair[1])
            parts[i] = max(parts[i], floor)
        if len(spans) >= 2:
            rank(chat, spans, parts)
        offset += len(spans)
    return result
