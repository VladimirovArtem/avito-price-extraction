"""Проверка суммы по соседним репликам без изменения исходного написания."""

import re

from .offers import amount, money_ratio
from .prices import PRICE, original_price
from .speech import ASK_LIMIT, MONEY, normalize

YES = re.compile(
    r"^(?:ок(?:ей)?|хорошо|договорились|соглас(?:ен|на|ны)|устраивает|бер[её]м|подходит|отлично|по рукам|ладно)\b"
)
APPROVE = re.compile(
    r"^(?:да|ок(?:ей)?|договорились|хорошо|принято|конечно|отлично|давайте|записал[аи]?|готово)\b"
)
OTHER_COST = re.compile(
    r"\b(?:скидк\w*|доплат\w*|залог\w*|солярк\w*|топлив\w*|бензин\w*|расход\w*|первый взнос)\b"
)
LOCAL_BARGAIN = re.compile(r"^(?:ял йиш|лур|лалур|далур|йиш) (?:юй|ду|бу|яц|дац)\b")


def local(chat, sp):
    text = chat.messages[sp.index]["text"]
    return normalize(text[: sp.start]), normalize(text[sp.end :])


def explicit_agreement(chat, sp):
    """Проверяем, назвал ли сам клиент сумму при подтверждении заказа."""
    if not (0 < sp.index < len(chat.messages) - 1) or not MONEY.search(sp.text):
        return False
    before = chat.messages[sp.index - 1]
    after = chat.messages[sp.index + 1]
    if not before["side"] or not after["side"]:
        return False
    left, right = local(chat, sp)
    if not YES.match(left) or not APPROVE.match(normalize(after["text"])):
        return False
    if re.search(
        r"\b(?:не|нет|только|дорого|правильно|получается|почему|ли|сколько|уточнить|точно|подумаю|спасибо)\b",
        left + " " + right,
    ):
        return False
    if right.startswith("?"):
        return False
    return any(
        MONEY.search(val[0]) and amount(sp.text) == amount(val[0]) > 0 for val in PRICE.finditer(before["text"])
    )


def recover(chat, span):
    left, right = local(chat, span)
    if (
        OTHER_COST.search(left[-35:] + " " + right[:35])
        or re.search(r"\bдоставк\w*[^,.!?]{0,20}$", left)
        or re.match(r"^(?:на |за )?доставк", right)
    ):
        return None
    if re.search(
        r"\b(?:не могу|не смогу|не готов[аы]?|не потяну|отказ\w*|дорого|не осилю)\b",
        left[-26:] + " " + right[:22],
    ):
        return None
    if explicit_agreement(chat, span):
        return "согласование"
    if (
        MONEY.search(span.text)
        and re.match(r"^(?:это )?(?:прямо? |мой |реально )*(?:край|максимум|потолок|предел)(?:\W|$)", right)
        and not re.search(r"\b(?:ваш|у вас|цена продавца)\b", left)
        and "?" not in right
    ):
        return "лимит"
    previous = chat.messages[span.index - 1] if span.index else None
    if (
        previous
        and previous["side"]
        and ASK_LIMIT.search(normalize(previous["text"]))
        and not left
        and MONEY.search(span.text)
        and re.match(r"^(?:за )?(?:шт\b|штук\w*|единиц\w*|кг\b|метр\w*|квадрат\w*)", right)
    ):
        return "цена за единицу"
    if (
        chat.vertical == "Services"
        and not left
        and amount(span.text) >= 100
        and re.search(r"\bесли да\b.{0,30}\b(?:можно на|запиш|запис|брониру|заброниру)", right)
    ):
        return "подтверждение записи"
    # В диапазоне берём именно правую границу, если она больше левой.
    interval = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:[-–—]|до)\s*$", left)
    if interval and amount(span.text) > 0 and money_ratio(amount(span.text), amount(interval[1])) > 1:
        prefix = left[: interval.start()].rstrip()
        if re.search(
            r"\b(?:до|бюджет|в пределах|интересно|могу предложить|готов дать|на руках|рассчитываю на)$", prefix
        ) and (
            re.match(r"^в зависимости от\b", right)
            or re.match(r"^[xх]?\s*тыс", right)
            and re.search(r"\b(?:купить|приобрести|заказать|снять)\b", prefix)
        ):
            return "границы бюджета"
        if re.search(r"в (?:этом|таком) диапазоне (?:я|мы) (?:бы )?(?:подумал|рассмотр|готов)", right):
            return "приемлемый диапазон"
    if (
        amount(span.text) > 0
        and LOCAL_BARGAIN.match(right)
        and any(r["side"] for r in chat.messages[span.index + 1 :])
    ):
        return "встречная цена"
    if (
        re.search(r"\b(?:аренда|аренду|арендовать|сниму|снять)\b", left)
        and re.search(r"\bна (?:год|месяц|\d+ мес\w*) по$", left)
        and amount(span.text) >= 1000
    ):
        return "аренда"
    if (
        re.search(r"\bв$", left)
        and re.match(r"^(?:мы )?уложи(?:мся|тесь)\b", right)
        and MONEY.search(span.text)
    ):
        return "лимит"
    if re.search(r"\bпо$", left) and re.fullmatch(r"можно\s*\?+", right) and amount(span.text) >= 100:
        return "встречная цена"
    if (
        re.match(r"^(?:устр?оит|интересу[ею]т)\b", right.lstrip(" .,!"))
        and amount(span.text) > 0
        and re.fullmatch(
            r"(?:(?:асс?алам\w*|алл?[еа]йк\w*|здравствуйте|добрый|день|вечер|привет|брат|за|а)\W*)*", left
        )
        and (MONEY.search(span.text) or re.search(r"\d[.,]\d{2,3}|\d+\s*м\b", span.text, re.IGNORECASE))
    ):
        return "короткая ставка"
    if (
        re.search(r"\bготов[аы]? (?:купить|забрать|взять|снять) за$|\b(?:лучше |сразу )взять за$", left)
        and not right.strip(" .!")
        and MONEY.search(span.text)
    ):
        return "готовность"
    return None


def expansion(chat, sp):
    """Окончание разговорной формы входит в сумму только в контексте торга."""
    msg = chat.messages[sp.index]["text"]
    suffix = msg[sp.end :]
    left, _ = local(chat, sp)
    ext = re.match(
        r"-?к[уа]\b(?=.{0,30}\b(?:отда[шд]|договорим|договорит|продад|возьм|забер|купл|уступ))",
        suffix,
        re.IGNORECASE,
    )
    if ext and sp.text.isdigit() and re.search(r"\bза$", left):
        return msg[sp.start : sp.end + ext.end()]
    return None


def detailed(chat, sp, spans):
    """Ищем другую запись той же суммы, если контекст подтверждает предложение."""
    if not sp.text.isdigit():
        return None
    for alt in spans:
        if len(alt.text) <= len(sp.text) or alt.index == sp.index:
            continue
        if abs(money_ratio(amount(alt.text), amount(sp.text)) - 1) > 1e-6:
            continue
        left, right = local(chat, alt)
        if re.search(
            r"было|раньше|покупал|предлагали|доставка|доплат|залог|пробег|перепрод|стоял[ао]?|продать потом|продавал",
            left[-34:],
        ):
            continue
        if re.search(r"\b(?:км|пробег|год|оборотов|долг|взнос|остаток|скидк\w*)\b", right[:30]):
            continue
        if (
            alt.index < sp.index
            and MONEY.search(alt.text)
            and (
                re.search(r"(?:\bза|\bдо|\bпредложить|\bпредлагаю|\bмогу дать|\bна руках|\bбюджет)$", left)
                or not left
                and "?" in right
                and len(right) < 38
            )
        ):
            return alt.text
        if (
            alt.index < sp.index
            and alt.text == sp.text + "000"
            and re.search(r"\bза$", left)
            and not right.strip(" !.?")
        ):
            next_left, next_right = local(chat, sp)
            if re.search(r"\bза$", next_left) and "торг" in next_right:
                return alt.text
        if (
            alt.index > sp.index
            and MONEY.search(alt.text)
            and re.search(r"(?:установите|сделайте|поставьте|меняйте|измените) цену$", left)
            and re.search(r"закажу|куплю|оплачу|заберу|оформлю", right)
        ):
            return alt.text
    return None


def earlier_offer(chat, chosen, spans):
    """Снижение ставки не отменяет более высокое предложение в начале диалога."""
    best = None
    for sp in spans:
        if sp.index >= chosen.index or not 1.001 < money_ratio(amount(sp.text), amount(chosen.text)) <= 1.65:
            continue
        left, right = local(chat, sp)
        if not re.fullmatch(
            r"(?:(?:здравствуйте|добрый день|доброе утро|привет|добрый вечер)\W*)?(?:за)?", left
        ):
            continue
        if re.fullmatch(r"(?:интересно|устроит|заберу|рассмотрите|предлагаю)[?!. ]*", right) and (
            best is None or money_ratio(amount(sp.text), amount(best.text)) > 1
        ):
            best = sp
    return best


def check(chat, spans, base):
    if base == "NONE":
        found = [(sp, why) for sp in spans if (why := recover(chat, sp))]
        if found:
            sp, why = max(found, key=lambda v: amount(v[0].text))
            return original_price(chat, sp, refine=True, extended_rules=chat.vertical != "Services"), why
    else:
        hits = [sp for sp in spans if sp.text == base]
        if hits and (higher := earlier_offer(chat, hits[0], spans)):
            return original_price(chat, higher, refine=True, extended_rules=chat.vertical != "Services"), "первая ставка"
        for sp in hits:
            if other := expansion(chat, sp):
                return other, "разговорная форма"
            if other := detailed(chat, sp, spans):
                return other, "запись суммы"
        if len(hits) == 1:
            left, right = local(chat, hits[0])
            replies = " ".join(normalize(m["text"]) for m in chat.messages if m["side"])
            if (
                right.startswith("+")
                and re.search(r"\b(?:обмен\w*|доплат\w*)\b", replies)
                and not re.search(r"коммун|ку\b|счетчик|свет|платеж|доставк", right)
            ):
                return "NONE", "обмен"
            if re.search(
                r"\b(?:мне|нам)\b.{0,20}\b(?:предложили|предлагают|давали|дают)(?: за)?$", left
            ) and re.search(r"к сожалению нет|мало\b|не устраивает|спасибо[, ]+нет", left):
                return "NONE", "чужая цена"
    return base, ""
