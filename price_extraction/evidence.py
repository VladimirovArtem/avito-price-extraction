"""Дополнительные признаки прямого предложения, скидки и частичной оплаты."""

import re
from collections import Counter
from dataclasses import dataclass

from .offers import amount, money_ratio
from .speech import MONEY, normalize


@dataclass(frozen=True)
class Context:
    left: str
    right: str
    previous_seller: str
    next_seller: str
    next_buyer: str

    @property
    def tail(self):
        return self.right.lstrip(" .,!;:–—-")


def around(chat, messages, span):
    index = span.index
    raw = chat.messages[index]["text"]
    # Пустые сообщения после удаления вложений не прерывают вопрос продавца.
    preceding = next(
        (
            messages[j]
            for j in range(index - 1, max(-1, index - 14), -1)
            if chat.messages[j]["side"] and messages[j]
        ),
        "",
    )

    def following(seller):
        return " ".join(
            messages[j]
            for j in range(index + 1, min(index + 4, len(messages)))
            if chat.messages[j]["side"] == seller and messages[j]
        )[:180]

    return Context(
        normalize(raw[: span.start])[-100:],
        normalize(raw[span.end :])[:100],
        preceding,
        following(True),
        following(False),
    )


def excluded(ctx, chat, earlier, number, buyer):
    """Отсекаем расходы сверх цены, перепродажу и уточнение сметы."""
    left, right, tail = ctx.left, ctx.right, ctx.tail
    after, more = ctx.next_seller, ctx.next_buyer
    if re.search(
        r"\b(?:стоимость доставки|доставка|за доставку|на доставку)\b[^.,!?0-9]{0,28}$", left
    ) and not re.search(r"товар|куплю|заберу|отдадите", left[-24:]):
        return True
    if re.match(
        r"^(?:(?:отдам|дам|внесу|заплачу|могу|сразу|сейчас|наличными) ){0,4}(?:остальн\w*|остаток) (?:по |буду |отдам |частями |в |до )",
        tail,
    ):
        return True
    if (
        chat.vertical == "Transport"
        and re.search(r"\b(?:в рассрочку|рассрочк\w*|ежемесячн\w*|первый взнос)\b", buyer)
        and (
            re.search(r"\bпо$", left)
            and re.match(r"(?:потяну|смогу|в месяц|ежемесячно|буду)", tail)
            or re.match(r"^сразу могу (?:внести|дать)", tail)
        )
    ):
        return True
    if re.search(r"(?:не могу|смогу|не получится) продать (?:потом )?за$", left) or re.search(
        r"(?:на перепродажу|перепродам) за$", left
    ):
        return True
    if re.search(r"\b(?:уступите|уступишь|скинете|сбросите)$", left) and any(
        re.search(
            r"\b(?:скидк\w*|скин\w*|уступк\w*)(?: (?:в|на))?$",
            normalize(chat.messages[t.index]["text"][: t.start]),
        )
        and abs(money_ratio(amount(t.text), number) - 1) < 1e-6
        for t in earlier
    ):
        return True
    if (
        re.search(r"\b(?:цен[ау]|стоимость|в какую сумму)\s*$", left)
        and re.match(r"^\?+$", right)
        and re.match(r"^(?:да[, .]+)?все верно", after)
    ):
        return True
    if re.search(r"\bполучается за(?: \d+(?:-\d+)*-)?$", left) and re.search(
        r"(?:можно|реально) (?:сделать|уложиться|купить)\?.{0,14}буду знать", right
    ):
        return True
    return bool(
        re.match(r"^за \w+ предложили\b", tail)
        and re.search(r"\bспасибо\b", left)
        and re.match(r"^(?:неинтересно|не интересно|откажусь)", more)
    )


def supported(ctx, vertical, raw_score, number, unit, unique_price):
    """Ищем подтверждение слабой ставки в текущей и соседних репликах."""
    left, right, tail = ctx.left, ctx.right, ctx.tail
    after, more, prev = ctx.next_seller, ctx.next_buyer, ctx.previous_seller
    bare = not left and not right.strip(" .!?")
    if re.search(
        r"\b(?:у меня|у нас|мой|нам|мне|для меня|для нас|всего|максимум|макс|бюджет)(?: есть| максимум| только| на руках)?[: ]*$",
        left,
    ) and re.match(r"^(?:это |мой )?(?:потолок|предел|максимум|все что (?:могу|есть))\b", tail):
        return True
    if (
        re.search(r"\b(?:тысячи?|тыщ[иу]?|тыс|миллион\w*|рублей|сотен|т[.]?р[.]?) (?:за|до|по)$", left)
        and not tail.strip(" ?!.)")
        and raw_score > 0.12
    ):
        return True
    if (
        re.match(r"^обсуждаем\w*\s*\?", right)
        and (number >= 100 or unit)
        and re.search(r"заберу|готов|могу приехать|куплю|приеду|заеду", more + " " + tail)
    ):
        return True
    if (
        re.match(r"^(?:может |попробую |постараюсь )?(?:найду|соберу|наскребу|собрать|накоплю|наберу)\b", tail)
        and unit
        and raw_score > 0.10
    ):
        return True
    if (
        re.match(r"^(?:согласовано|согласован[нао]*|договорились)\b", tail)
        and re.search(r"(?:за|на|по)$", left)
        and raw_score > 0.25
    ):
        return True
    if (
        (bare or not left and re.match(r"^[/\\]р\.?$", right))
        and unit
        and re.fullmatch(
            r"(?:(?:а|и|ну|какая|ваша|какую|крайняя|последняя|минимальная|у вас|интересует) ){0,3}(?:цен[ау]|почем|сколько просите|ваши пожелания по цене|за сколько отдадите|ценник)\W*",
            prev,
        )
    ):
        return True
    if (
        unit
        and not right.strip(" .!?")
        and re.search(
            r"^(?:здравствуйте[,!. ]+|добрый день[,!. ]+)?(?:за |по )?(?:данную|такую|эт[ауой]+|вашу) (?:цен[уеа]|сумм[уеа])\W{1,4}(?:нет|не |предложить не|откаж|неинтересно)",
            after,
        )
    ):
        return unique_price
    if (
        not left
        and unit
        and re.match(r"^(?:памят[ьи]|гб|gb|состояние)", tail)
        and re.search(r"дешевле|такую цену|мало|дороже", after)
    ):
        return True
    if (
        vertical == "Transport"
        and number >= 100
        and re.search(r"\b\d+(?:[,.]\d+)?\s*(?:тр|тыс|т)?\s*(?:отдам|отдаю|могу отдать|край|последн)", after)
        and not left
        and "?" in tail
        and len(tail) < 36
        and raw_score > 0.10
        and not re.search(r"км|пробег|год|лошад|обмен|доплат", tail)
    ):
        return True
    if (
        vertical == "Transport"
        and unit
        and re.search(r"\bдо$", left)
        and not right.strip(".,!?")
        and raw_score > 0.15
        and re.search(r"бронь|залог|аренд", after)
    ):
        return True
    return bool(
        re.search(
            r"\b(?:хочу|можно|есть|думаю|интересует|надо|какой[ -]то|какая[ -]то)\b.{0,30}(?:тыщ|тысяч[иу]?) за$",
            left,
        )
        and re.match(r"^бы\b", tail)
    )


def higher_offer(ctx, vertical, score, raw_score, later, next_amount):
    """Увеличиваем ставку только при явном предложении со стороны клиента."""
    left, right, tail = ctx.left, ctx.right, ctx.tail
    if (
        vertical == "Realty"
        and re.search(r"\bрассмотреть (?:на |в )(?:лето|зиму|сезон|месяц)$", left)
        and re.match(r"^а на остальн", tail)
    ):
        return True
    if (
        re.search(
            r"\b(?:что получится за|могу подняться до|попробую собрать|готов поднять до|бюджет увелич\w* до)$",
            left,
        )
        and raw_score > 0.10
    ):
        return True
    if next_amount and re.search(r"\b(?:за|предлагаю|даю)$", left) and not tail.strip("? .!") and score > 0.40:
        return True
    if (
        re.match(r"^(?:готов[ыа]? |сегодня |могу |сразу ){0,3}(?:забрать|заберу|купить|куплю|возьму)\b", tail)
        and score > 0.65
    ):
        return True
    # Новое предложение должно относиться к самому предмету торга.
    if (
        later
        and score >= 0.20
        and (
            re.match(
                r"^(?:(?:ну|и|а|если|тогда|хорошо|ладно|давайте|ну а|может|хотя бы|ну давайте) )*(?:за|до|на|а|тогда|давайте|давай|может|пусть|пускай)$",
                left,
            )
            and re.fullmatch(
                r"(?:нет|тоже|тоже нет|договоримся|сойдемся|отдашь|отдадите|уступите)?\s*[?!.)(]+", right
            )
            or re.search(
                r"\b(?:максимум|потолок|предел|потолок могу дать|даю|могу отдать|предлагаю|могу предложить)[, .:!]*$",
                left,
            )
            and not tail.strip(" !.?()")
            or re.match(
                r"^(?:готов[аы]? рассмотреть|хочу вам предложить|могу предложить|могу отдать|готов[ыа]? отдать)(?:\b|$)",
                tail,
            )
            or re.search(r"\bза$", left)
            and re.match(
                r"^(?:(?:точно|уже) )?(?:договоримся|сойдемся|по рукам|заберу|отдадите|готов забрать)\b", tail
            )
            or re.fullmatch(r"(?:до|дам|даю|давай|давайте|могу дать|предлагаю|пускай|за)", left)
            and not tail.strip(" !.?()")
        )
        and not re.search(
            r"\b(?:бы|если бы|при условии|не готов|не могу|максимум за|доставк\w*|доплат\w*)\b", left
        )
    ):
        return True
    return bool(
        score >= 0.25
        and (
            re.fullmatch(
                r"(?:добрый день|доброе утро|добрый вечер|здравствуйте|здравствуй|привет|приветствую)?[,. !]*",
                left,
            )
            and re.match(r"^(?:отдашь|отдадите|рассмотрите|заберу|куплю|даю|хочу вам предложить)\b", tail)
            or re.search(r"\bвижу (?:цену|ценник)(?: в районе)?$", left)
            and not tail.strip(" !.?")
        )
    )


def rerank(chats, groups, mixed, adjusted, thresholds):
    """Не изменяем массивы базового ансамбля. Сравнение сумм не меняет текст ответа."""
    result = adjusted.copy()
    offset = 0
    for chat, spans in zip(chats, groups, strict=True):
        if not spans:
            continue
        end = offset + len(spans)
        scores = result[offset:end]
        raw = mixed[offset:end]
        offset = end
        messages = [normalize(x["text"]) for x in chat.messages]
        buyer = " ".join(t for t, x in zip(messages, chat.messages, strict=True) if not x["side"])
        units = Counter(sp.index for sp in spans if MONEY.search(sp.text))
        threshold = thresholds[chat.vertical]
        options = []
        backup = []
        for i, sp in enumerate(spans):
            number = amount(sp.text)
            if not number:
                continue
            ctx = around(chat, messages, sp)
            if excluded(ctx, chat, spans[:i], number, buyer):
                scores[i] = 0
                continue
            if scores[i] <= 0 or scores[i] < raw[i] * 0.55:
                continue
            if supported(ctx, chat.vertical, raw[i], number, bool(MONEY.search(sp.text)), units[sp.index] == 1):
                backup.append(i)
            options.append((i, number, ctx))
        if backup and max(scores) < threshold:
            idx = max(backup, key=scores.__getitem__)
            scores[idx] = threshold
        best = int(scores.argmax())
        if scores[best] < threshold:
            continue
        for i, number, ctx in options:
            if i == best or not 1.001 < money_ratio(number, amount(spans[best].text)) <= 1.65:
                continue
            nxt = spans[i].index + 1
            next_amount = spans[best].index == nxt and messages[nxt].strip(" ?!.") == normalize(
                spans[best].text
            )
            if higher_offer(ctx, chat.vertical, scores[i], raw[i], i > best, next_amount):
                scores[i] = scores[best] + 0.01
                best = i
    if offset != len(result) or offset != len(mixed):
        raise ValueError("Число оценок не совпадает с числом кандидатов")
    return result
