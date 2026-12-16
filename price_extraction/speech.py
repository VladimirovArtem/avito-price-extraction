"""Дополнительная проверка контекста при выборе цены из нескольких реплик."""

import re

from .offers import amount, money_ratio
from .prices import ARTIFACT, PRICE, Chat, Span

ASK_LIMIT = re.compile(
    r"\b(?:какой (?:у вас )?бюджет|какую (?:цену|сумму) (?:рассматриваете|предлагаете|хотели|хотите)|"
    r"(?:какая|какова?|сколько) (?:ваша |у вас )?(?:крайняя |минимальная )?цена(?: вас устроит)?|"
    r"сколько (?:у вас |сейчас |щас |вы )?(?:есть|денег|готовы|предложите|дадите|хотите за|хотели бы)|"
    r"(?:на какую|в какую) (?:сумму|стоимость|цену)|ваша (?:крайняя |последняя )?цена|"
    r"какой (?:у вас )?(?:предел|потолок)|какую сумму|какой бюджет вы рас+чит|"
    r"в (?:какой )?бюджет|ваши предложения|назовите (?:свою )?цену|цена за (?:авто|машину)|"
    r"по цене что|что (?:у вас )?по цене|дешевле (?:это )?сколько|сколько хочешь|сколько (?:вы )?предлагаете|"
    r"на (?:что|како\w+) (?:вы )?рас+чит|(?:сумму|денег) готовы|сколько (?:вы )?готовы (?:потратить|заплатить))"
)
TIME = re.compile(
    r"\b(?:время|когда|во сколько|сколько часов|записать|записаться|окошко|свободно|удобно|встреча|минут)\b|\d{1,2}:\d\d"
)
MONEY = re.compile(r"(?:[₽$€]|тыс|тыщ|млн|миллион|руб|\d\s*(?:[тркk]|тр|т\.р)\.?$)", re.IGNORECASE)
NUMBER_QUESTION = re.compile(
    r"\b(?:сколько (?:км|шт|штук|лет|дней)|какой (?:пробег|размер|год|метраж)|сколько (?:человек|гб))"
)
OFFER = re.compile(
    r"\b(?:куплю|покупаю|заберу|возьму|сниму|дам|даю|предлагаю|могу отдать|готов заплатить|плачу|готов платить|"
    r"интерес появится|интересно будет|готов рассмотреть|вижу цену|хотелось бы уложиться|уложиться|"
    r"предлагаю цену|сторговались|интересует (?:общая )?(?:цена|стоимость)|сойдемся|договоримся|имею на руках|бюджет)"
    r"(?: (?:за|по|в|до|на|около|максимум|примерно|не более|от|всего)){0,2}[\s,:—-]*$"
)
AFTER = re.compile(
    r"^(?:это |я |еще |уже |ну |сразу |сегодня ){0,2}(?:могу предложить|готов[аы]?([.!?,]|$)|"
    r"на руки\b|крайняя цена\b|куда (?:бы |б )?ни шло|куда (?:бы |б )?не шло|устраивает\b|подойдет\b|"
    r"сойдемся|округли\w* (?:вариант|можно)|предлагаю\b|по рукам|дам за|"
    r"куплю|возьму|заберу|хотелось бы|устроило бы|рас+матриваете|если цена не устраивает|потяну\b)"
)
REFER = re.compile(
    r"(?:\b(?:которая|которые|который|которое|тот что|те что|та что) (?:идет |идут |стоили )?за|"
    r"\b(?:уже |вчера )?(?:продал[аи]?|продано|продали|уже забирают|продана|купил[аи]?|покупал[аи]?) (?:все )?за|"
    r"\b(?:не отдам за|продают по|куплен за|спросил за|кто (?:захочет|предложит)|"
    r"кто согласится за|кто.{0,30}захочет|на (?:ремонт|доставку|запчасти) уйдет))\s*$"
)
NOT_PRICE = re.compile(
    r"^(?:в связи с чем|почему|за (?:обе?|все) или|это (?:за что|за какой)|пробег|(?:вы )?просите\??$|"
    r"я лучше (?:нов|куп)|(?:я )?уже (?:купил|взял|продал)|какая скорость|какой размер|"
    r"входит в стоимость|не (?:вытяну|уложусь|рассматриваю)|(?:это )?скидка|возмущ\w*)"
)
CLARIFY = re.compile(
    r"^(?:то есть|это|получается|правильно (?:понял[аи]?|понимаю)|итого|в смысле|вы хотите|цена получается|по цене)[ ,:?]*$"
)
BARE = re.compile(r"^(?:ну |тогда |да |хотя бы |примерно |около |за |до |в районе |на )*[\s,!?~.:+-]*$")
BUDGET_COMPARISON = re.compile(r"\b(?:наш[её]л|нашла|нашли|предложили|договорился|договорились)\b")
FAIR_PRICE = re.compile(
    r"^(?:(?:это|было бы|для меня|меня|вполне|я считаю|думаю) ){0,3}"
    r"(?:норма\b|нормально\b|нормальн\w* (?:цена|сумма|ценник)|устраивает\b|устроит\b|"
    r"приемлем\w*|адекватн\w+ цен\w+|по карману)"
)


def same_amount(text, number):
    """Сравниваем с репликой продавца с учётом пропущенных тысяч."""
    return any(abs(money_ratio(number, amount(x[0])) - 1) < 1e-6 for x in PRICE.finditer(text))


def normalize(text):
    return " ".join(ARTIFACT.sub(" ", text.lower().replace("ё", "е")).split())


def decision(chat: Chat, span: Span, base: float, score: float, context: list[str]) -> bool | None:
    """True допускает запасной вариант, False исключает сумму, None оставляет оценку без изменений."""
    index = span.index
    messages = chat.messages
    raw = messages[index]["text"]
    left = normalize(raw[: span.start])[-125:]
    tail = normalize(raw[span.end :])[:100]
    right = tail.lstrip(" .,:;!—-)(")
    text = span.text.lower()
    previous = context[index - 1] if index and messages[index - 1]["side"] else ""
    following = context[index + 1] if index + 1 < len(context) else ""
    buyer_follows = bool(following and not messages[index + 1]["side"])
    seller = " ".join(context[j] for j in range(max(0, index - 4), index) if messages[j]["side"])[-240:]
    has_money = bool(MONEY.search(text))
    number = amount(text)
    if not number:
        if re.search(
            r"\b(?:забрал[аи]? бы|бы забрал[аи]?|готов[ыа]? купить|куплю|заберу|взял[иа]? бы|купил[аи]? бы) за$",
            left,
        ) and re.search(r"тыс|тыщ|миллион|лям|сот", text):
            return True
        return None
    small = not has_money and number <= 24
    bare = not tail.strip(".,!? )(") and BARE.fullmatch(left + " ")
    limit = ASK_LIMIT.search(previous)
    # Уточнение условий и повтор цены продавца без согласия на покупку.
    if (
        "?" in tail
        and not buyer_follows
        and re.match(r"^(?:здравствуйте[.,! ]+)?цена за\b", following)
        and re.search(r"\bза$", left)
        and re.match(r"^на\b", right)
    ):
        return False
    if NOT_PRICE.match(right) or REFER.search(left):
        return False
    if re.search(r"\b(?:которые|который|которую|которое) (?:у вас )?за$", left) and re.search(
        r"подойд|цвет|размер|есть", right
    ):
        return False
    if (
        buyer_follows
        and re.match(r"^(?:я )?правильно (?:понимаю|понял[аи]?)\s*\?", following)
        and re.search(r"(?:цена|стоимость)$", left)
    ):
        return False
    if (
        buyer_follows
        and re.match(r"^цена[.?! ]*$", following)
        and re.search(r"что (?:вас )?(?:смутило|не устроило)", previous)
    ):
        return False
    if (
        re.search(r"\b(?:рост|размер|обхват|стельку|диаметр)\s*$", left)
        and not has_money
        and re.match(r"^(?:подойдет|подходит|есть)", right)
    ):
        return False
    if re.search(r"\b(?:фейк|развод|обман|завышена)\b", left) and re.search(
        r"\b(?:реально|на самом деле) за$", left
    ):
        return False
    if (
        index
        and not messages[index - 1]["side"]
        and re.search(r"\bдоплат\w*", context[index - 1])
        and not left
        and re.match(r"^(можем|можно|можно будет|сможем|тогда)", right)
    ):
        return False
    if (
        "?" in tail
        and (
            CLARIFY.fullmatch(left)
            or re.match(
                r"^(?:это )?(?:ваша |у вас )?(?:край(?:няя)?|окончательная|последняя)(?: цена)?(?: будет)?\s*\?",
                right,
            )
        )
        and not re.search(r"(?:устроит|можно|куплю|предлагаю|отда[дт]|готов|догов)", right)
    ):
        if same_amount(seller, number):
            return False
        if re.match(r"^(?:это )?(?:ваша |у вас )?край", right) and same_amount(
            " ".join(context[i] for i in range(index) if messages[i]["side"]), number
        ):
            return False
    if bare and small and TIME.search(previous) and not limit:
        return False
    if bare and NUMBER_QUESTION.search(previous) and not has_money and not limit:
        return False
    # Отрицание относится к расходам сверх предела.
    if re.search(r"\b(?:больше|выше|дороже)$", left) and re.match(
        r"^не (?:готов[аы]? (?:платить|дать|отдать)|могу (?:дать|заплатить|отдать)|потяну)", right
    ):
        return True
    if score < base * 0.55 or re.match(
        r"^(?:час|дн[яе]|недел|минут|кг|сотк|метр|км|шт|руб.*скидк|человек|запчаст|лет|год|%|[:]\d{2})", right
    ):
        return None
    if small and TIME.search(previous) and not limit:
        return None
    # Короткий вопрос о согласии относится к текущей сумме в конце предыдущей реплики.
    if (
        buyer_follows
        and has_money
        and not tail.strip(" .,:!?()")
        and re.fullmatch(
            r"(?:ну |так )?(?:да или нет|согласны?|согласен|договорились|устраивает|по рукам|устроит|подойдет|пойдет)\s*\?+[.?! ]*",
            following,
        )
        and not re.search(r"\b(?:доплат\w*|скидк\w*|доставк\w*|пробег)\b.{0,30}$", left)
    ):
        return True
    if re.search(
        r"(?:написано|написали|вы говорили|до этого|вчера|продавал|объявлени|авито оцен|в прошлом|в том году|за сколько|сколько стоит|кредит).{0,32}$",
        left,
    ):
        return None
    if re.search(r"\b(?:за|до|по)$", left) and FAIR_PRICE.match(right) and (has_money or number >= 100):
        return True
    if base < 0.055:
        return None
    if explicit_offer(left, tail, right, number, has_money, base):
        return True
    # Предложение может быть разбито на две реплики покупателя.
    if (
        bare
        and buyer_follows
        and re.match(
            r"^(?:я )?(?:готов[аы]?|забер[уе]|куплю|возьму|наличными|сразу заберу|на руках|могу дать)(?:[\s.!?,]|$)",
            following,
        )
    ):
        return True
    if limit and base > 0.14:
        if (number >= 100 or has_money) and re.match(
            r"^(?:можно посмотреть|где[ -]то|могу отдать|рассчитывал|будет нормально|это потолок|должно быть|вот так|примерно)",
            right,
        ):
            return True
        if bare or re.match(
            r"^(?:для начала|пока|ну|думала?|примерно|я думал|хотелось бы|где-то|хотя бы|в пределах|планировал[аи]?)\s*(?:до|за|на)?$",
            left,
        ):
            return True
        if re.fullmatch(r"(?:ну |где-то |в пределах )?\d+([.,]\d+)?\s*[-–—]", left):
            return True
    if chat.vertical == "Services":
        if (
            re.search(r"\b(?:сколько|какую)\b.{0,28}\bготовы заплатить", previous)
            and re.search(r"\bза$", left)
            and (number >= 100 or has_money)
            and base > 0.10
        ):
            return True
        if (
            has_money
            and re.match(r"^(?:в месяц|в сутки|за человека|реально)", right)
            and re.search(r"\bдо$", left)
        ):
            return True
        if (
            re.fullmatch(r"за", left)
            and bare
            and index >= 2
            and any(
                BUDGET_COMPARISON.search(context[i])
                for i in range(max(0, index - 5), index)
                if not messages[i]["side"]
            )
        ):
            return True
        if (
            base > 0.24
            and re.search(r"\bцена[: ]*$", left)
            and re.fullmatch(r"\s*\?+", tail)
            and number >= 1000
            and not previous
        ):
            return True
        if re.search(r"\b(?:мне|нам) за$", left) and re.match(
            r"^(?:делали|сделали|сделают|готовы|уже делают|предложили)", right
        ):
            return True
    return None


def explicit_offer(left, tail, right, number, has_money, base):
    """Ищем в одной реплике явную ставку, приемлемую цену или желаемый диапазон."""
    if re.search(
        r"\b(?:ищ[уе]м?|хочется|рас+мотрю|рас+матриваю|варианты|есть варианты|интересуют варианты|готов[аы]? (?:потратить|отдать))\b.{0,25}\b(?:до|около|на|примерно)$",
        left,
    ) and (has_money or number >= 100 or base > 0.26):
        return True
    if re.search(r"\bв сторону$", left) and has_money and base > 0.2:
        return True
    if re.search(r"\b(?:за|по)\s+\d+\s*(шт|штук[иа]?|единиц\w*|комплект\w*)$", left) and (
        has_money or number >= 100
    ):
        return True
    if re.search(r"\b(?:отдал[аи]? бы|можно за|бы за|продали бы за|отдали бы за)$", left) and re.search(
        r"\b(?:догов|купил|взял|забра|уступ)", tail
    ):
        return True
    if re.search(
        r"\b(?:вижу цену|цену вижу|предлагаю цену|интерес появится за|интересует (?:общая )?(?:цена|стоимость) до|"
        r"за все предлагаю|думал[аи]? уложиться в|наш бюджет до|готов[аы]? предложить)\s*[:—-]?$",
        left,
    ):
        return True
    if (
        OFFER.search(left)
        and (has_money or number >= 100 or base > 0.30)
        and not re.search(r"\b(?:по|в)\b.+(?:неделю|час|день)", tail)
    ):
        return True
    if re.search(r"\bна$", left) and re.match(r"^не сойдемся\b.*\?", right) and base > 0.14:
        return True
    if AFTER.match(right) and base > 0.14:
        return True
    return base > 0.12 and bool(
        re.search(
            r"(?:можно|хочу|хотел[аи]? бы|готов[ыа]?) (?:купить|забрать|взять|снять|заказать)\b.{1,55}\bза$",
            left,
        )
    )


def review(chats, groups, mixed, adjusted, thresholds):
    """Повторно проверяем контекст, сохраняя уверенные предложения первого прохода."""
    result = adjusted.copy()
    offset = 0
    for chat, spans in zip(chats, groups, strict=True):
        if not spans:
            continue
        context = [normalize(message["text"]) for message in chat.messages]
        parts = result[offset : offset + len(spans)]
        fallback = []
        for i, span in enumerate(spans):
            verdict = decision(chat, span, mixed[offset + i], parts[i], context)
            if verdict is False:
                parts[i] = 0.0
            elif verdict is True:
                fallback.append(i)
        threshold = thresholds[chat.vertical]
        if fallback and max(parts) < threshold:
            best = max(fallback, key=parts.__getitem__)
            parts[best] = threshold
        offset += len(spans)
    if offset != len(result) or offset != len(mixed):
        raise ValueError("Число оценок не совпадает с числом кандидатов")
    return result
