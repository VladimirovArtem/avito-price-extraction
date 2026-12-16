"""Различаем цену покупки, доплату при обмене и вопрос о наличии товара."""

import re

from .offers import amount, money_ratio
from .prices import PRICE
from .speech import normalize

TRADE = re.compile(r"\b(?:обмен(?:а|у|е|ом|ять|яете|яться|ный)?|бартер\w*|меняемся|ключ на ключ)\b")
EXTRA = re.compile(r"\b(?:доплат\w*|доплач\w*|дп)\b")
CASH = re.compile(
    r"\b(?:нал(?:ич\w*|иком|ом)?|деньгами|за деньги|в деньги|просто купить|без обмена|"
    r"только продажа|обмен не интерес\w*|только деньги|куплю|заберу|отдадите|за сколько продадите)\b"
)
PRICE_QUERY = re.compile(r"\b(?:какая цена|цена|ценник|сколько стоит\w*|по чем|почем)\b")
UNIT = re.compile(
    r"^(?:шт(?:ук\w*)?|пач\w*|упаков\w*|короб(?:ка|ок|ки)|рулон\w*|комплект\w*|бутыл\w*|кг|литр\w*|метр\w*|пар[уы]?)\b"
)
BARE = re.compile(r"(?:(?:здравствуйте|добрый день|приветствую|привет|добрый вечер|доброе утро)\W*)?")
LIMIT = re.compile(
    r"^(?:\W*(?:торг\w*|максимум|предел|край|приветствую|здравствуйте|могу предложить)\b)?[ !?,.]*$"
)


def parts(chat, sp):
    text = chat.messages[sp.index]["text"]
    return normalize(text[: sp.start]), normalize(text[sp.end :])


def trade_value(chat, sp, history):
    """Проверяем, к какому предмету относится торг, и отслеживаем переход к оплате деньгами."""
    left, right = parts(chat, sp)
    if not history or not TRADE.search(" ".join(t for seller, t in history if not seller)):
        return None
    if CASH.search(left + " " + right):
        return None
    if re.search(r"\bдп\s*$", left) or re.match(r"^дп\b", right):
        return "доплата при обмене"
    if re.search(r"\b(?:минус|за вычетом) стоимость", right):
        return "разница в цене"
    sellers = [i for i, (side, t) in enumerate(history) if side and re.search(r"\w", t)]
    if not sellers:
        return None
    prev = history[sellers[-1]][1]
    short = not left.strip(" .!,") and LIMIT.fullmatch(right)
    # Вопрос о стоимости предложенной в обмен вещи.
    if PRICE_QUERY.search(prev) and not CASH.search(prev):
        if re.search(r"\b(?:выставлять|продавать|продавал|выставил|планирую выставить)\b", right):
            return "цена встречного товара"
        if short and re.search(r"ссылк|фото|на продажу|у него|у нее|ваш|сколько стои|^какая цена", prev):
            return "цена встречного товара"
    # После прямого вопроса о доплате короткая сумма относится к этому вопросу.
    if (
        EXTRA.search(prev)
        and re.search(r"скольк|какая|какую|вопрос|\?", prev)
        and (short or re.fullmatch(r"тыс\w* \d+\s*[-–—]", left) and not right)
    ):
        return "вопрос о доплате"
    recent = history[-14:]
    asks = [i for i, (seller, t) in enumerate(recent) if seller and EXTRA.search(t)]
    if asks:
        negotiation = " ".join(t for _, t in recent[asks[-1] :])
        if CASH.search(negotiation):
            return None
        if re.search(
            r"многовато|слишком дорого|максимум|хотя бы|добавлю|дороговато|много просите", left
        ) and not re.search(r"\b(?:за|до)$", left):
            return "торг о доплате"
    if EXTRA.search(history[-1][1]) and not history[-1][0] and short:
        return "доплата при обмене"
    return None


def not_offer(chat, sp):
    left, right = parts(chat, sp)
    history = [(m["side"], t) for m in chat.messages[: sp.index] if (t := normalize(m["text"]))]
    later = [(m["side"], t) for m in chat.messages[sp.index + 1 :] if (t := normalize(m["text"]))]
    if chat.vertical in ("Transport", "Goods", "Realty"):
        reason = trade_value(chat, sp, history)
        if reason:
            return reason
    if re.search(
        r"\b(?:автосалон|дилер|ребята|другой покупатель|перекуп\w*)\b.{0,22}\b(?:даст|дают|приехали за|предложил|предлагают|заберут за)$",
        left,
    ):
        return "чужое предложение"
    if chat.vertical != "Goods" or not sp.text.isdigit():
        return None
    if UNIT.match(right) and re.search(r"\b(?:куплю|возьму|надо|нужно|закажу|нужны|приобрету)$", left):
        return "количество"
    if not later:
        return None
    seller = next((t for side, t in later if side), "")
    if BARE.fullmatch(left) and right.strip(" !.?") == "":
        if re.match(
            r"^(?:нету|нет в наличии|таких нет|такого нет|закончились|не осталось)\b", seller
        ) and not any("торг" in t or "цен" in t for _, t in history):
            return "наличие"
        if not later[0][0] and re.search(r"не (?:надо|нужно|придется)\b.{0,22}доплачивать", later[0][1]):
            return "уточнение стоимости"
    if (
        re.search(r"\b(?:реально|действительно|точно|правда)$", left)
        and right == "?"
        and re.search(r"\bпо " + re.escape(sp.text) + r"(?!\d)", seller)
    ):
        return "уточнение стоимости"
    if (
        not left
        and re.match(r"^(?:вы )?(?:закупаете|скупаете)\s*\?", right)
        and any(side and re.search(r"\bпродаем\b", t) for side, t in later)
    ):
        return "уточнение прайса"
    return None


def corrected_span(chat, sp, spans):
    """Учитываем ответ на переспрос продавца и разбор составных сокращений."""
    text = chat.messages[sp.index]["text"]
    after = text[sp.end :]
    if re.search(r"\d\s+т$", sp.text, re.IGNORECASE) and re.match(r"[|ӀI1][а-яё]", after, re.IGNORECASE):
        return sp.text[:-1].rstrip(), "граница слова"
    if (
        re.search(r"\d\s*(?:млн?|м)\.\s*р$", sp.text, re.IGNORECASE)
        and after.startswith(".")
        and not after.startswith("..")
    ):
        return sp.text + ".", "составное сокращение"
    if (
        chat.vertical == "Realty"
        and (ext := re.match(r"/\s*месяц\b", after, re.IGNORECASE))
        and (sp.text.isdigit() or re.search(r"\d[.]\d{3}|т\.\s?руб", sp.text, re.IGNORECASE))
    ):
        return sp.text + ext[0], "месячная аренда"
    for other in spans:
        if not sp.index < other.index <= sp.index + 5 or not re.search(
            r"\b(?:не понял\w*|уточнит\w*|не понимаю|повторите|что значит)\b",
            " ".join(normalize(m["text"]) for m in chat.messages[sp.index + 1 : other.index] if m["side"]),
        ):
            continue
        left, right = parts(chat, other)
        if (
            not left
            and re.match(r"^(?:миллион|тысяч|тыщ|[а-я]+сот\b)", normalize(other.text))
            and re.match(r"^(?:рассмотрю|предлагаю|заберу|готов|куплю)\b", right)
        ):
            return other.text, "уточнение прописью"
        if (
            not left
            and len(other.text) > len(sp.text)
            and re.search(r"руб|млн|\bтыс|₽", other.text, re.IGNORECASE)
            and abs(money_ratio(amount(other.text), amount(sp.text)) - 1) < 1e-6
        ):
            new = other.text
            tail = chat.messages[other.index]["text"][other.end :]
            if re.search(r"(?:млн|м)\.\s*р$", new, re.IGNORECASE) and tail.rstrip() == ".":
                new += "."
            return new, "уточнение суммы"
    return None


def rate(chat, sp):
    """Клиент предлагает ставку за единицу, исполнитель повторяет её в отказе."""
    if not re.fullmatch(r"\d+\s*(?:р|руб|рублей|₽)", sp.text, re.IGNORECASE):
        return False
    left, right = parts(chat, sp)
    if not re.search(r"\b(?:один|одна|одно|за|по)\s+\w+$", left) or not re.search(
        r"\b(?:интересно|возьмете|сделаете|устроит|можно)\b", right
    ):
        return False
    for msg in chat.messages[sp.index + 1 : sp.index + 4]:
        if not msg["side"]:
            continue
        reply = normalize(msg["text"])
        if re.search(r"\b(?:не найдете|не получится|не смо[гж]\w*|не работаем|слишком мало)\b", reply) and any(
            amount(z[0]) == amount(sp.text) for z in PRICE.finditer(reply)
        ):
            return True
    return False


def earlier_bid(chat, sp):
    """В реплике о самовывозе наряду с ценой часто встречаются время и количество."""
    left, right = parts(chat, sp)
    if not amount(sp.text) or UNIT.match(right):
        return False
    if re.search(r"(?:\bв|\bк|\bпосле|:)$", left) or re.match(r"(?::\d|час\w*\b)", right):
        return False
    return bool(re.search(r"\b(?:забрать|заберу|куплю|возьму)\b", left + " " + right))


def reconsider(chat, spans, base):
    if base == "NONE":
        if chat.vertical == "Services" and (rates := [sp.text for sp in spans if rate(chat, sp)]):
            return max(rates, key=amount), "цена за единицу"
        return base, ""
    hits = [sp for sp in spans if sp.text == base]
    if chat.vertical == "Goods" and len(hits) > 1 and base.isdigit():
        contexts = [parts(chat, t) for t in hits]
        if any(UNIT.match(right) for _, right in contexts) and all(
            UNIT.match(right) or not left and not right.strip(" .?!") for left, right in contexts
        ):
            return "NONE", "повтор количества"
    if len(hits) != 1:
        return base, ""
    sp = hits[0]
    # После отказа прогноз новой цены к моменту приезда не считается предложением.
    left, right = parts(chat, sp)
    if re.search(r"\b(?:пока|когда|к тому времени как) (?:я )?(?:доеду|приеду|доберусь)\b", left) and re.search(
        r"\b(?:может|будет|станет|уже)\b", right
    ):
        earlier = chat.messages[: sp.index]
        if any(
            not m["side"] and re.search(r"\b(?:нет[, ]+спасибо|отказываюсь|передумал)\b", normalize(m["text"]))
            for m in earlier[-3:]
        ):
            bids = [t for t in spans if t.index < sp.index and earlier_bid(chat, t)]
            if bids:
                return max(bids, key=lambda t: amount(t.text)).text, "раннее предложение"
            return "NONE", "предположение о цене"
    if reason := not_offer(chat, sp):
        return "NONE", reason
    if revised := corrected_span(chat, sp, spans):
        return revised
    return base, ""
