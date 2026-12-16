"""Поиск цен с сохранением исходного написания."""

import re
from dataclasses import dataclass

VERTICALS = ("Goods", "Transport", "Realty", "Services")
ARTIFACT = re.compile(r"<[^<>]{1,60}>|(?:\\u[0-9A-Fa-f]{4})+")
NUMBER = r"\d+(?:[.,'’]\d+)*(?:[ \u00a0\u202f]\d{3}(?!\d))*"
MILLION = r"миллион(?:а|ов)?|милион|мильон|млн|милл?|мл|лям(?:а|ов)?|лимон"
THOUSAND = r"тысяч(?:а|у|и)?|тыщ(?:а|у|и)?|тысч?|тис|тсч|[кk]|т"
RUBLE = r"руб(?:л(?:ей|я|ь))?|р|₽|рэ|\$|€|евро|доллар(?:ов|а)?"
WORDS = (
    r"один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"полтор[аы]|полмиллиона|[а-яё]{2,9}надцать|двадцать|тридцать|сорок|"
    r"пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|"
    r"четыреста|[а-яё]{2,8}сот|сотк[ау]|полтинник|десятку|пят[её]рку|косарь"
)
# В диапазоне рассматриваем обе границы. Единицу оставляем у той границы, где она написана.
UNIT = rf"(?:{MILLION}|м|{THOUSAND})"
SUFFIX = (
    rf"(?:млн\.\s*руб\.|т\.\s?р\.?|{UNIT}(?:\.?\s*(?:{RUBLE}))?"
    rf"|{RUBLE})(?![а-яёa-z])|[₽$€]"
)
WORD_NUMBER = rf"(?:{WORDS}|миллион|милион|мильон|тысяч[ауи]?|тыщ[ауи]?|лям|лимон)"
PRICE = re.compile(
    rf"(?<!\w)(?:{MILLION}|тысяч|тыщ)\s*\d+(?:\s*(?:{SUFFIX}))?"
    rf"|(?:{NUMBER})\s*(?:{MILLION}|м)\.?\s*\d{{2,3}}(?!\d)(?:\s*(?:{SUFFIX}))?"
    rf"|(?:{NUMBER})(?:\.?\s*(?:{SUFFIX}))?"
    rf"|(?<!\w){WORD_NUMBER}(?:\s+{WORD_NUMBER}){{0,4}}(?!\w)(?:\s*(?:{SUFFIX}))?",
    re.IGNORECASE,
)


@dataclass
class Chat:
    chat_id: str
    vertical: str
    messages: list[dict]
    target: str | None


@dataclass(frozen=True)
class Span:
    index: int
    start: int
    end: int
    text: str


def value(text):
    """Приблизительная величина для сравнения. В CSV сохраняется текст из переписки."""
    parts = re.findall(r"\d+", text)
    if not parts:
        return 0
    if len(parts) == 2 and (len(parts[1]) < 3 or re.search(MILLION, text)):
        amount = float(".".join(parts))
    else:
        amount = float("".join(parts))
    if re.search(MILLION, text):
        amount *= 1e6
    elif re.search(THOUSAND, text):
        amount *= 1e3
    return amount


def candidates(chat):
    result = []
    for index, message in enumerate(chat.messages):
        if message["side"]:
            continue
        text = message["text"]
        # Маскируем служебные вставки и экранированные эмодзи с сохранением длины.
        masked = ARTIFACT.sub(lambda m: "#" * len(m[0]), text)
        for match in PRICE.finditer(masked):
            start, end = match.span()
            result.append(Span(index, start, end, text[start:end]))
    return result


def original_price(chat, span, *, refine=False, extended_rules=False):
    """Восстанавливаем редкие обозначения валюты, единиц и разделителей."""
    raw = chat.messages[span.index]["text"]
    start, end = span.start, span.end
    before, after = raw[:start], raw[end:]
    # Запись вида 15' 000 может распасться на два отдельных числа.
    prefix = re.search(r"\d+['’]\s+$", before)
    if prefix and re.match(r"\d{3}\b", span.text):
        start = prefix.start()
    extra = re.match(
        r"['’]\s+\d{3}\b|/мес\b|\s*ми+л+и+он(?:а|ов)?\b|\s+сотен\b|"
        r"\s*тысич\b|\s+т[иы]ш\b|ть\b",
        after,
        re.IGNORECASE,
    )
    if extra:
        end += extra.end()
    if (refine or extended_rules) and span.text.isdigit() and (unit := re.match(r"\s*тисич\b", after, re.IGNORECASE)):
        end = span.end + unit.end()
    # В записи «25т/р» после косой черты продолжается обозначение рублей.
    if (
        extended_rules
        and re.search(r"\d\s*т$", span.text, re.IGNORECASE)
        and (unit := re.match(r"[/\\]р\b", after, re.IGNORECASE))
    ):
        end = span.end + unit.end()
    if span.text.lower().endswith("м"):
        tail = re.match(r"\.\d+т\b", after, re.IGNORECASE)
        if tail:
            end += tail.end()
    # Объединяем разряды числа и сохраняем все пробелы между ними.
    digits = r"(?:\d{3}|00(?=\s*(?:руб|₽|р\b)))"
    split = re.match(
        rf"(?:[ \u00a0\u202f]{{2,}}{digits}| +00(?=\s*(?:руб|₽|р\b)))(?!\d)(?:\s*(?:{SUFFIX}))?",
        after,
        re.IGNORECASE,
    )
    if split and span.text.isdigit():
        end = span.end + split.end()
    head = re.search(r"\d+[ \u00a0\u202f]+$", before)
    if head and len(head[0]) - len(head[0].rstrip()) == 1 and not span.text.startswith("00 "):
        head = None
    if head and re.match(rf"{digits}(?!\d)", span.text, re.IGNORECASE):
        start = head.start()

    # Уточняем единицы после оценки, чтобы не сдвигать позиции маркеров.
    if span.text.isdigit() or re.fullmatch(r"\d+[.,]\d+", span.text):
        suffix = re.match(
            rf"(?:\s*(?:кк|тыр|тисч|тыч|тищ|лур|тисяч|тысь|тч)\b|[хx]\s+тыс\b)(?:\.?\s*(?:{RUBLE})\b)?",
            after,
            re.IGNORECASE,
        )
        if suffix:
            end = span.end + suffix.end()
    if chat.vertical == "Realty":
        utilities = re.match(r"\+\s*(?:ку|коммуналк[аи])\b", after, re.IGNORECASE)
        if utilities:
            end = span.end + utilities.end()
    return raw[start:end]
