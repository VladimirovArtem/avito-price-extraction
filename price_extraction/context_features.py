"""Признаки, отличающие личную ставку от чужой цены или характеристики товара."""

import math
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .prices import ARTIFACT, PRICE, value

SIGNALS = [
    r"за|по|на|до|около|в районе|даю|могу|предложу|готов[ыа]?|есть|возьму|хотел[аи]? бы|хочу",
    r"подойд[её]т|устроит|уступите|дава[йт]\w*|отда[лд]\w*|могу|интерес\w*|рассмотр\w*|куплю|да[мю]|нал\w*|заб[еи]р\w*|возьму|бюджет|максимум",
    r"сколько|цен\w*|торг\w*|предлог\w*|бюджет\w*|сумм\w*|просите|предлаг\w*|устроит|хотите",
    r"нет|мало|маловато|дешево|успехов|откажусь|дорого\w*|не\s+(?:отдам|интерес\w*|продам|готов\w*|подходит|соглас\w*)",
    r"доплат\w*|скину\w*|скидк\w*|скине\w*|сбро\w*|сниз\w*|залог\w*|аванс\w*|задат\w*|достав\w*|обмен\w*|торг\w*|меня\w*",
    r"цена|стоимость|написано|говорили|стоит|наш[её]л|прода[её]т\w*|просят|покупал\w*|брал\w*|платил\w*|хотят|предлагали|была|было",
    r"км|см|мм|м2|мин\w*|лет|год\w*|г|час\w*|месяц\w*|мес|по|шт\w*|штук\w*|тыс\w*|километр\w*|сот\w*|метр\w*|дня|дней|раз\w*|человек\w*|гб|gb",
]
PATTERNS = [re.compile(r"\b(?:" + s + r")\b") for s in SIGNALS]
TOKEN = re.compile(r"[а-яa-z]+|\d+|[?!.+-]")
GREETING = re.compile(
    r"здравств\w+|здраст\w+|добр\w* (?:день|вечер|утро|врем\w*)|привет\w*|доброго|брат\b|ал[еэ]йкум|асс?алам\w*"
)
STRIP = re.compile(r"[\s\W_]+")
NUM = re.compile(r"\d+")
SPACE = re.compile(r"\s+")


def proximity(x, others):
    """Расстояние и направление в логарифмах цен с учётом пропущенного множителя."""
    if not x or not others:
        return (3.0, 0, 0)
    diffs = [(math.log(x) - math.log(y)) for y in others if y > 0]
    if not diffs:
        return (3.0, 0, 0)
    unit = math.log(1000)
    gap = min((d - round(d / unit) * unit for d in diffs), key=abs)
    return (abs(gap), gap, abs(gap) < 1.0e-5)


def surface(text):
    return SPACE.sub(" ", ARTIFACT.sub(" ", text.lower().replace("ё", "е"))).strip()


def context_rows(chat, spans):
    if not spans:
        return
    replies = [surface(m["text"]) for m in chat.messages]
    seller = [
        ([value(t[0]) for t in PRICE.finditer(x) if NUM.search(t[0])] if m["side"] else [])
        for x, m in zip(replies, chat.messages)
    ]
    amounts = [value(s.text.lower()) for s in spans]
    for i, sp in enumerate(spans):
        j = sp.index
        t = chat.messages[j]["text"]
        before = surface(t[: sp.start])
        after = surface(t[sp.end :])
        left = before[-46:].rstrip(" ,.-:!?")
        right = after[:46].lstrip(" ,.-:!?")
        other = [v for k, v in enumerate(amounts) if i != k and v > 0]
        prev = " ".join(replies[k] for k in range(max(j - 3, 0), j) if chat.messages[k]["side"])[-120:]
        future = " ".join(
            replies[k] for k in range(j + 1, min(len(replies), j + 4)) if chat.messages[k]["side"]
        )[:120]
        core = STRIP.sub("", GREETING.sub(" ", before + " " + after))
        rec = [
            len(core),
            not core,
            not left,
            not right,
            len(before.split()),
            len(after.split()),
            "?" in prev,
            "?" in future,
            "?" in after[:6],
            after[:1].isalnum(),
            before[-1:].isdigit(),
            t[sp.end : sp.end + 1].isalpha(),
            bool(re.search(r"\b(?:за|до|на|по)\s*$", left)),
            bool(re.search(r"\b(?:за|по|до)\s*$", right)),
            bool(re.search(r"\b(?:к|в|через|после|от|около)\s*$", left)),
            bool(
                re.search(
                    r"\b(?:у меня|наличными|можно|бюджет|предлагаю|могу|хочу|давайте|есть|только)\s*$", left
                )
            ),
            re.search(r"\b(?:скидк\w*|доплат\w*|на|снизить|уступите|скинете)\s*$", left) is not None,
            bool(re.match(r"^(?:за|по|до|кажд\w*)\b", right)),
            bool(re.match(r"^(?:\+|[-/:%×])", after)),
            any(c in sp.text for c in "₽$€"),
            sp.text.count("0"),
            bool(re.search(r"000\b", sp.text)),
            bool(re.fullmatch(r"20[012]\d|19\d\d", sp.text)),
            bool(re.search(r"\b(?:бюджет|цена|пробег)\b", replies[j])),
            bool(NUM.search(prev)),
            bool(NUM.search(future)),
            len(prev),
            len(future),
        ]
        for rgx in PATTERNS:
            rec.extend(bool(rgx.search(part)) for part in (left[-18:], right[:18], prev, future))
        for nums in (
            other,
            [a for xs in seller[max(0, j - 3) : j] for a in xs],
            [a for xs in seller[j + 1 : j + 4] for a in xs],
        ):
            rec.extend(proximity(amounts[i], nums))

        def tokens(prefix, phrase):
            return [
                prefix + str(k) + ("_число" if tok.isdigit() else "_" + tok[:6]) for k, tok in enumerate(phrase)
            ]

        left_tokens = TOKEN.findall(before)[-6:][::-1]
        right_tokens = TOKEN.findall(after)[:6]
        words = tokens("l", left_tokens) + tokens("r", right_tokens)
        words += ["s_" + t[:6] for t in TOKEN.findall(prev)] + ["f_" + t[:6] for t in TOKEN.findall(future)]
        yield rec, " ".join(words) or "bare"


def extra_features(chats, groups, labels, folds):
    matrix, docs = zip(*(r for c, g in zip(chats, groups, strict=True) for r in context_rows(c, g)))
    n = len(labels)
    vect = TfidfVectorizer(analyzer=str.split, min_df=3, sublinear_tf=True)
    x = vect.fit_transform(docs[:n])
    xe = vect.transform(docs[n:])
    scores = np.zeros(len(docs))
    for train, holdout in folds:
        model = LogisticRegression(alpha=0.33, solver="lbfgs", max_iter=150, random_state=42)
        model.fit(x[train], labels[train])
        scores[holdout] = model.predict_proba(x[holdout])[:, 1]
        scores[n:] += model.predict_proba(xe)[:, 1] / len(folds)
    return np.column_stack((matrix, scores))
