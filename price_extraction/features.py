"""Признаки цены и символьные n-граммы для CatBoost и логистической регрессии."""

import math
import re

import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .context_features import extra_features
from .prices import ARTIFACT, VERTICALS, value

CUES = {
    "offer": r"заб[еи]р|купл|покупк|возьм|взять|сним[уе]|готов|приед|предл[ао]|привез|могу|дава[йт]",
    "bargain": r"отда|отд[аеё]т|уступ|прод[ае]|рассмотр|рассматр|интересн|соглас|догово|реально|устроит",
    "budget": r"бюджет|рас+чит|расчет|предел|улож|потолок|макс|край|лимит|располага|на руках|есть только",
    "cost": r"сколько|стои[тм]|поч[её]м|какая цена|цен[ау]|выходит|обойд[её]тся",
    "discount": r"скин|скид|сброс|доплат|сниж|торг|меняю|обмен|доставк|аванс|задаток",
    "other": r"купил|взял|наш[её]л|продают|просят|покупал|предлагают|дорог|платил|отдал",
    "reason": r"если|сегодня|завтра|сразу|забрал|налич|заед|подъед|надума|подумай|напиш|пожалуйста",
    "no": r"\bнет\b|мало|низк|дешев|не отдам|дороже|ниже|не продам|отказ|не готов",
    "money": r"цен[аыуе]|руб|ден[ье]|тыс|₽|предлож|сумм|дорог|дешев|торг|скид|налич|максим|стои[тм]",
    "counter": r"поч[её]м|сколько хотите|ваша цена|цену видите|какую сумм|какой бюджет|предлагайте",
    "desire": r"хотел|хочу|можно|было бы|смог[улу]|можете|хотя бы|платить|оплат|реальн",
    "spec": r"телефон|айфон|модель|размер|площад|пробег|сотк|метр|куб|объ[её]м|дата|час|врем[яе]|встреч",
    "reject": r"много|ищите|дорого|не готов|не могу|не смогу|не потяну|не заберу|не возьм|не устраив",
}
CUES = {name: re.compile(pattern) for name, pattern in CUES.items()}
DIMENSION = re.compile(
    r"^\s*(?:[:%/хx×²]|шт|штук|час|ч\b|км|см|мм|м[²2]|метр|соток|кв|кг|"
    r"дн[яей]|сут|мин|мест|человек|лет|год|янв|фев|март|апр|мая|июн|июл|авг|сент|окт|нояб|дек)"
)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
HELLO = re.compile(r"здравствуй\w*|добры[йе]\s+\w+|добро[еге]*\s+\w+|привет\w*|[^\w]")


def lexical(text):
    return NUMBER.sub(" число ", text)


def features(chat, spans):
    messages = [ARTIFACT.sub(" ", message["text"].lower()) for message in chat.messages]
    values = [value(s.text.lower()) for s in spans]
    for i, span in enumerate(spans):
        j = span.index
        raw = chat.messages[j]["text"]
        left = ARTIFACT.sub(" ", raw[: span.start].lower())[-110:]
        right = ARTIFACT.sub(" ", raw[span.end :].lower())[:110]
        prev = " ".join(messages[max(0, j - 2) : j])[-110:]
        following = " ".join(messages[j + 1 : j + 3])[:110]
        price = span.text.lower()
        number = values[i]
        previous = values[i - 1] if i else 0
        following_value = values[i + 1] if i + 1 < len(values) else 0
        f = {
            "category": VERTICALS.index(chat.vertical),
            "length": len(messages),
            "turn": j,
            "turns_after": len(messages) - j - 1,
            "count": len(spans),
            "order": i,
            "after": len(spans) - i - 1,
            "in_message": sum(s.index == j for s in spans),
            "later_same_turn": i + 1 < len(spans) and spans[i + 1].index == j,
            "previous_is_seller": j > 0 and chat.messages[j - 1]["side"],
            "next_is_seller": j + 1 < len(messages) and chat.messages[j + 1]["side"],
            "left": len(left.strip()),
            "right": len(right.strip()),
            "reply_size": len(messages[j]),
            "previous_size": len(prev),
            "next_size": len(following),
            "just_price": not HELLO.sub("", left + right),
            "amount": math.log1p(number),
            "round": number % 10 == 0,
            "digits": sum(ch.isdigit() for ch in price),
            "suffix": bool(re.search("[а-я₽$€a-z]", price)),
            "currency": bool(re.search("руб|р$|₽|€|[$]", price)),
            "decimal": "." in price or "," in price,
            "space": " " in price,
            "highest": number == max(values),
            "repeat": values.count(number),
            "higher_than_previous": number > previous > 0,
            "higher_than_next": number > following_value > 0,
            "prev_ratio": math.log1p(number) - math.log1p(previous),
            "next_ratio": math.log1p(number) - math.log1p(following_value),
            "last_buyer_number": not any(v > 0 for v in values[i + 1 :]),
            "budget_near": bool(CUES["budget"].search(left[-25:] + " " + right[:16])),
            "deal_near": bool(CUES["bargain"].search(left[-18:] + " " + right[:20])),
            "seller_asks_price": bool(CUES["counter"].search(prev)) and "?" in prev,
            "repeated_seller": price in following or price in prev,
            "digit_after": bool(NUMBER.search(following)),
            "digit_before": bool(NUMBER.search(prev)),
            "question": "?" in right,
            "immediate_question": right.strip().startswith("?"),
            "for": bool(re.search(r"\bза\s*$", left)),
            "up_to": bool(re.search(r"\b(до|по|хотя бы|на|около|в районе|в)\s*$", left)),
            "range_end": bool(re.search(r"\d\s*[-–—]\s*$", left)),
            "range_start": bool(re.match(r"\s*[-–—]\s*\d", right)),
            "unit": bool(DIMENSION.search(right)),
            "attached": bool(left) and left[-1].isalpha(),
            "at_time": bool(re.search(r"\b(к|в|с)\s*\d{0,2}:?\s*$", left)),
        }
        for name, regex in CUES.items():
            for side, part in zip(("l", "r", "prev", "next"), (left, right, prev, following)):
                f[f"{side}_{name}"] = bool(regex.search(part))
        phrase = f"{lexical(left)} ЦЕНА {lexical(right)}"
        yield list(f.values()), phrase, f"{lexical(prev)} < {phrase} > {lexical(following)}"


def get_features(chats, groups):
    rows = [row for c, spans in zip(chats, groups, strict=True) for row in features(c, spans)]
    matrix, short, long = zip(*rows)
    return np.asarray(matrix, dtype=np.float32), short, long


def linear_scores(texts, labels, folds):
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=4, sublinear_tf=True)
    n = len(labels)
    x = vectorizer.fit_transform(texts[:n])
    evaluation = vectorizer.transform(texts[n:])
    # Для каждой обучающей строки берём прогноз модели, обученной на других группах.
    scores = np.zeros(len(texts))
    for train, holdout in folds:
        model = LogisticRegression(alpha=1 / 12, solver="lbfgs", max_iter=150, random_state=42)
        model.fit(x[train], labels[train])
        scores[holdout] = model.predict_proba(x[holdout])[:, 1]
        scores[n:] += model.predict_proba(evaluation)[:, 1] / len(folds)
    return scores


def tree_scores(chats, groups, n_train, labels, seeds=(42, 137, 225)):
    matrix, short, long = get_features(chats, groups)
    group_ids = np.repeat([c.chat_id for c in chats[:n_train]], [len(g) for g in groups[:n_train]])
    folds = list(GroupKFold(n_splits=4).split(group_ids, labels, group_ids))
    local = linear_scores(short, labels, folds)
    dialogue = linear_scores(long, labels, folds)
    x = np.column_stack((matrix, local, dialogue))
    extra = extra_features(chats, groups, labels, folds)
    basic = fit_trees(x, labels, seeds)
    extended = fit_trees(np.column_stack((x, extra)), labels, seeds)
    return basic, extended


def fit_trees(x, labels, seeds):
    n = len(labels)
    scores = []
    for seed in seeds:
        model = CatBoostClassifier(
            iterations=520,
            learning_rate=0.075,
            depth=6,
            l2_leaf_reg=3,
            random_seed=seed,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(x[:n], labels)
        scores.append(model.predict_proba(x[n:])[:, 1])
    return np.mean(scores, axis=0)
