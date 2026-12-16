"""Выбор ответа для диалога и макро-F1 по точному совпадению текста цены."""

import numpy as np

from .prices import VERTICALS, original_price


def best_per_chat(chats, groups, scores, *, refine=False, extended_rules=False):
    best = []
    offset = 0
    for chat, spans in zip(chats, groups, strict=True):
        if spans:
            index = np.argmax(scores[offset : offset + len(spans)])
            price = original_price(chat, spans[index], refine=refine, extended_rules=extended_rules)
            best.append((price, float(scores[offset + index])))
        else:
            best.append(("NONE", 0.0))
        offset += len(spans)
    if offset != len(scores):
        raise ValueError("Число кандидатов и число оценок различаются")
    return best


def decide(chats, best, thresholds):
    return [
        text if prob >= thresholds[c.vertical] else "NONE" for c, (text, prob) in zip(chats, best, strict=True)
    ]


def evaluate(chats, predictions):
    scores = {}
    for vertical in VERTICALS:
        pairs = [
            (chat.target, pred)
            for chat, pred in zip(chats, predictions, strict=True)
            if chat.vertical == vertical
        ]
        correct = sum(pred == gold and gold != "NONE" for gold, pred in pairs)
        predicted = sum(pred != "NONE" for _, pred in pairs)
        actual = sum(gold != "NONE" for gold, _ in pairs)
        scores[vertical] = 2 * correct / (predicted + actual) if predicted + actual else 0.0
    scores["Macro"] = sum(scores.values()) / len(VERTICALS)
    return scores
