"""Объединение оценок моделей и выбор цены для каждой категории."""

import numpy as np

from .confirmation import check
from .decision import rescore
from .evaluation import best_per_chat, decide
from .evidence import rerank
from .negotiation import reconsider
from .postprocess import improve
from .speech import review

THRESHOLDS = {"Goods": 0.50, "Transport": 0.40, "Realty": 0.40, "Services": 0.50}
TREE_WEIGHTS = {"Goods": 0.50, "Transport": 0.50, "Realty": 0.35, "Services": 0.50}


def model_scores(chats, groups, basic, extended, epochs):
    """В товарах и транспорте используем CatBoost с дополнительными признаками реплик продавца."""
    lengths = [len(g) for g in groups]
    expected = sum(lengths)
    for arr in (basic, extended, *epochs):
        if arr.shape != (expected,) or not np.isfinite(arr).all() or np.any((arr < 0) | (arr > 1)):
            raise ValueError("Некорректные вероятности кандидатов")
    use_context = np.repeat([c.vertical in ("Goods", "Transport") for c in chats], lengths)
    tree = np.where(use_context, extended, basic)
    neural = np.average(epochs, axis=0, weights=[0.25, 0.35, 0.40])
    weights = np.repeat([TREE_WEIGHTS[c.vertical] for c in chats], lengths)
    mixed = weights * tree + (1 - weights) * neural
    return tree, neural, mixed


def combine(chats, groups, basic, extended, epochs, *, refine=False, extended_rules=False):
    """Изменяем оценки с учётом смысла реплик, затем выбираем лучший фрагмент."""
    _, _, mixed = model_scores(chats, groups, basic, extended, epochs)
    scores = rescore(chats, groups, mixed, THRESHOLDS)
    if refine or extended_rules:
        scores = review(chats, groups, mixed, scores, THRESHOLDS)
    if extended_rules:
        scores = rerank(chats, groups, mixed, scores, THRESHOLDS)
    best = best_per_chat(chats, groups, scores, refine=refine or extended_rules, extended_rules=extended_rules)
    return decide(chats, best, THRESHOLDS)


def predict(chats, groups, basic, extended, epochs, choice_epochs):
    """Вернуть по одному прогнозу на диалог до и после итоговых уточнений."""
    if len(chats) != len(groups):
        raise ValueError("Для каждого диалога нужна отдельная группа кандидатов")
    n = sum(map(len, groups))
    if epochs.shape != (3, n) or choice_epochs.shape != (3, n):
        raise ValueError("Ожидаются оценки каждого кандидата за три эпохи")
    if not np.isfinite(choice_epochs).all() or np.any((choice_epochs < 0) | (choice_epochs > 1)):
        raise ValueError("Некорректные оценки модели выбора")

    # Одно и то же значение chat_id в train может относиться к двум строкам.
    # Храним прогнозы по порядку строк, чтобы не потерять ни одну из них.
    before, after = ["NONE"] * len(chats), ["NONE"] * len(chats)
    for category in THRESHOLDS:
        indices = [i for i, chat in enumerate(chats) if chat.vertical == category]
        if not indices:
            continue
        selected = [chats[i] for i in indices]
        spans = [groups[i] for i in indices]
        mask = np.repeat([c.vertical == category for c in chats], list(map(len, groups)))
        inputs = selected, spans, basic[mask], extended[mask]
        neural = epochs[:, mask]
        base = combine(*inputs, neural, refine=True, extended_rules=category != "Services")

        # На товарах вторая модель предлагает альтернативу, а контекст её проверяет.
        if category == "Goods":
            old = np.average(neural, axis=0, weights=[0.25, 0.35, 0.40])
            choice = np.average(choice_epochs[:, mask], axis=0, weights=[0.20, 0.35, 0.45])
            blended = 0.25 * old + 0.75 * choice
            proposals = combine(*inputs, [blended] * 3, extended_rules=True)
        else:
            proposals = base

        for i, text, alternative in zip(indices, base, proposals, strict=True):
            if category == "Realty":
                text, _ = check(chats[i], groups[i], text)
                text, _ = reconsider(chats[i], groups[i], text)
            before[i] = text
            after[i] = improve(chats[i], groups[i], text, alternative)
    return before, after


def compare_models(chats, groups, basic, extended, epochs, choice_epochs):
    """Сравнение при фиксированных порогах, с одинаковым набором кандидатов."""
    tree, neural, mixed = model_scores(chats, groups, basic, extended, epochs)
    results = {}
    for name, scores in [("CatBoost", tree), ("DistilRuBERT", neural), ("Ансамбль", mixed)]:
        best = best_per_chat(chats, groups, scores, refine=True, extended_rules=True)
        results[name] = decide(chats, best, THRESHOLDS)
    results["С правилами"], results["Итог"] = predict(chats, groups, basic, extended, epochs, choice_epochs)
    return results
