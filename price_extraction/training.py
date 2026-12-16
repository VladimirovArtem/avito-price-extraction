"""Обучение на размеченных диалогах и оценка кандидатов для новых диалогов."""

import hashlib

import numpy as np

from .ensemble import compare_models
from .prices import candidates


def fold_split(chats, fold):
    """Все строки с одним chat_id остаются в одной из трёх групп."""
    fit_chats, validation = [], []
    for c in chats:
        bucket = int(hashlib.sha256(c.chat_id.encode()).hexdigest(), 16) % 3
        (validation if bucket == fold else fit_chats).append(c)
    return fit_chats, validation


def fit_predict(train, evaluation, model_dir=None):
    from .choice import train_choice
    from .dialogue import MODEL, train_dialogue
    from .features import tree_scores

    if {c.chat_id for c in train} & {c.chat_id for c in evaluation}:
        raise ValueError("Один chat_id попал и в обучение, и в оценку")
    source = model_dir or MODEL
    chats = train + evaluation
    n_train = len(train)
    groups = [candidates(c) for c in chats]
    train_groups, eval_groups = groups[:n_train], groups[n_train:]
    labels = np.array(
        [
            int(span.text == chat.target)
            for chat, spans in zip(train, train_groups, strict=True)
            for span in spans
        ]
    )
    print(f"Обучение на {n_train} диалогах, найдено {len(labels)} кандидатов", flush=True)
    print("Обучение TF-IDF, логистической регрессии и CatBoost", flush=True)
    basic, extended = tree_scores(chats, groups, n_train, labels)
    epochs = np.stack(list(train_dialogue(source, chats, groups, n_train, labels)))
    choice = np.stack(list(train_choice(source, train, train_groups, evaluation, eval_groups)))
    return compare_models(evaluation, eval_groups, basic, extended, epochs, choice)
