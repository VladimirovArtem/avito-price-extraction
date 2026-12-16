"""Обучение выбора между всеми ценами диалога и отсутствием предложения."""

import random

import numpy as np
import torch
from transformers import DistilBertTokenizerFast, get_linear_schedule_with_warmup

from .dialogue import REVISION, DialogueModel, get_device, make_batches, predict, windows
from .prices import original_price


def price(c, s):
    return original_price(c, s, refine=True, extended_rules=c.vertical != "Services")


def training_examples(chats, groups, tok, length):
    """Одно наблюдение содержит все окна одного чата и набор допустимых ответов."""
    seq = iter(windows(chats, groups, tok, length))
    seen = 0
    for chat, spans in zip(chats, groups, strict=True):
        if not spans:
            continue
        chunks = []
        count = 0
        while count < len(spans):
            tokens, markers = next(seq)
            if [pos for _, pos in markers] != list(range(seen, seen + len(markers))):
                raise ValueError("Нарушена привязка фрагментов")
            seen += len(markers)
            count += len(markers)
            chunks.append((tokens, [pos for pos, _ in markers]))
        if count != len(spans):
            raise ValueError("Окно пересекло границу диалога")
        ok = [chat.target == "NONE", *(price(chat, sp) == chat.target for sp in spans)]
        if any(ok):
            yield chunks, ok


def make_batch(entries):
    width = max(len(ids) for chunks, _ in entries for ids, _ in chunks)
    width = (width + 7) // 8 * 8
    length = max(len(ok) for _, ok in entries)
    tokens, rows, cols, groups, targets = [], [], [], [], []
    for chunks, ok in entries:
        # Индекс 0 для пустых ячеек, 1 для NONE, с 2 начинаются оценки фрагментов.
        begin = len(rows) + 2
        for ids, positions in chunks:
            rows.extend([len(tokens)] * len(positions))
            cols.extend(positions)
            tokens.append(ids + [0] * (width - len(ids)))
        pad = length - len(ok)
        groups.append([1, *range(begin, len(rows) + 2)] + [0] * pad)
        targets.append(ok + [False] * pad)
    return tuple(map(torch.tensor, (tokens, rows, cols, groups, targets)))


def batches(examples, capacity=32):
    current = []
    count = 0
    for example in sorted(examples, key=lambda x: max(len(ids) for ids, _ in x[0])):
        n = len(example[0])
        if count + n > capacity and current:
            yield make_batch(current)
            current = []
            count = 0
        current.append(example)
        count += n
    if current:
        yield make_batch(current)


def choice_loss(logits, groups, correct):
    scores = torch.cat((logits.new_tensor([-1e4, 0.0]), logits))[groups]
    # Если верная запись встречается дважды, складываем вероятности обеих позиций.
    gold = scores.masked_fill(~correct, -1e4)
    return (scores.logsumexp(1) - gold.logsumexp(1)).mean()


def train_choice(source, fit, train_groups, hold, check_groups, seed=613, length=112):
    """Обучаем вторую модель с общей функцией потерь для всех сумм диалога."""
    device = get_device()
    print(f"Выбор между ценами и NONE на {device}", flush=True)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tok = DistilBertTokenizerFast.from_pretrained(source, revision=REVISION, fix_mistral_regex=False)
    data = list(batches(training_examples(fit, train_groups, tok, length)))
    check = make_batches(windows(hold, check_groups, tok, length), 64)
    print("Пакетов для обучения и оценки", len(data), len(check), flush=True)
    net = DialogueModel(source).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": net.encoder.transformer.layer[2:].parameters(), "lr": 3.5e-5},
            {"params": net.head.parameters(), "lr": 4e-4},
        ]
    )
    schedule = get_linear_schedule_with_warmup(opt, len(data) // 6, 3 * len(data))
    for epoch in range(3):
        rng.shuffle(data)
        net.train()
        for step, batch in enumerate(data, 1):
            ids, rows, cols, groups, targets = (v.to(device) for v in batch)
            opt.zero_grad(set_to_none=True)
            loss = choice_loss(net(ids, rows, cols), groups, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            schedule.step()
            if step % 100 == 0:
                print(f"Эпоха {epoch + 1}, пакет {step}/{len(data)}", flush=True)
        yield predict(net, check, device).astype(np.float32)
