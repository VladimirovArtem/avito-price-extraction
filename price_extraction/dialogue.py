"""Совместная оценка нескольких упоминаний цены в окне диалога."""

import random
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from transformers import (
    DistilBertModel,
    DistilBertTokenizerFast,
    get_linear_schedule_with_warmup,
)

from .prices import ARTIFACT

MODEL = "DeepPavlov/distilrubert-base-cased-conversational"
REVISION = "9b4f8c20bdc51934ef2ef586ef9afee85549cccb"
TOPICS = {"Goods": "товары", "Transport": "транспорт", "Realty": "недвижимость", "Services": "услуги"}


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def marked_chat(chat, spans):
    by_turn = defaultdict(list)
    for span in spans:
        by_turn[span.index].append(span)
    texts = []
    for index, message in enumerate(chat.messages):
        raw = message["text"].replace("[MASK]", "      ")
        for span in reversed(by_turn[index]):
            raw = raw[: span.start] + " [MASK] " + span.text + " " + raw[span.end :]
        role = "Продавец" if message["side"] else "Покупатель"
        texts.append(f"{role}: {ARTIFACT.sub(' ', raw)}")
    return " ".join(texts)


def windows(chats, groups, tokenizer, max_len=96):
    """Каждый маркер оцениваем один раз. Соседние окна могут иметь общий контекст."""
    if max_len < 48:
        raise ValueError("В окне должно хватать места на маркер и контекст")
    active = [(c, g) for c, g in zip(chats, groups, strict=True) if g]
    topics = {k: tokenizer.encode(v, add_special_tokens=False) for k, v in TOPICS.items()}
    result = []
    offset = 0
    for start in range(0, len(active), 512):
        block = active[start : start + 512]
        tokenized = tokenizer([marked_chat(c, g) for c, g in block], add_special_tokens=False, verbose=False)[
            "input_ids"
        ]
        for (c, spans), tokens in zip(block, tokenized, strict=True):
            prefix = [tokenizer.cls_token_id, *topics[c.vertical], tokenizer.sep_token_id]
            budget = max_len - len(prefix) - 1
            markers = [i for i, t in enumerate(tokens) if t == tokenizer.mask_token_id]
            if len(markers) != len(spans):
                raise ValueError(f"Неверное число маркеров в диалоге {c.chat_id}")
            i = 0
            while i < len(markers):
                start_pos = max(0, min(markers[i] - budget // 3, len(tokens) - budget))
                ids = prefix + tokens[start_pos : start_pos + budget] + [tokenizer.sep_token_id]
                positions = []
                # Маркеры у границы окна переносим в следующее, чтобы сохранить правый контекст.
                end_pos = start_pos + budget
                if end_pos < len(tokens):
                    end_pos -= 12
                while i < len(markers) and markers[i] < end_pos:
                    positions.append((len(prefix) + markers[i] - start_pos, offset + i))
                    i += 1
                result.append((ids, positions))
            offset += len(spans)
    return result


def make_batches(examples, size):
    ordered = sorted(examples, key=lambda x: len(x[0]))
    batches = []
    for start in range(0, len(ordered), size):
        block = ordered[start : start + size]
        width = ((len(block[-1][0]) + 15) // 16) * 16
        padded = [ids + [0] * (width - len(ids)) for ids, _ in block]
        indices = [(row, pos, index) for row, (_, marks) in enumerate(block) for pos, index in marks]
        rows, positions, indices = torch.tensor(indices).T
        batches.append((torch.tensor(padded), rows, positions, indices))
    return batches


class DialogueModel(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.encoder = DistilBertModel.from_pretrained(
            source,
            revision=REVISION,
            output_attentions=False,
            output_hidden_states=False,
            weights_only=True,
            attn_implementation="eager",
        )
        self.encoder.embeddings.requires_grad_(False)
        self.encoder.transformer.layer[:2].requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.encoder.config.dim, 1))

    def forward(self, ids, rows, positions):
        hidden = self.encoder(ids, attention_mask=ids.ne(0)).last_hidden_state
        return self.head(hidden[rows, positions]).squeeze(-1)


@torch.inference_mode()
def predict(net, batches, device):
    net.eval()
    scores = np.empty(sum(len(idx) for _, _, _, idx in batches))
    for ids, rows, positions, idx in batches:
        logits = net(ids.to(device), rows.to(device), positions.to(device))
        scores[idx.numpy()] = logits.sigmoid().cpu().numpy()
    return scores


def train_dialogue(source, chats, groups, n_train, labels, seed=42, epochs=3):
    device = get_device()
    print(f"Обучение DistilRuBERT на {device}", flush=True)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = DistilBertTokenizerFast.from_pretrained(source, revision=REVISION, fix_mistral_regex=False)
    train = make_batches(windows(chats[:n_train], groups[:n_train], tokenizer), 32)
    evaluation = make_batches(windows(chats[n_train:], groups[n_train:], tokenizer), 64)
    print(f"Пакетов для обучения и оценки {len(train)} и {len(evaluation)}", flush=True)
    targets = torch.tensor(labels, dtype=torch.float32)
    net = DialogueModel(source).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": net.encoder.transformer.layer[2:].parameters(), "lr": 4e-5},
            {"params": net.head.parameters(), "lr": 5e-4},
        ]
    )
    schedule = get_linear_schedule_with_warmup(optimizer, len(train) // 5, epochs * len(train))
    for epoch in range(epochs):
        net.train()
        rng.shuffle(train)
        for step, (ids, rows, positions, idx) in enumerate(train):
            optimizer.zero_grad(set_to_none=True)
            logits = net(ids.to(device), rows.to(device), positions.to(device))
            loss = nn.functional.binary_cross_entropy_with_logits(logits, targets[idx].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            if (step + 1) % 100 == 0:
                print(f"Эпоха {epoch + 1}, пакет {step + 1}/{len(train)}", flush=True)
        yield predict(net, evaluation, device)
