"""Проверка контекста и роли автора реплики на искусственных примерах."""

import unittest

import numpy as np

from price_extraction.ensemble import combine
from price_extraction.prices import Chat, candidates
from price_extraction.speech import review


def chat(*buyer_texts, vertical="Goods", target=None):
    return Chat("007", vertical, [{"text": t, "side": False} for t in buyer_texts], target)


def predict(dialogue, scores, *, refine=True):
    values = np.asarray(scores, dtype=float)
    return combine([dialogue], [candidates(dialogue)], values, values, np.stack([values] * 3), refine=refine)[0]


def preceded_by(seller, *buyer, vertical="Services"):
    dialogue = chat(*buyer, vertical=vertical)
    dialogue.messages.insert(0, {"side": True, "text": seller})
    return dialogue


class ContextTests(unittest.TestCase):
    def test_budget_not_time(self):
        amount = preceded_by("А какой у вас бюджет на декор зала?", "17")
        appointment = preceded_by("Во сколько вам удобно встретиться в студии?", "17")
        self.assertEqual(predict(amount, [0.20]), "17")
        self.assertEqual(predict(appointment, [0.91]), "NONE")

    def test_buyer_continues_the_offer(self):
        dialogue = chat("23", "Я готов", vertical="Services")
        self.assertEqual(predict(dialogue, [0.19], refine=False), "NONE")
        self.assertEqual(predict(dialogue, [0.19]), "23")
        dialogue.messages[-1]["side"] = True
        self.assertEqual(predict(dialogue, [0.19]), "NONE")

    def test_current_amount_in_two_messages(self):
        dialogue = chat("Раньше продавал за 160к. Сейчас 135К", "Ну согласны?", vertical="Services")
        self.assertEqual(predict(dialogue, [0.05, 0.04]), "135К")
        self.assertEqual(predict(chat("Могу доплатить 53 тысячи", "Пойдёт?"), [0.85]), "NONE")

    def test_price_repeat_and_counteroffer(self):
        question = preceded_by("Хочу 2,7 млн", "Это 2 700 000?", vertical="Realty")
        self.assertEqual(predict(question, [0.8]), "NONE")
        self.assertEqual(predict(preceded_by("Хочу 18 тысяч", "За 16 тысяч заберу"), [0.92]), "16 тысяч")

    def test_clarify_not_an_offer(self):
        dialogue = chat("Цена 90 тыс?", "Правильно поняла? Я уточняю условия")
        self.assertEqual(predict(dialogue, [0.98]), "NONE")

    def test_budget_ceiling_and_rejection(self):
        self.assertEqual(predict(chat("Больше 7200 не готов платить"), [0.18]), "7200")
        self.assertEqual(predict(chat("7200 не готов платить"), [0.96]), "NONE")
        self.assertEqual(predict(chat("На 6т не сойдёмся за всё?"), [0.19]), "6т")

    def test_acceptable_amount_after_objection(self):
        dialogue = chat("Кто согласится за 8200?", "Думаю, за 4100 это норма", vertical="Services")
        self.assertEqual(predict(dialogue, [0.9, 0.08]), "4100")

    def test_restore_spelling_with_context(self):
        dialogue = chat("Заберу за 90 ТИСИЧ")
        self.assertEqual(predict(dialogue, [0.90], refine=False), "90")
        self.assertEqual(predict(dialogue, [0.90]), "90 ТИСИЧ")

    def test_confident_offer_wins_over_fallback(self):
        dialogue = chat("Могу за 10 тысяч", "Или за 12 тысяч заберу")
        self.assertEqual(predict(dialogue, [0.25, 0.94]), "12 тысяч")
        self.assertEqual(predict(preceded_by("Отдам за 12500", "Нет, спасибо за консультацию"), []), "NONE")

    def test_no_target_dependency_or_score_mutation(self):
        dialogue = chat("29", "Я готов", target="NONE")
        spans = [candidates(dialogue)]
        scores = np.array([0.24])
        first = review([dialogue], spans, scores, scores, {"Goods": 0.5})
        dialogue.target = "29"
        second = review([dialogue], spans, scores, scores, {"Goods": 0.5})
        self.assertEqual(first.tolist(), [0.5])
        self.assertEqual(first.tolist(), second.tolist())
        self.assertEqual(scores.tolist(), [0.24])


if __name__ == "__main__":
    unittest.main()
