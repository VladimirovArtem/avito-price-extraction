"""Проверка уточнений суммы и контекста на искусственных примерах."""

import unittest

import numpy as np

from price_extraction.ensemble import combine
from price_extraction.prices import Chat, candidates


def predict(messages, probabilities, *, vertical="Goods", extended_rules=True):
    # Знак «+» помечает ответ продавца.
    chat = Chat(
        "0007", vertical, [{"text": m.removeprefix("+"), "side": m.startswith("+")} for m in messages], None
    )
    scores = np.array(probabilities, dtype=float)
    return combine(
        [chat], [candidates(chat)], scores, scores, np.stack([scores] * 3), refine=True,
        extended_rules=extended_rules,
    )[0]


class EvidenceTests(unittest.TestCase):
    def test_delivery_cap_is_not_price(self):
        self.assertEqual(predict(["Обычно доставка по городу не более 350р"], [0.09]), "NONE")
        self.assertEqual(predict(["За 3500 заберу", "Доставка по городу максимум 450р"], [0.91, 0.95]), "3500")

    def test_discount_repeated(self):
        self.assertEqual(
            predict(["Возможна скидка в 3000 руб?", "+Обдумайте моё условие", "Уступите 3к?"], [0.7, 0.85]), "NONE"
        )
        self.assertEqual(predict(["Уступите за 3к?"], [0.85]), "3к")

    def test_installment(self):
        self.assertEqual(
            predict(["40 тысяч сразу остальные по 12 тысяч в месяц"], [0.93, 0.11], vertical="Transport"),
            "NONE",
        )
        self.assertEqual(
            predict(["Могу дать 220 тысяч за машину сразу"], [0.93], vertical="Transport"), "220 тысяч"
        )

    def test_offer_separated_by_attachments(self):
        m = ["+А какая ваша цена?", "<PHOTO>", "<PHOTO>", "Документы на прицеп готовы", "73Т/Р"]
        self.assertEqual(predict(m, [0.041], vertical="Services"), "73Т/Р")
        self.assertEqual(predict(m, [0.041], vertical="Services", extended_rules=False), "NONE")

    def test_refused_offer(self):
        m = ["Интересует видеокарта 8100₽", "+За такую цену нет, к сожалению"]
        self.assertEqual(predict(m, [0.02], vertical="Services"), "8100₽")

    def test_competing_prices(self):
        m = ["За 5600?", "4900?", "+Только 5600"]
        self.assertEqual(predict(m, [0.54, 0.89]), "5600")
        self.assertEqual(predict(["Заберу за 2500", "+Маловато", "А 2800?"], [0.92, 0.30]), "2800")

    def test_budget_ceiling(self):
        self.assertEqual(predict(["У нас 180 это потолок"], [0.08], vertical="Transport"), "180")

    def test_larger_seller_amount_does_not_replace_bid(self):
        self.assertEqual(predict(["За 3700 заберу", "+4000", "Слишком дорого для поездки"], [0.96]), "3700")

    def test_no_candidates(self):
        self.assertEqual(predict(["Какой торг по этому лоту?", "+За 15 тысяч", "Спасибо"], []), "NONE")


if __name__ == "__main__":
    unittest.main()
