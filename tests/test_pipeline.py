"""Синтетические проверки извлечения цен, метрики и формата ответа."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from price_extraction.evaluation import evaluate
from price_extraction.ensemble import combine
from price_extraction.files import save_submission
from price_extraction.training import fold_split
from price_extraction.prices import Chat, candidates, original_price


def chat(*buyer_texts, vertical="Goods", target=None, key="007"):
    return Chat(key, vertical, [{"text": t, "side": False} for t in buyer_texts], target)


def predict(c, probabilities):
    arr = np.array(probabilities, dtype=float)
    return combine([c], [candidates(c)], arr, arr, np.stack([arr] * 3))[0]


class PipelineTests(unittest.TestCase):
    def test_role_and_redactions(self):
        c = chat("Телефон <PHONE-458>, предлагаю 12,5к?")
        c.messages.insert(0, {"side": True, "text": "Цена 16 тысяч"})
        self.assertEqual([s.text for s in candidates(c)], ["12,5к"])
        self.assertEqual(predict(c, [0.9]), "12,5к")

    def test_no_buyer_offer(self):
        c = chat("Торг по стеллажу возможен?", "Дорого")
        c.messages.insert(1, {"side": True, "text": "Отдам за 14 тысяч"})
        self.assertEqual(predict(c, []), "NONE")

    def test_range_spelling(self):
        c = chat("Бюджет 12–13 тысяч")
        self.assertEqual(predict(c, [0.76, 0.70]), "13 тысяч")
        self.assertEqual(predict(chat("Думаю, 13–12 тысяч"), [0.8, 0.78]), "13")

    def test_higher_counteroffer(self):
        c = chat("За 12 тысяч заберу этот светильник", "Ну максимум 13 тысяч")
        c.messages.insert(1, {"side": True, "text": "Могу за 14."})
        self.assertEqual(predict(c, [0.90, 0.73]), "13 тысяч")

    def test_followup_with_missing_unit(self):
        c = chat("Предлагаю 30 000", "35 заберу")
        self.assertEqual(predict(c, [0.90, 0.71]), "35")

    def test_preserve_spelling(self):
        for price in ["55  000₽", "12,5к", "3,2 млн", "27+ ку", "2.5кк", "150 тисч рублей"]:
            with self.subTest(price=price):
                c = chat(f"Возьму за {price}?", vertical="Realty")
                self.assertEqual([original_price(c, s) for s in candidates(c)], [price] * len(candidates(c)))
                self.assertTrue(candidates(c))

    def test_not_a_purchase_price(self):
        for message in [
            "Скидка 3270 рублей на витрину?",
            "Сколько просите за 2 набора?",
            "Доплата 527 рублей за обмен",
            "200 км пробег?",
        ]:
            with self.subTest(text=message):
                self.assertEqual(predict(chat(message), [0.95]), "NONE")

    def test_grouped_split(self):
        examples = [chat("Добрый день, интересует комплект", key=str(k)) for k in range(50)] * 2
        train, holdout = fold_split(examples, 1)
        self.assertTrue(train and holdout)
        self.assertFalse({c.chat_id for c in train} & {c.chat_id for c in holdout})
        self.assertEqual(len(train) + len(holdout), len(examples))

    def test_metric_matches_assignment(self):
        gold = ["13 тысяч", "NONE", "8.5к", "шесть сотен", "NONE"]
        result = ["13 тысяч", "1 лям", "8к", "NONE", "NONE"]
        chats = [chat(target=text) for text in gold]
        for vertical in ["Transport", "Realty", "Services"]:
            chats.extend([chat(vertical=vertical, target="200"), chat(vertical=vertical, target="NONE")])
            result.extend(["200", "NONE"])
        scores = evaluate(chats, result)
        self.assertAlmostEqual(scores["Goods"], 1 / 3)
        self.assertAlmostEqual(scores["Macro"], (1 / 3 + 3) / 4)

    def test_submission_format_and_atomic_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "answer.csv"
            chats = [chat("За 12,5к?", key="001"), chat("Привет", key="010")]
            save_submission(chats, ["12,5к", "NONE"], path)
            raw = path.read_bytes()
            with path.open(encoding="utf-8", newline="") as stream:
                self.assertEqual(
                    list(csv.reader(stream)), [["chat_id", "target_price"], ["001", "12,5к"], ["010", "NONE"]]
                )
            for bad in [["12500", "NONE"], ["12,5к", ""], ["NONE"]]:
                with self.assertRaises(ValueError):
                    save_submission(chats, bad, path)
                self.assertEqual(path.read_bytes(), raw)
            with self.assertRaises(ValueError):
                save_submission([chats[0]] * 2, ["NONE", "NONE"], path)


if __name__ == "__main__":
    unittest.main()
