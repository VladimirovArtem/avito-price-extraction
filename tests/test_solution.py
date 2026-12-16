"""Сборка итогового прогноза для всех категорий без обучения и сетевых запросов."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from price_extraction.ensemble import predict
from price_extraction.files import load_chats, save_submission
from price_extraction.prices import Chat, candidates


def buyer(key, category, text):
    return Chat(key, category, [{"side": False, "text": text}], None)


def confident_predictions(chats):
    groups = [candidates(c) for c in chats]
    # Все кандидаты одинаково убедительны для моделей. Отличия вносит контекст.
    scores = np.full(sum(map(len, groups)), 0.99)
    epochs = np.stack([scores] * 3)
    return predict(chats, groups, scores, scores, epochs, epochs)


class SolutionTests(unittest.TestCase):
    def test_dealer_quote_and_personal_offer(self):
        chats = [
            buyer("01", "Transport", "Дилер вчера предложил 685 тысяч."),
            buyer("02", "Transport", "Я могу предложить 685 тысяч."),
        ]
        before, after = confident_predictions(chats)
        self.assertEqual(before, ["685 тысяч", "685 тысяч"])
        self.assertEqual(after, ["NONE", "685 тысяч"])

    def test_interleaved_categories_and_empty_candidate_list(self):
        chats = [
            buyer("01", "Services", "Бюджет на эту поездку 640₽/км"),
            buyer("02", "Transport", "Дилер вчера предложил 685 тысяч."),
            buyer("03", "Goods", "Заберу сегодня за 8,5к?"),
            buyer("04", "Realty", "Сниму за 47200/месяц"),
            buyer("05", "Services", "Бюджет ремонта уточню позже."),
        ]
        _, answers = confident_predictions(chats)
        self.assertEqual(answers, ["640₽/км", "NONE", "8,5к", "47200/месяц", "NONE"])
        for c in chats:
            c.target = "NONE"
        self.assertEqual(confident_predictions(chats)[1], answers)

    def test_repeated_train_ids_keep_separate_rows(self):
        chats = [
            buyer("06", "Goods", "Заберу сегодня за 8,5к?"),
            buyer("06", "Goods", "Заберу за 14,3к"),
        ]
        self.assertEqual(confident_predictions(chats)[1], ["8,5к", "14,3к"])

    def test_wrong_score_shape_and_non_finite_scores(self):
        c = buyer("08", "Goods", "Заберу за 14,3к")
        s = np.array([0.9])
        epochs = np.stack([s] * 3)
        for invalid in [epochs[:2], np.full_like(epochs, np.nan)]:
            with self.assertRaises(ValueError):
                predict([c], [candidates(c)], s, s, epochs, invalid)

    def test_input_and_output_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            messages = [
                {"side": True, "text": "Полная цена с доставкой 16 тысяч."},
                {"side": False, "text": "Заберу сегодня за 8,5к?"},
            ]
            with (folder / "test.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["chat_id", "vertical", "payload"])
                writer.writerow(["0007", "Goods", json.dumps(messages, ensure_ascii=False)])
            chats = load_chats(folder, "test")
            self.assertIsNone(chats[0].target)
            answer = folder / "answer.csv"
            save_submission(chats, confident_predictions(chats)[1], answer)
            with answer.open(encoding="utf-8", newline="") as stream:
                self.assertEqual(list(csv.reader(stream)), [["chat_id", "target_price"], ["0007", "8,5к"]])
            with self.assertRaises(ValueError):
                save_submission(chats, ["16 тысяч"], answer)

    def test_training_data_need_a_target(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "train.csv").write_text("chat_id,vertical,payload\n01,Goods,[]\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "target"):
                load_chats(folder, "train")


if __name__ == "__main__":
    unittest.main()
