"""Синтетические проверки контекста и конкуренции сумм с ответом NONE."""

import math
import unittest

import torch

from price_extraction.choice import choice_loss, make_batch
from price_extraction.postprocess import improve
from price_extraction.prices import Chat, candidates


def apply(*lines, base="NONE", proposed="NONE", vertical="Goods"):
    messages = [{"side": t.startswith(">"), "text": t.removeprefix(">")} for t in lines]
    c = Chat("007", vertical, messages, None)
    return improve(c, candidates(c), base, proposed)


class ChoiceTests(unittest.TestCase):
    def test_multiple_windows_and_multiple_valid_positions(self):
        # У первого чата три цены в двух окнах, в двух позициях ответ правильный.
        first = ([([1, 2, 3], [1, 2]), ([4, 5], [1])], [False, True, False, True])
        second = ([([6, 7], [1])], [True, False])
        _, rows, cols, groups, correct = make_batch([first, second])
        self.assertEqual(rows.tolist(), [0, 0, 1, 2])
        self.assertEqual(cols.tolist(), [1, 2, 1, 1])
        logits = torch.zeros(4, requires_grad=True)
        loss = choice_loss(logits, groups, correct)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        self.assertLess(logits.grad[0].item(), 0)
        self.assertLess(logits.grad[2].item(), 0)
        self.assertGreater(logits.grad[1].item(), 0)
        self.assertGreater(logits.grad[3].item(), 0)

    def test_none_competes_with_amount(self):
        _, _, _, groups, correct = make_batch([([([1, 2], [1])], [True, False])])
        loss = choice_loss(torch.tensor([math.log(3)]), groups, correct)
        self.assertAlmostEqual(loss.item(), math.log(4), places=6)


class GuardTests(unittest.TestCase):
    def test_refusal_and_past_price(self):
        self.assertEqual(apply("Бюджет не позволяет за 4500 приобрести", proposed="4500"), "NONE")
        self.assertEqual(apply("Я брал за 900, мой бюджет меньше", proposed="900"), "NONE")
        self.assertEqual(apply("Я за 4500 заберу", proposed="4500"), "4500")
        self.assertEqual(apply("Сколько стоит такой ящик?", ">За 4500 заберу", proposed="4500"), "NONE")

    def test_preserve_competing_amounts(self):
        self.assertEqual(apply("За 9300 заберу", "Или за 8800 куплю", base="9300", proposed="8800"), "9300")
        self.assertEqual(apply("Заберу за 2500", base="2500"), "2500")
        self.assertEqual(
            apply("За 2500?", ">Да", "Поставьте 2500 рублей, я закажу", base="2500", proposed="2500 рублей"),
            "2500 рублей",
        )

    def test_range(self):
        self.assertEqual(apply("Можно купить стол до 5-7х тыс. руб.?"), "7х тыс. руб")
        self.assertEqual(apply("Интересно 470-530 в зависимости от состояния", vertical="Transport"), "530")
        self.assertEqual(apply("В дороге 5-7 дней"), "NONE")

    def test_trade_and_purchase(self):
        self.assertEqual(
            apply("Обмен?", ">Фото и цена?", "За 220 выставлять буду", base="220", vertical="Transport"),
            "NONE",
        )
        self.assertEqual(
            apply("Обмен?", ">Фото и цена?", "Тогда за 220 куплю наличными", base="220", vertical="Transport"),
            "220",
        )

    def test_restrictions_by_category(self):
        self.assertEqual(
            apply(">Подскажите, какой бюджет на работу?", "80₽/км", base="80₽", vertical="Services"), "80₽/км"
        )
        self.assertEqual(apply("Готов снять за 60000", base="60000", vertical="Realty"), "60000")
        self.assertEqual(apply("За 5000 заберу", proposed="5000", vertical="Services"), "NONE")


if __name__ == "__main__":
    unittest.main()
