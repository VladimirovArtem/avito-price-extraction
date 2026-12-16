"""Проверки тарифов в репликах покупателя."""

import unittest

from price_extraction.rates import with_rate
from price_extraction.prices import Chat


def revise(*lines, base="NONE", category="Services"):
    messages = [{"side": t.startswith(">"), "text": t.removeprefix(">")} for t in lines]
    return with_rate(Chat("007", category, messages, None), base)


class ServiceRateTests(unittest.TestCase):
    def test_budget_reply(self):
        self.assertEqual(revise(">Подскажите, какой бюджет на работу?", "450 ₽ / КГ.", base="450 ₽"), "450 ₽ / КГ")
        self.assertEqual(revise("Рассчитываю на ставку 1200₽/час."), "1200₽/час")

    def test_other_price_or_repeated_rate(self):
        self.assertEqual(revise("Могу заплатить 50р/шт", "Бюджет 500р", base="500р"), "500р")
        self.assertEqual(revise("Бюджет 500₽", "Бюджет 500₽/час", base="500₽"), "500₽")
        self.assertEqual(revise("Бюджет 40₽/час", "Бюджет 60₽/час"), "NONE")

    def test_no_commitment(self):
        self.assertEqual(revise(">500р/шт устроит?", "Нет"), "NONE")
        self.assertEqual(revise("Вы берёте 40₽/км?"), "NONE")
        self.assertEqual(revise("При моём бюджете 500₽/час дорого."), "NONE")
        self.assertEqual(revise(">Какая длина у этого рулона?", "400₽/м", base="400₽"), "400₽")

    def test_category_and_unit_boundaries(self):
        self.assertEqual(revise("Бюджет 230₽/кг", category="Goods", base="230₽"), "230₽")
        self.assertEqual(revise("Бюджет 300₽/часовщик", base="300₽"), "300₽")


if __name__ == "__main__":
    unittest.main()
