"""Проверки контекста обмена, переспроса и коротких числовых реплик."""

import unittest

from price_extraction.negotiation import reconsider
from price_extraction.prices import Chat, candidates


def predict(*lines, old="NONE", category="Goods"):
    messages = [{"side": x.startswith(">"), "text": x.removeprefix(">")} for x in lines]
    chat = Chat("007", category, messages, None)
    return reconsider(chat, candidates(chat), old)[0]


class NegotiationTests(unittest.TestCase):
    def test_surcharge(self):
        self.assertEqual(
            predict(
                "Обмен на седан интересен?",
                ">Сколько готовы доплатить за седан?",
                "250т",
                old="250т",
                category="Transport",
            ),
            "NONE",
        )
        self.assertEqual(
            predict(
                "Обмен на мотоцикл?",
                ">315к если доплатите",
                "315 многовато, максимум 240",
                old="240",
                category="Transport",
            ),
            "NONE",
        )
        self.assertEqual(
            predict("Обмен на телефон?", ">Доплата 18 тыс", "Давайте хотя бы 15000", old="15000"), "NONE"
        )

    def test_switch_to_purchase(self):
        self.assertEqual(
            predict(
                "Обмен на мою лодку с доплатой?",
                ">Я хочу доплату 40",
                "Тогда за 170 куплю за наличку",
                old="170",
                category="Transport",
            ),
            "170",
        )
        self.assertEqual(
            predict("Обмен?", ">Нет, только деньги", "Максимум 90000", old="90000", category="Transport"),
            "90000",
        )

    def test_trade_in_price(self):
        self.assertEqual(
            predict(
                "Привет! Обмен на авто?",
                ">Фото и цена?",
                "За 170 выставлять буду",
                old="170",
                category="Transport",
            ),
            "NONE",
        )

    def test_stock_or_haggling(self):
        self.assertEqual(predict("39?", ">Нету", old="39"), "NONE")
        self.assertEqual(predict("39?", ">Нет", old="39"), "39")
        self.assertEqual(
            predict("По этому товару торг есть?", ">Предлагайте свои условия", "350?", ">Нету", old="350"),
            "350",
        )
        self.assertEqual(predict("Реально 190?", ">Да, по 190", old="190"), "NONE")
        self.assertEqual(predict("Реально 190?", ">Нет, только по 250", old="190"), "190")

    def test_quantity(self):
        self.assertEqual(predict("Куплю 7пачек", old="7"), "NONE")
        self.assertEqual(predict("Куплю 7пачек", ">Сколько?", "7", old="7"), "NONE")
        self.assertEqual(predict("Куплю 7 пачек", "По 7 за пачку", old="7"), "7")

    def test_clarification(self):
        self.assertEqual(
            predict(
                "2.3 мл рассмотрите?", ">Не понял вопрос о сумме", "2.3 млн. Р.", old="2.3 мл", category="Transport"
            ),
            "2.3 млн. Р.",
        )
        self.assertEqual(predict("За 28000/месяц сниму", old="28000", category="Realty"), "28000/месяц")
        self.assertEqual(predict("За 28000/месяц сниму", old="28000", category="Goods"), "28000")

    def test_earlier_bid(self):
        self.assertEqual(
            predict(
                "8400? Сегодня можно забрать?",
                ">Минимум 13",
                "Нет спасибо, не приеду",
                "Пока доеду 24000 может быть",
                old="24000",
            ),
            "8400",
        )

    def test_pickup_time_is_not_a_bid(self):
        self.assertEqual(
            predict(
                "Можно забрать в 17:30?",
                ">За 5 тысяч за весь набор",
                "Нет спасибо, не приеду",
                "Пока приеду 8000 будет",
                old="8000",
            ),
            "NONE",
        )

    def test_clarification_keeps_exact_substring(self):
        self.assertEqual(
            predict("2.3 мл?", ">Уточните", "2.3 млн. Р .", old="2.3 мл", category="Transport"),
            "2.3 млн. Р",
        )

    def test_service_rate(self):
        self.assertEqual(
            predict("Один баннер 60р за штуку, интересно?", ">За 60 р не найдете", category="Services"), "60р"
        )
        self.assertEqual(
            predict("Один баннер 60р за штуку, интересно?", ">За 80 р не найдете", category="Services"), "NONE"
        )
        self.assertEqual(predict(">Один баннер 60р за штуку, интересно?", "Нет", category="Services"), "NONE")


if __name__ == "__main__":
    unittest.main()
