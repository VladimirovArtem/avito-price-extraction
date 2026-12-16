"""Проверка интерпретации цены на искусственных примерах торга."""

import unittest

from price_extraction.confirmation import check
from price_extraction.prices import Chat, candidates


def predict(*lines, old="NONE", category="Goods"):
    # Реплики продавца помечены символом >.
    chat = Chat(
        "0007", category, [{"side": x.startswith(">"), "text": x.removeprefix(">")} for x in lines], None
    )
    return check(chat, candidates(chat), old)[0]


class ConfirmationTests(unittest.TestCase):
    def test_explicit_agreement(self):
        self.assertEqual(predict(">Могу за 17 тр", "Хорошо. За 17 тыс. Завтра в 12?", ">Ок"), "17 тыс")
        self.assertEqual(predict(">Цена 17 тр", "Хорошо. Правильно, 17 тыс?", ">Да"), "NONE")
        self.assertEqual(predict(">За 17 тр", "Хорошо", ">Ок"), "NONE")

    def test_other_costs(self):
        self.assertEqual(predict("У нас на бензин 800 рублей максимум"), "NONE")
        self.assertEqual(predict("За доставку 900р максимум"), "NONE")
        self.assertEqual(predict("Доплата 20 тыс это потолок"), "NONE")
        self.assertEqual(predict("Ну 85тыс это прям край"), "85тыс")

    def test_interval(self):
        self.assertEqual(predict("Интересно 550–640 в зависимости от состояния"), "640")
        self.assertEqual(predict("Интересно 640–550 в зависимости от состояния"), "NONE")
        self.assertEqual(predict("Можно купить в подарок до 3-4х тыс. Руб.?"), "4х тыс. Руб")
        self.assertEqual(predict("Оценка от 200 до 260. В этом диапазоне мы бы подумали."), "260")
        self.assertEqual(predict("Оценка от 200 до 260."), "NONE")

    def test_conversational_units(self):
        self.assertEqual(predict("За 30-ку отдадите?", old="30"), "30-ку")
        self.assertEqual(predict("За 7ка сегодня договоримся?", old="7"), "7ка")
        self.assertEqual(predict("За 10 км от города", old="10"), "10")

    def test_more_precise_bid(self):
        self.assertEqual(predict("Могу предложить 45 млн наличными", ">Нет", "45 максимум", old="45"), "45 млн")
        self.assertEqual(predict("Раньше покупал за 25 тыс", "25 максимум", old="25"), "25")
        self.assertEqual(predict("Продам за270000", ">Цена?", "За 270, торг есть", old="270"), "270000")
        self.assertEqual(
            predict("За 2300?", ">Да", "Установите цену 2300 рублей я закажу", old="2300"), "2300 рублей"
        )

    def test_exchange(self):
        self.assertEqual(predict("Предлагаю 3 млн+автомобиль", ">Обмен обсудим", old="3 млн"), "NONE")
        self.assertEqual(predict("За 35 тысяч+свет", ">Без доплаты", old="35 тысяч"), "35 тысяч")

    def test_competing_quote(self):
        self.assertEqual(predict("К сожалению нет, мне в другом месте предложили за 18", old="18"), "NONE")
        self.assertEqual(predict("Мне предложили за 18, за столько и возьму", old="18"), "18")

    def test_previous_offer(self):
        self.assertEqual(predict("Привет! 950 интересно?", ">Нет", "Давай 800", old="800"), "950")
        self.assertEqual(predict("В магазине 950", ">Нет", "Давай 800", old="800"), "800")

    def test_price_or_quantity(self):
        self.assertEqual(predict(">Сколько готовы предложить за партию?", "93 р шт за хорошие втулки"), "93 р")
        self.assertEqual(predict(">Сколько вам нужно бронзовых втулок?", "90 шт"), "NONE")
        self.assertEqual(predict("Добрый день, интересует комплект по 700 можно?"), "700")
        self.assertEqual(predict("В семь тысяч уложимся?"), "семь тысяч")

    def test_booking(self):
        self.assertEqual(predict("1800 занятия на час, если да можно на субботу?", category="Services"), "1800")
        self.assertEqual(predict("Аренда на год по 25.000", category="Realty"), "25.000")
        self.assertEqual(predict("Аренда с первым взносом за 10 дней", category="Realty"), "NONE")

    def test_empty(self):
        self.assertEqual(predict("Может торг?", ">15 000 с доставкой", "Нет"), "NONE")


if __name__ == "__main__":
    unittest.main()
