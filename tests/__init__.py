"""Общие функции для тестов на вымышленных диалогах."""

from price_extraction.prices import Chat


def make_chat(*lines, category="Goods"):
    """Реплики продавца начинаются с >, остальные принадлежат покупателю."""
    messages = [
        {"side": line.startswith(">"), "text": line.removeprefix(">")}
        for line in lines
    ]
    return Chat("007", category, messages, None)
