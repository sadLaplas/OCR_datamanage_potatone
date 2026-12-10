from __future__ import annotations

import re


ENDINGS = re.compile(r"[.!?…]+[»”’\"')\]}]*")
ABBREVIATIONS = re.compile(
    r"(?<!\w)(?:т\.\s*[деп]\.|и\s+др\.|(?:рис|табл|стр|им|гг?)\.|e\.g\.|i\.e\.)",
    re.IGNORECASE,
)


def trimmed_span(text: str, left: int, right: int) -> tuple[int, int]:
    while left < right and text[left].isspace():
        left += 1
    while left < right and text[right - 1].isspace():
        right -= 1
    return left, right


def has_content(text: str) -> bool:
    return any(char.isalnum() for char in text)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    # Точки внутри известных сокращений и чисел не считаем границами.
    protected = {i for match in ABBREVIATIONS.finditer(text)
                 for i in range(*match.span()) if text[i] == "."}
    spans = []
    start = 0
    for stop in ENDINGS.finditer(text):
        i, end = stop.span()
        if stop[0] == "." and (i in protected or (
            0 < i < len(text) - 1 and text[i - 1].isdigit() and text[i + 1].isdigit()
        )):
            continue
        left, right = trimmed_span(text, start, end)
        if has_content(text[left:right]):
            spans.append((left, right))
            start = end
    left, right = trimmed_span(text, start, len(text))
    if has_content(text[left:right]):
        spans.append((left, right))
    elif spans and left < right:
        # Отдельные закрывающие знаки в конце остаются в исходном диапазоне.
        spans[-1] = (spans[-1][0], right)
    return spans
