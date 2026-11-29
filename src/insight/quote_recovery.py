"""[4] 인용 복원. LLM은 부르지 않는다.

LLM이 원문을 줄이거나 어미를 바꿔 옮긴 인용에 대해, 같은 청크에서 해당하는 원문 문장·표 행을 찾는다.
    - 글자·숫자가 순서대로 MIN_OVERLAP 이상 겹쳐야 한다 (MIN_BLOCK자 이상 이어진 덩어리의 합).
    - 인용에 있는 숫자는 찾은 원문에 모두 있어야 한다.
    - 표 제목([표] ...)은 근거가 아니다.
찾은 것은 원문의 글자지만 LLM이 그 문장을 바르게 읽었다는 뜻은 아니다. 뜻을 뒤집은 인용도 통과할 수 있어
복원한 근거는 verified로 세지 않는다 (c5.py). 두 기준값은 HBM 첫 실행의 탈락 인용을 보고 정했다.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from collections.abc import Iterator

MIN_OVERLAP = 0.8
MIN_BLOCK = 3

_ELLIPSIS = re.compile(r"\.\.\.|…")
# 한국어 문장 끝("다." 등). 마침표 뒤에 숫자가 오면 소수점·날짜로 보고 자르지 않는다
_SENTENCE_END = re.compile(r"(?<=[다음함됨임]\.)(?=\s|[^\d\s])")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def split_quote(quote: str) -> list[str]:
    """말줄임표로 이은 인용을 조각으로 나눈다."""
    return [part.strip() for part in _ELLIPSIS.split(quote) if part.strip()]


def _segments(text: str) -> Iterator[str]:
    """청크의 문장과 표 행. 모두 text에 글자 그대로 들어 있는 부분이다."""
    for line in text.split("\n"):
        for part in ([line] if line.lstrip().startswith("|") else _SENTENCE_END.split(line)):
            part = part.strip()
            if part and not part.startswith("[표]"):
                yield part


def _letters(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalnum())


def recover_quote(part: str, text: str, min_chars: int) -> str | None:
    """인용 조각에 해당하는 원문 문장·표 행. 없으면 None. 조각과 원문 모두 글자·숫자가 min_chars 이상이어야 한다."""
    wanted = _letters(part)
    if sum(ch.isalnum() for ch in part) < min_chars:
        return None
    numbers = set(_NUMBER.findall(part))
    best, found = 0.0, None
    for segment in _segments(text):
        if sum(ch.isalnum() for ch in segment) < min_chars or not numbers <= set(_NUMBER.findall(segment)):
            continue
        blocks = difflib.SequenceMatcher(None, wanted, _letters(segment), autojunk=False).get_matching_blocks()
        ratio = sum(block.size for block in blocks if block.size >= MIN_BLOCK) / len(wanted)
        if ratio > best or (found and ratio == best and len(segment) < len(found)):  # 같은 비율이면 짧은 원문
            best, found = ratio, segment
    return found if best >= MIN_OVERLAP else None
