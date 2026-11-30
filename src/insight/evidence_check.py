"""[4] 인용 검증 (PRD [4] 5단계). LLM은 부르지 않는다.

    가설 초안 1개 + HypothesisInput의 chunks·items
      → check_evidence()
      → (C5Evidence 목록, 탈락 사유 목록)

확인 순서: 번호가 넘겨준 목록에 있음 → 청크의 회사가 가설에 묶인 항목의 회사임
          → 글자·숫자가 MIN_QUOTE_CHARS 이상
          → 인용문이 LLM에 넘긴 청크 본문에 있으면 match="exact"
          → 없으면 조각마다 같은 청크의 원문을 찾아 match="recovered" (quote_recovery.py), 못 찾으면 탈락.
인용문이 원문에 있다는 것만 확인한다. 그 인용이 가설을 뒷받침하는지는 판정하지 않는다.
"""
from __future__ import annotations

from collections.abc import Mapping

from pydantic import ValidationError

from src.insight.c5 import C5Evidence, filing_date
from src.insight.hypothesis_generator import DraftInsight
from src.insight.query_planner import SearchTarget
from src.insight.quote_recovery import recover_quote, split_quote
from src.insight.search_adapter import C4Chunk
from src.research.validator import normalize_quote_text, quote_in_text

# PRD에 없는 기준 (사용자 확인). 글자·숫자만 센다: 공백·기호까지 세면 표 구분선(|---|)이 통과한다.
MIN_QUOTE_CHARS = 10


def quote_length(quote: str) -> int:
    return sum(ch.isalnum() for ch in quote)


def _reject_reason(evidence_id: str, quote: str, chunk: C4Chunk | None, corp_codes: set[str]) -> str:
    """원문 대조 전에 거르는 탈락 사유. 대조할 수 있으면 ""."""
    if chunk is None:
        return f"{evidence_id}: 넘겨준 근거 번호가 아니어서 제외했습니다."
    if chunk.corp_code not in corp_codes:
        return f"{evidence_id}: 가설 항목의 회사가 아닌 청크여서 제외했습니다."
    if quote_length(quote) < MIN_QUOTE_CHARS:
        return f"{evidence_id}: 인용문이 너무 짧아 제외했습니다."
    return ""


def _matches(quote: str, text: str) -> list[tuple[str, str | None]]:
    """(match, 화면에 낼 원문) 목록. 원문을 찾지 못한 조각은 None."""
    if quote_in_text(quote, text):
        return [("exact", quote)]
    return [("recovered", recover_quote(part, text, MIN_QUOTE_CHARS)) for part in split_quote(quote)]


def check_evidence(insight: DraftInsight, chunks: Mapping[str, C4Chunk],
                   items: Mapping[str, SearchTarget]) -> tuple[list[C5Evidence], list[str]]:
    # 카드는 회사 하나의 것이다. 항목에 대표 회사가 여럿이어도 그 호출에 넣은 회사의 청크만 받는다
    corp_codes = {code for item_id in insight.item_ids if item_id in items for code in items[item_id].corp_codes
                  if code == insight.corp_code}
    passed: dict[tuple[str, str], C5Evidence] = {}  # (청크, 정규화한 인용문) -> 같은 근거는 한 번만
    rejected: list[str] = []
    for row in insight.evidence:
        evidence_id, quote = row.id.strip(), row.quote.strip()
        chunk = chunks.get(evidence_id)
        reason = _reject_reason(evidence_id, quote, chunk, corp_codes)
        if reason:
            rejected.append(reason)
            continue
        for match, found in _matches(quote, chunk.text):
            if found is None:
                rejected.append(f"{evidence_id}: 인용문이 원문에 없어 제외했습니다.")
                continue
            try:
                evidence = C5Evidence(
                    chunk_id=chunk.chunk_id, company=chunk.company, section=chunk.section, quote=found,
                    match=match, source_url=chunk.source_url, report=chunk.report.strip(),
                    date=filing_date(chunk.chunk_id))
            except ValidationError:  # 청크의 링크·날짜 등이 C5 형식에 맞지 않음
                rejected.append(f"{evidence_id}: 근거 정보가 C5 형식에 맞지 않아 제외했습니다.")
                continue
            key = (chunk.chunk_id, normalize_quote_text(found))
            if key not in passed or match == "exact":  # 같은 원문이면 exact가 recovered보다 우선한다
                passed[key] = evidence
    return list(passed.values()), list(dict.fromkeys(rejected))
