"""[4] 가설 생성의 LLM 입력 묶기 (PRD [4] 4단계의 앞부분). LLM은 부르지 않는다.

    C1(이슈) + SearchPlan(항목) + AdapterResult(회사별 청크)
      → build_hypothesis_input()
      → HypothesisInput
           data           : LLM에 보낼 JSON
           chunks, items  : 코드가 보관한다 (인용 검증, C5 조립에서 쓴다)
           errors         : 앞 단계에서 이어받은 사유 (C5 status를 정할 때 쓴다)

data가 비어 있으면 가설을 만들 수 없다. LLM을 부르지 않고 C5 error로 끝낸다 (PRD에 없는 연결 기준).
issue_summary는 prompt_final에 들어 있고 확정본이 우선이므로 따로 보내지 않는다.
"""
from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict

from src.contracts import C1Bundle
from src.insight.c5 import filing_date
from src.insight.query_planner import SearchPlan, SearchTarget
from src.insight.search_adapter import AdapterResult, C4Chunk

# 항목에서 LLM에 보여 주는 값. 검색어·회사 코드·confidence는 보내지 않는다.
ITEM_FIELDS = {"item_id", "name", "item_type", "tier", "impact", "reason"}


class HypothesisInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    data: str
    chunks: dict[str, C4Chunk]  # "E01" -> 원본 청크
    items: dict[str, SearchTarget]  # item_id -> 검색 대상
    errors: list[str]


def _evidence(evidence_id: str, chunk: C4Chunk) -> dict:
    return {
        "id": evidence_id,
        "company": chunk.company,
        "report": chunk.report.strip(),
        "filed": filing_date(chunk.chunk_id),  # 접수일이다. 내용의 시점이 아니다.
        "section": chunk.section,
        "text": chunk.text,  # 고치지 않는다. 인용 검증이 이 글자와 대조한다.
    }


def build_hypothesis_input(c1: C1Bundle, plan: SearchPlan, result: AdapterResult) -> HypothesisInput:
    def failed(errors: list[str]) -> HypothesisInput:
        return HypothesisInput(request_id=c1.request_id, data="", chunks={}, items={},
                               errors=list(dict.fromkeys(errors)))

    if c1.request_id != plan.request_id:
        return failed(["C1과 검색 계획의 request_id가 다릅니다."])
    errors = [*plan.errors, *result.errors]
    if c1.status == "error" or not c1.prompt_final.strip():
        return failed([*errors, "유효한 C1 확정 프롬프트가 없습니다."])
    if plan.status == "error" or not plan.targets:
        return failed([*errors, "유효한 검색 계획이 없습니다."])

    # 번호는 검색 대상 순서(1차 먼저)로 회사를 훑고, 회사 안에서는 검색 결과 순서를 따른다
    corp_codes = list(dict.fromkeys(code for target in plan.targets for code in target.corp_codes))
    errors += [f"{code}: 검색 대상이 아닌 회사의 청크를 제외했습니다." for code in result.chunks if code not in corp_codes]
    chunks: dict[str, C4Chunk] = {}
    ids_of: dict[str, list[str]] = {}  # corp_code -> 번호
    for code in corp_codes:
        for chunk in result.chunks.get(code, []):
            evidence_id = f"E{len(chunks) + 1:02d}"
            chunks[evidence_id] = chunk
            ids_of.setdefault(code, []).append(evidence_id)
    if not chunks:
        return failed([*errors, "근거로 쓸 청크가 없습니다."])

    # 항목과 청크의 연결은 검색 계획을 따른다. 청크의 item_ids에는 검색 대상이 아닌 항목도 있다.
    payload = {
        "field": c1.field,
        "prompt_final": c1.prompt_final,
        "keywords": c1.keywords,
        "items": [target.model_dump(include=ITEM_FIELDS)
                  | {"evidence_ids": [i for code in target.corp_codes for i in ids_of.get(code, [])]}
                  for target in plan.targets],
        "evidence": [_evidence(evidence_id, chunk) for evidence_id, chunk in chunks.items()],
    }
    return HypothesisInput(
        request_id=c1.request_id,
        data=json.dumps(payload, ensure_ascii=False),
        chunks=chunks,
        items={target.item_id: target for target in plan.targets},
        errors=list(dict.fromkeys(errors)),
    )
