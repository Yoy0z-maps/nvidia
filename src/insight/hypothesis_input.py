"""[4] 가설 생성의 LLM 입력 묶기 (PRD [4] 4단계의 앞부분). LLM은 부르지 않는다.

    C1(이슈) + SearchPlan(항목) + AdapterResult(회사별 청크)
      → build_hypothesis_input()
      → HypothesisInput
           calls          : 회사마다 하나. data는 그 회사의 LLM 호출에 보낼 JSON
           chunks, items  : 코드가 보관한다 (인용 검증, C5 조립에서 쓴다)
           errors         : 앞 단계에서 이어받은 사유 (C5 status를 정할 때 쓴다)

회사별로 나누는 것은 한 회사의 설명에 다른 회사의 자료가 섞이지 않게 하기 위해서다.
PRD와 다른 점: [2]의 차수 이유(reason)·영향 방향·차수는 LLM에 보내지 않는다. 차수 이유는 확인하지 않은
설명이며, 넣고 뺀 비교(HBM, 각 1회)에서 넣어서 좋아진 점을 찾지 못해 빼기로 했다.
C5의 카드는 최대 MAX_INSIGHTS장이라, 회사가 더 많으면 검색 대상 순서(차수가 가까운 순)로 앞에서만 부른다.

calls가 비어 있으면 가설을 만들 수 없다. LLM을 부르지 않고 C5 error로 끝낸다 (PRD에 없는 연결 기준).
issue_summary는 prompt_final에 들어 있고 확정본이 우선이므로 따로 보내지 않는다.
"""
from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict

from src.contracts import C1Bundle
from src.insight.c5 import MAX_INSIGHTS, filing_date
from src.insight.query_planner import SearchPlan, SearchTarget
from src.insight.search_adapter import AdapterResult, C4Chunk

# 항목에서 LLM에 보여 주는 값
ITEM_FIELDS = {"item_id", "name", "item_type"}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CompanyInput(_Model):
    """회사 하나의 LLM 호출."""

    corp_code: str
    company: str
    item_ids: list[str]  # 이 회사에 연결된 항목. 카드의 item_ids가 된다
    evidence_ids: list[str]
    data: str  # LLM에 보낼 JSON


class HypothesisInput(_Model):
    request_id: str
    calls: list[CompanyInput]  # 검색 대상 순서 (차수가 가까운 회사 먼저)
    chunks: dict[str, C4Chunk]  # "E01" -> 원본 청크
    items: dict[str, SearchTarget]  # item_id -> 검색 대상
    errors: list[str]


def _evidence(evidence_id: str, chunk: C4Chunk) -> dict:
    return {
        "id": evidence_id,
        "report": chunk.report.strip(),
        "filed": filing_date(chunk.chunk_id),  # 접수일이다. 내용의 시점이 아니다.
        "section": chunk.section,
        "text": chunk.text,  # 고치지 않는다. 인용 검증이 이 글자와 대조한다.
    }


def build_hypothesis_input(c1: C1Bundle, plan: SearchPlan, result: AdapterResult) -> HypothesisInput:
    def failed(errors: list[str]) -> HypothesisInput:
        return HypothesisInput(request_id=c1.request_id, calls=[], chunks={}, items={},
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
    with_chunks = [code for code in corp_codes if result.chunks.get(code)]
    if not with_chunks:
        return failed([*errors, "근거로 쓸 청크가 없습니다."])
    if len(with_chunks) > MAX_INSIGHTS:
        errors.append(f"회사가 {MAX_INSIGHTS}곳을 넘어 {len(with_chunks) - MAX_INSIGHTS}곳은 가설을 만들지 않았습니다: "
                      f"{', '.join(with_chunks[MAX_INSIGHTS:])}")

    # 항목과 청크의 연결은 검색 계획을 따른다. 청크의 item_ids에는 검색 대상이 아닌 항목도 있다.
    shared = {"field": c1.field, "prompt_final": c1.prompt_final, "keywords": c1.keywords}
    chunks: dict[str, C4Chunk] = {}
    calls: list[CompanyInput] = []
    for code in with_chunks[:MAX_INSIGHTS]:
        own = {f"E{len(chunks) + n:02d}": chunk for n, chunk in enumerate(result.chunks[code], 1)}
        chunks.update(own)
        targets = [target for target in plan.targets if code in target.corp_codes]
        company = next(iter(own.values())).company
        payload = shared | {
            "company": company,
            "items": [target.model_dump(include=ITEM_FIELDS) for target in targets],
            "evidence": [_evidence(evidence_id, chunk) for evidence_id, chunk in own.items()],
        }
        calls.append(CompanyInput(corp_code=code, company=company, item_ids=[t.item_id for t in targets],
                                  evidence_ids=list(own), data=json.dumps(payload, ensure_ascii=False)))
    return HypothesisInput(
        request_id=c1.request_id,
        calls=calls,
        chunks=chunks,
        items={target.item_id: target for target in plan.targets},
        errors=list(dict.fromkeys(errors)),
    )
