"""[4] 가설 초안 생성 (PRD [4] 4단계). 회사마다 LLM을 1회 부른다.

    HypothesisInput.calls
      → 회사별 LLM 호출 (prompts/insight_hypotheses.md), 기본은 동시 호출
      → HypothesisDraft  (검증 전. 인용 대조와 C5 조립은 뒤 단계에서 한다)

LLM에는 판단이 필요한 값만 받는다(근거, 설명, 한 줄). 항목·회사·링크·날짜·차수는 코드가 채운다.
개수·길이 규칙은 여기서 강제하지 않는다. 하나가 어긋나도 응답 전체를 버리지 않기 위해서다.
한 회사의 호출이 실패해도 나머지 회사의 결과는 남기고 사유만 돌려준다.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from src.insight.c5 import MAX_INSIGHTS
from src.insight.hypothesis_input import CompanyInput, HypothesisInput
from src.llm import LLM, load_prompt

PURPOSE = "insight_hypotheses"
MAX_WORKERS = MAX_INSIGHTS  # 동시에 보내는 호출 수. 1이면 순서대로 부른다


class DraftEvidence(BaseModel):
    id: str  # "E01"
    quote: str


class DraftCard(BaseModel):
    """LLM 구조화 출력 (회사 하나). 칸 순서가 LLM이 쓰는 순서다. 근거를 먼저 고른다."""

    evidence: list[DraftEvidence]
    background: str
    hypothesis: str


class DraftInsight(DraftCard):
    """코드가 어느 회사의 어느 항목에 대한 것인지 붙인 초안."""

    corp_code: str
    item_ids: list[str]


class HypothesisDraft(BaseModel):
    insights: list[DraftInsight]


def draft_hypotheses(llm: LLM, hypothesis_input: HypothesisInput,
                     max_workers: int = MAX_WORKERS) -> tuple[HypothesisDraft, list[str]]:
    """반환: (초안, 회사별 호출 오류). 입력이 비어 있으면 LLM을 부르지 않는다 (사유는 입력의 errors에 있다)."""
    calls = hypothesis_input.calls
    if not calls:
        return HypothesisDraft(insights=[]), []
    instructions = load_prompt("insight_hypotheses")

    def one(call: CompanyInput) -> tuple[DraftInsight | None, str]:
        try:
            card = llm.parse(instructions, call.data, DraftCard, purpose=PURPOSE)
        except Exception as exc:  # 화면에는 C5 errors로 알려야 하므로 예외를 밖으로 내보내지 않는다
            return None, f"{call.company}: 가설 생성 LLM 호출 실패 ({type(exc).__name__})."
        return DraftInsight(corp_code=call.corp_code, item_ids=call.item_ids, **card.model_dump()), ""

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(one, calls))  # 결과 순서는 calls 순서와 같다
    return (HypothesisDraft(insights=[draft for draft, _ in results if draft]),
            [error for _, error in results if error])
