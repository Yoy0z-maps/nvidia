"""[4] 가설 초안 생성 (PRD [4] 4단계). LLM을 1회 부른다.

    HypothesisInput.data
      → LLM (prompts/insight_hypotheses.md)
      → HypothesisDraft  (검증 전. 인용 대조와 C5 조립은 뒤 단계에서 한다)

LLM에는 판단이 필요한 값만 받는다. 회사·링크·날짜·차수는 코드가 채운다.
개수·길이 규칙은 여기서 강제하지 않는다. 하나가 어긋나도 응답 전체를 버리지 않기 위해서다.
"""
from __future__ import annotations

from pydantic import BaseModel

from scripts.run_ripple_classification import Impact  # 영향 방향은 [2]의 정의를 쓴다
from src.insight.hypothesis_input import HypothesisInput
from src.llm import LLM, load_prompt

PURPOSE = "insight_hypotheses"


class DraftEvidence(BaseModel):
    id: str  # "E01"
    quote: str


class DraftInsight(BaseModel):
    item_ids: list[str]
    hypothesis: str
    path: list[str]
    impact: Impact
    evidence: list[DraftEvidence]


class HypothesisDraft(BaseModel):
    """LLM 구조화 출력."""

    insights: list[DraftInsight]


def draft_hypotheses(llm: LLM, hypothesis_input: HypothesisInput) -> tuple[HypothesisDraft, str]:
    """반환: (초안, 호출 오류). 입력이 비어 있으면 LLM을 부르지 않는다 (사유는 입력의 errors에 있다)."""
    empty = HypothesisDraft(insights=[])
    if not hypothesis_input.data:
        return empty, ""
    try:
        draft = llm.parse(load_prompt("insight_hypotheses"), hypothesis_input.data, HypothesisDraft,
                          purpose=PURPOSE)
    except Exception as exc:  # 화면에는 C5 error로 알려야 하므로 예외를 밖으로 내보내지 않는다
        return empty, f"가설 생성 LLM 호출 실패 ({type(exc).__name__})."
    return draft, ""
