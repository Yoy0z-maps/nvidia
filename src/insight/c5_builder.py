"""[4] C5 조립과 상태 처리 (PRD [4] 4·5단계의 마지막). LLM은 부르지 않는다.

    HypothesisInput + HypothesisDraft + 회사별 LLM 호출 오류
      → build_c5()
      → C5

가설 정리: 쓸 수 없는 초안 제외 → 인용 검증 → tier(가장 먼 차수)·evidence_status 채우기
          → 근거가 남지 않은 카드는 설명·한 줄을 비움
          → 10개를 넘으면 verified를 먼저 남김 → 차수순 정렬 → INS 번호.
errors에는 앞 단계 사유, 제외한 가설·항목, 탈락한 인용을 모두 담는다. 하나라도 있으면 ok가 아니다.
"""
from __future__ import annotations

from collections.abc import Sequence

from pydantic import ValidationError

from src.contracts import Status
from src.insight.c5 import C5, MAX_INSIGHTS, MIN_INSIGHTS, C5Insight
from src.insight.evidence_check import check_evidence
from src.insight.hypothesis_generator import DraftInsight, HypothesisDraft
from src.insight.hypothesis_input import HypothesisInput

_TEMP_ID = "INS-00"  # 정렬한 뒤에 번호를 매긴다


def _one(draft: DraftInsight, hin: HypothesisInput) -> tuple[C5Insight | None, list[str]]:
    """초안 1개 -> (가설 또는 None, 사유). 가설이 None이면 사유는 제외한 이유 하나다."""
    item_ids = list(dict.fromkeys(i.strip() for i in draft.item_ids))
    known = [i for i in item_ids if i in hin.items]
    if not known:
        return None, ["분석 대상 항목이 없어 제외했습니다."]

    notes = [f"분석 대상이 아닌 항목({i})을 뺐습니다." for i in item_ids if i not in hin.items]
    evidence, rejected = check_evidence(draft.model_copy(update={"item_ids": known}), hin.chunks, hin.items)
    background, hypothesis = draft.background.strip(), draft.hypothesis.strip()
    if not evidence:
        background = hypothesis = ""  # 근거가 없으면 설명과 한 줄을 내보내지 않는다
    elif not background:
        return None, ["설명이 비어 제외했습니다."]
    elif not hypothesis:
        return None, ["가설 문장이 비어 제외했습니다."]
    try:
        insight = C5Insight(
            insight_id=_TEMP_ID, tier=max(hin.items[i].tier for i in known), item_ids=known,
            background=background, hypothesis=hypothesis,
            evidence_status="verified" if any(e.match == "exact" for e in evidence) else "unverified",
            evidence=evidence)
    except ValidationError:
        return None, ["C5 형식에 맞지 않아 제외했습니다."]
    return insight, notes + rejected


def build_c5(hin: HypothesisInput, draft: HypothesisDraft, llm_errors: Sequence[str] = ()) -> C5:
    errors = [*hin.errors, *llm_errors]
    kept: list[tuple[C5Insight, list[str]]] = []
    for number, row in enumerate(draft.insights, 1):
        insight, notes = _one(row, hin)
        if insight is None:
            errors += [f"초안 {number}번 가설: {note}" for note in notes]
        else:
            kept.append((insight, notes))

    # 두 번의 정렬은 순서를 유지하므로, 같은 차수 안에서는 verified → 복원 근거만 → 근거 없음 순이고
    # 그 안은 LLM이 쓴 순서다
    kept.sort(key=lambda pair: (pair[0].evidence_status != "verified", not pair[0].evidence))
    if len(kept) > MAX_INSIGHTS:
        errors.append(f"가설이 {MAX_INSIGHTS}개를 넘어 {len(kept) - MAX_INSIGHTS}개를 제외했습니다.")
    kept = sorted(kept[:MAX_INSIGHTS], key=lambda pair: pair[0].tier)

    insights: list[C5Insight] = []
    for number, (insight, notes) in enumerate(kept, 1):
        insight_id = f"INS-{number:02d}"
        insights.append(insight.model_copy(update={"insight_id": insight_id}))
        errors += [f"{insight_id}: {note}" for note in notes]

    if hin.calls and not llm_errors and not draft.insights:
        errors.append("LLM이 가설을 반환하지 않았습니다.")
    written = sum(bool(i.hypothesis) for i in insights)  # 근거 없음 카드는 가설 수에 넣지 않는다
    if insights and written < MIN_INSIGHTS:
        errors.append(f"가설이 {MIN_INSIGHTS}개보다 적습니다.")
    errors = list(dict.fromkeys(e for e in errors if e.strip()))
    if not insights and not errors:  # 입력이 비었는데 사유가 전달되지 않은 경우
        errors.append("가설을 만들 입력이 없습니다.")

    status: Status = "error" if not insights else "ok" if written >= MIN_INSIGHTS and not errors else "partial"
    return C5(status=status, errors=errors, request_id=hin.request_id, insights=insights)
