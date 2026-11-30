"""[4] C5 가설 인사이트 형식 (PRD [4] Output).

[4]가 화면에 넘기는 최종 결과의 모양과, 값만 보고 검사할 수 있는 규칙을 정의한다.
인용문이 원문에 있는지, tier가 묶인 항목 중 가장 먼 차수인지는 원문·C3가 필요하므로 뒤 단계에서 검사한다.

PRD 예시(1.0)와 다른 점 (1.1)
    - 근거에 report(공시 이름)와 date(접수일)를 더했다.
    - PRD 공통 규칙에 따라 status·errors를 넣었다.
근거는 공시만 담는다. 기사 근거를 넣게 되면 schema_version을 올린다.

1.1에서 바뀐 점 (1.2)
    - 근거마다 match를 넣었다. exact = LLM의 인용이 원문에 있음, recovered = 다르게 옮긴 인용을 원문으로 바꿈.
    - evidence_status=verified는 exact 근거가 있을 때만이다. unverified도 recovered 근거는 가질 수 있다.
    - 화면 표시: verified → "원문 인용 있음", unverified+근거 → "복원 인용 있음", 근거 0개 → "근거 없음".
    - background(왜 연관되는지)를 넣고 path·impact를 뺐다. hypothesis는 앞으로의 가능성 한 줄이다.
    - 근거가 0개인 카드는 background·hypothesis가 빈 값이다. status의 가설 수는 글이 있는 카드만 센다.
"""
from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# 차수는 [2]가 정의한 것을 그대로 쓴다
from scripts.run_ripple_classification import Tier
from src.contracts import Status
from src.insight.search_adapter import CHUNK_ID

C5_SCHEMA_VERSION = "1.2"  # C1의 SCHEMA_VERSION과는 별개다

MIN_INSIGHTS = 5  # PRD: 요청당 가설 5~10개. 이보다 적으면 ok가 아니라 partial
MAX_INSIGHTS = 10

EvidenceStatus = Literal["verified", "unverified"]
QuoteMatch = Literal["exact", "recovered"]
Text = Annotated[str, Field(pattern=r"\S")]  # 공백만 있는 문자열은 받지 않는다
ItemId = Annotated[str, Field(pattern=r"^(COM-\d{8}|FLD-\d{3}|CAT-\d{3})$")]


def filing_date(chunk_id: str) -> str:
    """청크 번호 속 접수번호 앞 8자리 -> YYYY-MM-DD."""
    day = chunk_id.split("-")[1][:8]
    return f"{day[:4]}-{day[4:6]}-{day[6:]}"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class C5Evidence(_Model):
    chunk_id: str = Field(pattern=CHUNK_ID)
    company: Text
    section: str  # 파서가 남긴 이름을 지우면 비는 청크가 있어 빈 값을 허용한다
    quote: Text  # 원문에서 옮긴 인용문. recovered여도 여기에는 원문만 담는다
    match: QuoteMatch
    source_url: str = Field(pattern=r"^https?://")
    report: Text
    date: str  # 접수일 YYYY-MM-DD (사업연도가 아니다)

    @model_validator(mode="after")
    def _v_date(self) -> "C5Evidence":
        expected = filing_date(self.chunk_id)
        if self.date != expected:
            raise ValueError(f"date는 접수번호의 날짜({expected})와 같아야 합니다: {self.date!r}")
        dt.date.fromisoformat(self.date)  # 달력에 없는 날짜를 막는다
        return self


class C5Insight(_Model):
    insight_id: str = Field(pattern=r"^INS-\d{2}$")
    tier: Tier
    item_ids: list[ItemId] = Field(min_length=1)
    background: str  # 왜 연관되는지. LLM의 설명이며 인용과 대조하지 않는다
    hypothesis: str  # 앞으로의 가능성 한 줄 (추론)
    # verified = LLM의 인용문이 원문에 있다. 경로 전체가 증명됐다는 뜻은 아니다.
    evidence_status: EvidenceStatus
    evidence: list[C5Evidence]

    @model_validator(mode="after")
    def _v_evidence(self) -> "C5Insight":
        # 복원한 근거만으로는 verified가 될 수 없다
        if (self.evidence_status == "verified") != any(e.match == "exact" for e in self.evidence):
            raise ValueError(f"{self.insight_id}: verified는 exact 근거가 1개 이상, unverified는 0개여야 합니다.")
        # 근거가 없는 카드의 글은 화면에 나가지 않는다
        texts = (self.background, self.hypothesis)
        if self.evidence and not all(t.strip() for t in texts):
            raise ValueError(f"{self.insight_id}: 근거가 있으면 background와 hypothesis가 있어야 합니다.")
        if not self.evidence and any(texts):
            raise ValueError(f"{self.insight_id}: 근거가 없으면 background와 hypothesis는 빈 값이어야 합니다.")
        return self


class C5(_Model):
    schema_version: Literal["1.2"] = C5_SCHEMA_VERSION
    status: Status
    errors: list[Text]
    request_id: Text
    insights: list[C5Insight] = Field(max_length=MAX_INSIGHTS)

    @model_validator(mode="after")
    def _v_status(self) -> "C5":
        ids = [i.insight_id for i in self.insights]
        if len(ids) != len(set(ids)):
            raise ValueError(f"insight_id가 중복되었습니다: {ids}")
        if self.status == "ok":
            if sum(bool(i.hypothesis) for i in self.insights) < MIN_INSIGHTS or self.errors:
                raise ValueError(f"status=ok이면 가설이 {MIN_INSIGHTS}개 이상이고 errors가 비어야 합니다.")
        elif not self.errors:
            raise ValueError(f"status={self.status}이면 errors에 사유를 적어야 합니다.")
        elif (self.status == "error") == bool(ids):
            raise ValueError("partial은 가설이 1개 이상, error는 0개여야 합니다.")
        return self
