"""[4] C5 가설 인사이트 형식 (PRD [4] Output).

[4]가 화면에 넘기는 최종 결과의 모양과, 값만 보고 검사할 수 있는 규칙을 정의한다.
인용문이 원문에 있는지, tier가 묶인 항목 중 가장 먼 차수인지는 원문·C3가 필요하므로 뒤 단계에서 검사한다.

PRD 예시(1.0)와 다른 점 (1.1)
    - 근거에 report(공시 이름)와 date(접수일)를 더했다.
    - PRD 공통 규칙에 따라 status·errors를 넣었다.
근거는 공시만 담는다. 기사 근거를 넣게 되면 schema_version을 올린다.
"""
from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# 차수·영향 방향은 [2]가 정의한 것을 그대로 쓴다
from scripts.run_ripple_classification import Impact, Tier
from src.contracts import Status
from src.insight.search_adapter import CHUNK_ID

C5_SCHEMA_VERSION = "1.1"  # C1의 SCHEMA_VERSION과는 별개다

MIN_INSIGHTS = 5  # PRD: 요청당 가설 5~10개. 이보다 적으면 ok가 아니라 partial
MAX_INSIGHTS = 10
MIN_PATH = 2  # 파급 경로는 출발과 도착이 있어야 한다

EvidenceStatus = Literal["verified", "unverified"]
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
    quote: Text  # 원문에서 옮긴 인용문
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
    hypothesis: Text
    path: list[Text] = Field(min_length=MIN_PATH)
    impact: Impact
    # verified = 인용문이 원문에 있다. 경로 전체가 증명됐다는 뜻은 아니다.
    evidence_status: EvidenceStatus
    evidence: list[C5Evidence]

    @model_validator(mode="after")
    def _v_evidence(self) -> "C5Insight":
        # 대조에 실패한 인용문은 화면에 나가지 않는다
        if (self.evidence_status == "verified") != bool(self.evidence):
            raise ValueError(f"{self.insight_id}: verified는 근거가 1개 이상, unverified는 0개여야 합니다.")
        return self


class C5(_Model):
    schema_version: Literal["1.1"] = C5_SCHEMA_VERSION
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
            if len(ids) < MIN_INSIGHTS or self.errors:
                raise ValueError(f"status=ok이면 가설이 {MIN_INSIGHTS}개 이상이고 errors가 비어야 합니다.")
        elif not self.errors:
            raise ValueError(f"status={self.status}이면 errors에 사유를 적어야 합니다.")
        elif (self.status == "error") == bool(ids):
            raise ValueError("partial은 가설이 1개 이상, error는 0개여야 합니다.")
        return self
