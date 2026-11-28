"""[4] C5 형식 테스트. tests/fixtures/c5_sample.json의 내용은 모두 가상이다."""
import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.insight.c5 import C5, filing_date

SAMPLE = json.loads((Path(__file__).parent / "fixtures" / "c5_sample.json").read_text(encoding="utf-8"))
VERIFIED, UNVERIFIED = SAMPLE["insights"]


def bundle(status, count, errors):
    cards = [copy.deepcopy(VERIFIED) | {"insight_id": f"INS-{n:02d}"} for n in range(1, count + 1)]
    return SAMPLE | {"status": status, "errors": errors, "insights": cards}


def with_card(**changes):
    return SAMPLE | {"insights": [copy.deepcopy(VERIFIED) | changes]}


def with_evidence(**changes):
    return with_card(evidence=[VERIFIED["evidence"][0] | changes])


def test_sample_round_trips():
    assert C5.model_validate(SAMPLE).model_dump(mode="json") == SAMPLE


@pytest.mark.parametrize("status, count, errors", [
    ("ok", 5, []),
    ("ok", 10, []),
    ("partial", 1, ["사유"]),
    ("partial", 4, ["사유"]),
    ("partial", 5, ["사유"]),  # 개수를 채워도 앞 단계 오류가 있으면 partial
    ("error", 0, ["사유"]),
])
def test_accepted_status(status, count, errors):
    assert C5.model_validate(bundle(status, count, errors)).status == status


@pytest.mark.parametrize("status, count, errors", [
    ("ok", 4, []),
    ("ok", 5, ["사유"]),
    ("ok", 11, []),
    ("partial", 0, ["사유"]),
    ("partial", 3, []),
    ("partial", 11, ["사유"]),
    ("partial", 3, [" "]),
    ("error", 1, ["사유"]),
    ("error", 0, []),
])
def test_rejected_status(status, count, errors):
    with pytest.raises(ValidationError):
        C5.model_validate(bundle(status, count, errors))


@pytest.mark.parametrize("data", [
    with_card(evidence=[]),  # verified인데 근거 없음
    with_card(evidence_status="unverified"),  # unverified인데 근거 있음
    with_card(insight_id="1"),
    with_card(tier=4),
    with_card(impact="good"),
    with_card(item_ids=[]),
    with_card(item_ids=["ABC-001"]),
    with_card(item_ids=["COM-123"]),
    with_card(hypothesis="  "),
    with_card(path=["출발만"]),
    with_card(path=["출발", " "]),
    with_card(confidence=0.9),  # 계약에 없는 필드
    with_evidence(chunk_id="E01"),  # LLM에 보여 주는 짧은 번호는 최종 결과에 남기지 않는다
    with_evidence(company=""),
    with_evidence(quote=" "),
    with_evidence(source_url="dart.fss.or.kr"),
    with_evidence(report=""),
    with_evidence(date="2098-12-31"),  # 접수번호 날짜와 다름
    with_evidence(date="20990101"),
    with_evidence(chunk_id="00000000-20990231000001-0042", date="2099-02-31"),  # 달력에 없는 날짜
    with_evidence(source_type="filing"),
    SAMPLE | {"schema_version": "1.0"},
    SAMPLE | {"insights": [VERIFIED, UNVERIFIED | {"insight_id": "INS-01"}]},
    {k: v for k, v in SAMPLE.items() if k != "errors"},
])
def test_rejected_values(data):
    with pytest.raises(ValidationError):
        C5.model_validate(data)


def test_empty_section_is_allowed():
    assert C5.model_validate(with_evidence(section="")).insights[0].evidence[0].section == ""


def test_filing_date_comes_from_receipt_number():
    assert filing_date("00000000-20990101000001-0042") == "2099-01-01"
