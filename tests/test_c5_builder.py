"""[4] C5 조립 테스트. 입력·가설·인용문은 모두 가상이다."""
import json

import pytest

from src.insight.c5 import C5
from src.insight.c5_builder import build_c5
from src.insight.hypothesis_generator import PURPOSE, HypothesisDraft, draft_hypotheses
from tests.fake_llm import FakeLLM
from tests.test_hypothesis_input import make_input


def evidence_for(hin, item_id):
    """항목의 회사 청크 1개를 그대로 인용한 근거."""
    code = hin.items[item_id].corp_codes[0]
    eid, chunk = next((i, c) for i, c in hin.chunks.items() if c.corp_code == code)
    return {"id": eid, "quote": chunk.text.split("\n")[0]}


def row(hin, item_ids=None, name="[가상] 가설", verified=True, **changes):
    item_ids = item_ids or [next(iter(hin.items))]
    target = hin.items.get(item_ids[0]) if item_ids else None
    base = {"corp_code": target.corp_codes[0] if target else "", "item_ids": item_ids,
            "evidence": [evidence_for(hin, item_ids[0])] if verified else [],
            "background": "[가상] 설명", "hypothesis": name}
    return base | changes


def build(hin, rows, llm_errors=()):
    got = build_c5(hin, HypothesisDraft.model_validate({"insights": rows}), llm_errors)
    assert C5.model_validate(got.model_dump()) == got  # 파일로 저장했다가 다시 읽어도 규칙을 지킨다
    return got


def by_tier(hin, tier):
    return next(i for i, t in hin.items.items() if t.tier == tier)


def test_five_clean_hypotheses_are_ok_and_code_fills_values():
    hin = make_input()
    got = build(hin, [row(hin, name=f"[가상] 가설 {n}") for n in range(5)])

    assert got.status == "ok" and got.errors == [] and got.request_id == hin.request_id
    assert [i.insight_id for i in got.insights] == ["INS-01", "INS-02", "INS-03", "INS-04", "INS-05"]
    assert all(i.evidence_status == "verified" and i.evidence[0].date == "2099-01-02" for i in got.insights)


def test_tier_is_farthest_item_and_cards_are_sorted_by_tier():
    hin = make_input()
    near, far = by_tier(hin, 1), by_tier(hin, 3)
    got = build(hin, [row(hin, [near, far], name="[가상] 섞인 가설"), row(hin, [near], name="[가상] 가까운 가설")])

    assert [(i.hypothesis, i.tier) for i in got.insights] == [("[가상] 가까운 가설", 1), ("[가상] 섞인 가설", 3)]


def test_rejected_quote_keeps_card_as_unverified_and_makes_partial():
    hin = make_input()
    bad = row(hin, name="[가상] 지어낸 인용", evidence=[{"id": "E01", "quote": "원문에는 없는 지어낸 인용문입니다."}])
    got = build(hin, [*[row(hin, name=f"[가상] 가설 {n}") for n in range(5)], bad])

    card = next(i for i in got.insights if i.evidence_status == "unverified")
    assert card.evidence == [] and card.background == "" and card.hypothesis == ""  # 근거가 없으면 글을 비운다
    assert got.status == "partial" and got.errors == [f"{card.insight_id}: E01: 인용문이 원문에 없어 제외했습니다."]


def test_recovered_only_card_is_unverified_but_keeps_original_quote():
    hin = make_input()
    sentence = "[가상] 당사는 2099년에 설립된 장비 회사로 박막 공정에 쓰는 증착 장비를 공급하고 있습니다."
    hin.chunks["E01"] = hin.chunks["E01"].model_copy(update={"text": sentence})
    item = next(i for i, t in hin.items.items() if hin.chunks["E01"].corp_code in t.corp_codes)
    altered = row(hin, [item], name="[가상] 복원 가설",
                  evidence=[{"id": "E01", "quote": "[가상] 당사는 박막 공정에 쓰는 증착 장비를 공급하고 있습니다."}])
    none = row(hin, [item], name="[가상] 근거 없는 가설", verified=False)
    others = [row(hin, [item], name=f"[가상] 가설 {n}") for n in range(4)]

    got = build(hin, [none, altered, *others])

    card = next(i for i in got.insights if i.hypothesis == "[가상] 복원 가설")
    assert card.evidence_status == "unverified"
    assert [(e.match, e.quote) for e in card.evidence] == [("recovered", sentence)]
    assert got.status == "ok" and got.errors == []  # 복원은 오류가 아니다
    assert [i.hypothesis for i in got.insights][-2:] == ["[가상] 복원 가설", ""]


def test_card_without_evidence_is_normal_unverified():
    hin = make_input()
    got = build(hin, [row(hin, name=f"[가상] 가설 {n}", verified=n > 0) for n in range(6)])

    assert got.status == "ok" and [i.evidence_status for i in got.insights].count("unverified") == 1


@pytest.mark.parametrize("count", [4, 6])
def test_cards_without_evidence_do_not_fill_the_minimum(count):
    hin = make_input()
    got = build(hin, [row(hin, name=f"[가상] 가설 {n}", verified=False) for n in range(count)])

    assert got.status == "partial" and len(got.insights) == count
    assert got.errors == ["가설이 5개보다 적습니다."]


def test_blank_answer_is_a_normal_no_evidence_card():
    hin = make_input()
    blank = row(hin, verified=False) | {"background": "", "hypothesis": ""}
    got = build(hin, [blank, *[row(hin, name=f"[가상] 가설 {n}") for n in range(5)]])

    assert got.status == "ok" and sum(not i.evidence for i in got.insights) == 1


@pytest.mark.parametrize("changes, expected", [
    ({"item_ids": ["COM-99999999"]}, "분석 대상 항목이 없어"),
    ({"item_ids": []}, "분석 대상 항목이 없어"),
    ({"hypothesis": "  "}, "가설 문장이 비어"),
    ({"background": " "}, "설명이 비어"),
])
def test_unusable_draft_is_dropped_with_reason(changes, expected):
    hin = make_input()
    got = build(hin, [row(hin) | changes, row(hin, name="[가상] 남는 가설")])

    assert [i.hypothesis for i in got.insights] == ["[가상] 남는 가설"] and got.insights[0].insight_id == "INS-01"
    assert got.errors[0].startswith("초안 1번 가설") and expected in got.errors[0]
    assert got.status == "partial" and "5개보다 적습니다" in got.errors[-1]


def test_unknown_item_is_removed_but_card_stays():
    hin = make_input()
    first = next(iter(hin.items))
    got = build(hin, [row(hin) | {"item_ids": [first, "COM-99999999", first]}])

    assert got.insights[0].item_ids == [first]
    assert "INS-01: 분석 대상이 아닌 항목(COM-99999999)을 뺐습니다." in got.errors


def test_over_ten_keeps_verified_first():
    hin = make_input()
    near, far = by_tier(hin, 1), by_tier(hin, 3)
    rows = [row(hin, [near], name=f"[가상] 미확인 {n}", verified=False) for n in range(3)]  # 글은 비워진다
    rows += [row(hin, [far], name=f"[가상] 확인 {n}") for n in range(9)]
    got = build(hin, rows)

    names = [i.hypothesis for i in got.insights]
    assert len(names) == 10 and names[0] == "" and got.insights[0].tier == 1  # 남은 것은 차수순
    assert names[1:] == [f"[가상] 확인 {n}" for n in range(9)]
    assert got.status == "partial" and got.errors == ["가설이 10개를 넘어 2개를 제외했습니다."]


def test_upstream_errors_make_partial():
    hin = make_input(errors=["가상 검색 사유"])
    got = build(hin, [row(hin, name=f"[가상] 가설 {n}") for n in range(5)])

    assert got.status == "partial" and got.errors == ["가상 검색 사유"]


@pytest.mark.parametrize("case, expected", [
    ("no_input", "가상 입력 사유"),
    ("no_input_no_reason", "입력이 없습니다"),
    ("llm_error", "가상 호출 실패"),
    ("empty_answer", "반환하지 않았습니다"),
    ("all_dropped", "분석 대상 항목이 없어"),
])
def test_zero_hypotheses_is_error(case, expected):
    hin = make_input()
    rows, llm_errors = [], []
    if case.startswith("no_input"):
        hin = hin.model_copy(update={"calls": [], "chunks": {}, "items": {},
                                     "errors": [] if case.endswith("reason") else ["가상 입력 사유"]})
    elif case == "llm_error":
        llm_errors = ["가상 호출 실패"]
    elif case == "all_dropped":
        rows = [row(hin) | {"item_ids": ["COM-99999999"]}]

    got = build(hin, rows, llm_errors)

    assert got.status == "error" and got.insights == [] and any(expected in e for e in got.errors)
    if case in ("no_input", "llm_error"):
        assert len(got.errors) == 1


def answer(data):
    """호출에 들어온 첫 청크의 첫 줄을 그대로 인용하는 가상 LLM 응답."""
    first = json.loads(data)["evidence"][0]
    return {"evidence": [{"id": first["id"], "quote": first["text"].split("\n")[0]}],
            "background": "[가상] 설명", "hypothesis": f"[가상] {first['id']} 가설"}


def test_connects_with_generator_end_to_end():
    hin = make_input()
    llm = FakeLLM({PURPOSE: answer})

    got = build_c5(hin, *draft_hypotheses(llm, hin))

    assert got.status == "ok" and len(llm.calls) == len(hin.calls) == len(got.insights) == 10
    assert all(i.evidence_status == "verified" for i in got.insights)


def test_failed_company_makes_partial_with_the_other_cards():
    hin = make_input()
    failed = hin.calls[0]

    def one_fails(data):
        if data == failed.data:
            raise TimeoutError("가상 실패")
        return answer(data)

    got = build_c5(hin, *draft_hypotheses(FakeLLM({PURPOSE: one_fails}), hin))

    assert got.status == "partial" and len(got.insights) == 9
    assert got.errors == [f"{failed.company}: 가설 생성 LLM 호출 실패 (TimeoutError)."]
