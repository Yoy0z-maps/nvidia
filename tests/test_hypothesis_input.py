"""[4] LLM 입력 묶기 테스트. C1·C3는 가상 데이터(tests/fixtures), 청크 본문·접수번호도 가상이다."""
import json

import pytest

from src.insight.hypothesis_input import build_hypothesis_input
from src.insight.query_planner import PURPOSE, plan_searches
from src.insight.search_adapter import AdapterResult, C4Chunk
from tests.fake_llm import FakeLLM
from tests.test_query_planner import echo, load_c1, load_c3, load_pool

RCEPT = "20990102000001"
OUTSIDER = "99999999"  # 검색 대상이 아닌 가상 회사


def make_plan():
    return plan_searches(load_c1(), load_pool(), load_c3(), FakeLLM({PURPOSE: echo(["적층 장비"])}))


def corp_codes_of(plan):
    return list(dict.fromkeys(code for t in plan.targets for code in t.corp_codes))


def make_chunk(corp, order):
    return C4Chunk(chunk_id=f"{corp}-{RCEPT}-{order:04d}", corp_code=corp,
                   item_ids=[f"COM-{corp}", "CAT-999"],  # CAT-999는 검색 대상이 아니다
                   company=f"가상기업{corp}", report="단일판매ㆍ공급계약체결      ", rcept_no=RCEPT, section="",
                   source_url="https://example.com/doc", text=f'[가상] "{corp}" 본문 {order}\n| 표 |', score=0.5)


def make_result(codes, per_company=2, errors=()):
    chunks = {code: [make_chunk(code, n) for n in range(1, per_company + 1)] for code in codes}
    status = "error" if not chunks else "partial" if errors else "ok"
    return AdapterResult(status=status, errors=list(errors), chunks=chunks)


def test_ids_follow_target_order_and_point_back_to_original_chunks():
    plan = make_plan()
    codes = corp_codes_of(plan)
    result = make_result(reversed(codes))  # 결과의 회사 순서와 상관없이 검색 대상 순서로 번호를 붙인다
    got = build_hypothesis_input(load_c1(), plan, result)
    payload = json.loads(got.data)

    assert got.errors == [] and got.request_id == load_c1().request_id
    ids = [e["id"] for e in payload["evidence"]]
    assert ids == list(got.chunks) == [f"E{n:02d}" for n in range(1, len(codes) * 2 + 1)]
    assert [got.chunks[i] for i in ids] == [c for code in codes for c in result.chunks[code]]
    assert [e["text"] for e in payload["evidence"]] == [got.chunks[i].text for i in ids]
    assert list(got.items) == [t.item_id for t in plan.targets]
    assert [i["item_id"] for i in payload["items"]] == list(got.items)


def test_llm_sees_only_the_agreed_fields():
    c1 = load_c1()
    plan = make_plan()
    payload = json.loads(build_hypothesis_input(c1, plan, make_result(corp_codes_of(plan))).data)

    assert set(payload) == {"field", "prompt_final", "keywords", "items", "evidence"}
    assert payload["prompt_final"] == c1.prompt_final and payload["keywords"] == c1.keywords
    assert set(payload["items"][0]) == {"item_id", "name", "item_type", "tier", "impact", "reason", "evidence_ids"}
    first = payload["evidence"][0]
    assert set(first) == {"id", "company", "report", "filed", "section", "text"}
    assert first["report"] == "단일판매ㆍ공급계약체결" and first["filed"] == "2099-01-02" and first["section"] == ""


def test_items_link_to_company_chunks_and_shared_text_appears_once():
    plan = make_plan()
    got = build_hypothesis_input(load_c1(), plan, make_result(corp_codes_of(plan)))
    payload = json.loads(got.data)

    for item in payload["items"]:
        codes = got.items[item["item_id"]].corp_codes
        assert [got.chunks[i].corp_code for i in item["evidence_ids"]] == [c for c in codes for _ in range(2)]
    linked = [i for item in payload["items"] for i in item["evidence_ids"]]
    assert len(linked) > len(set(linked))  # 분야 항목은 대표 기업의 청크를 같이 쓴다
    texts = [e["text"] for e in payload["evidence"]]
    assert len(texts) == len(set(texts))
    assert "CAT-999" not in got.data


def test_company_without_chunks_keeps_its_item_and_inherits_errors():
    plan = make_plan()
    plan.errors, plan.status = ["가상 계획 사유"], "partial"
    first, *rest = corp_codes_of(plan)
    got = build_hypothesis_input(load_c1(), plan, make_result(rest, errors=[f"{first}: 검색 결과가 없습니다."]))
    items = {i["item_id"]: i for i in json.loads(got.data)["items"]}

    empty = [t.item_id for t in plan.targets if t.corp_codes == [first]]
    assert empty and all(items[i]["evidence_ids"] == [] for i in empty)
    assert len(items) == len(plan.targets)
    assert got.errors == ["가상 계획 사유", f"{first}: 검색 결과가 없습니다."]


def test_chunks_of_company_outside_the_plan_are_excluded():
    plan = make_plan()
    got = build_hypothesis_input(load_c1(), plan, make_result([*corp_codes_of(plan), OUTSIDER]))

    assert OUTSIDER not in got.data and all(c.corp_code != OUTSIDER for c in got.chunks.values())
    assert len(got.errors) == 1 and OUTSIDER in got.errors[0]


@pytest.mark.parametrize("case, expected", [
    ("request_id", "request_id"),
    ("c1_error", "C1"),
    ("empty_prompt", "C1"),
    ("plan_error", "검색 계획"),
    ("no_chunks", "청크가 없습니다"),
    ("only_outsider", "청크가 없습니다"),
])
def test_no_llm_input_when_hypotheses_cannot_be_made(case, expected):
    c1, plan = load_c1(), make_plan()
    result = make_result(corp_codes_of(plan))
    if case == "request_id":
        plan.request_id = "other"
    elif case == "c1_error":
        c1 = c1.model_copy(update={"status": "error"})
    elif case == "empty_prompt":
        c1 = c1.model_copy(update={"prompt_final": "  "})
    elif case == "plan_error":
        plan.status = "error"
    elif case == "no_chunks":
        result = make_result([], errors=["가상 검색 실패"])
    else:
        result = make_result([OUTSIDER])

    got = build_hypothesis_input(c1, plan, result)

    assert got.data == "" and got.chunks == {} and got.items == {}
    assert got.request_id == c1.request_id and expected in got.errors[-1]
    if case == "no_chunks":
        assert got.errors[0] == "가상 검색 실패"
