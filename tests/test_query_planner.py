"""[4] 1단계 테스트. C1·C3는 가상 데이터(tests/fixtures), LLM은 FakeLLM이다."""
import json
from collections import Counter

from scripts.run_ripple_classification import C3, Pool
from src.contracts import C1Bundle
from src.insight.query_planner import PURPOSE, clean_queries, company_names, plan_searches, select_targets
from src.insight.search_adapter import retrieve
from tests.conftest import FIXTURES, ROOT
from tests.fake_llm import FakeLLM


def load_pool() -> Pool:
    return Pool.model_validate_json((ROOT / "data" / "ripple_pool.json").read_text(encoding="utf-8-sig"))


def load_c1() -> C1Bundle:
    data = json.loads((FIXTURES / "c1_sample.json").read_text(encoding="utf-8"))
    data.pop("_note")
    return C1Bundle.model_validate(data)


def load_c3(**changes) -> C3:
    data = json.loads((FIXTURES / "c3_sample.json").read_text(encoding="utf-8"))
    return C3.model_validate(data | changes)


def echo(queries):
    """입력받은 모든 항목에 같은 검색어를 돌려주는 가상 LLM 응답."""
    return lambda data: {"items": [{"item_id": i["item_id"], "queries": queries} for i in json.loads(data)["items"]]}


def test_selects_all_tier1_and_top5_of_tier2_and_3():
    c3 = load_c3()
    for a in c3.assignments:  # 2차에서 원래 꼴찌인 항목의 확신도를 가장 높게
        if a == [x for x in c3.assignments if x.tier == 2][-1]:
            a.confidence = 0.99
    picked = select_targets(c3.assignments)
    assert Counter(a.tier for a in picked) == {1: 5, 2: 5, 3: 5}
    assert [a.tier for a in picked] == sorted(a.tier for a in picked)
    tier2 = [a for a in picked if a.tier == 2]
    assert tier2[0].confidence == 0.99
    left = [a.confidence for a in c3.assignments if a.tier == 2 and a not in tier2]
    assert max(left) <= min(a.confidence for a in tier2)


def test_plan_maps_fields_to_companies_and_strips_company_names():
    pool = load_pool()
    llm = FakeLLM({PURPOSE: echo(["SK하이닉스 HBM 증산 → 장비 수주", "삼성전자 적층 공정", "셋째 검색어"])})
    plan = plan_searches(load_c1(), pool, load_c3(), llm)

    assert plan.status == "ok" and plan.errors == [] and plan.request_id == load_c1().request_id
    assert len(plan.targets) == 15 and llm.usage.calls == 1
    assert all(t.queries == ["HBM 증산 장비 수주", "적층 공정"] for t in plan.targets)
    codes = {i.item_id: i.corp_code for i in pool.items}
    reps = {i.item_id: i.rep_companies for i in pool.items}
    for t in plan.targets:
        expected = [codes[t.item_id]] if t.item_type == "company" else [codes[r] for r in reps[t.item_id]]
        assert t.corp_codes == expected
    assert any(t.item_type != "company" for t in plan.targets)
    keys = [(r.corp_code, r.query) for r in plan.requests]
    assert len(keys) == len(set(keys))
    assert keys[0][0] == plan.targets[0].corp_codes[0]  # 1차부터 요청한다


def test_missing_item_falls_back_to_pool_keywords():
    pool = load_pool()

    def reply(data):
        items = json.loads(data)["items"]
        return {"items": [{"item_id": i["item_id"], "queries": ["적층 장비"]} for i in items[1:]]}

    plan = plan_searches(load_c1(), pool, load_c3(), FakeLLM({PURPOSE: reply}))
    first = plan.targets[0]
    keywords = next(i.keywords for i in pool.items if i.item_id == first.item_id)
    assert plan.status == "partial" and first.item_id in plan.errors[0]
    assert all(k in first.queries[0] for k in keywords)
    assert plan.targets[1].queries == ["적층 장비"]


def test_only_missing_items_are_requested_again():
    sent = []

    def reply(data):
        items = json.loads(data)["items"]
        sent.append([i["item_id"] for i in items])
        answered = items[:9] if len(sent) == 1 else items
        return {"items": [{"item_id": i["item_id"], "queries": ["적층 장비"]} for i in answered]}

    llm = FakeLLM({PURPOSE: reply})
    plan = plan_searches(load_c1(), load_pool(), load_c3(), llm)
    assert plan.status == "ok" and llm.usage.calls == 2
    assert sent[1] == sent[0][9:]


def test_empty_llm_answer_is_not_reported_as_ok():
    llm = FakeLLM({PURPOSE: {"items": []}})
    plan = plan_searches(load_c1(), load_pool(), load_c3(), llm)
    assert plan.status == "partial" and len(plan.errors) == 15 and llm.usage.calls == 2


def test_llm_failure_still_produces_queries_without_company_names():
    pool = load_pool()

    def boom(_):
        raise RuntimeError("sk-secret")

    plan = plan_searches(load_c1(), pool, load_c3(), FakeLLM({PURPOSE: boom}))
    assert plan.status == "partial" and len(plan.targets) == 15
    assert len(plan.errors) == 1 and "sk-secret" not in plan.errors[0]
    assert not any(name in q for t in plan.targets for q in t.queries for name in company_names(pool))


def test_mismatched_request_id_stops_before_llm():
    llm = FakeLLM({})
    plan = plan_searches(load_c1(), load_pool(), load_c3(request_id="other"), llm)
    assert plan.status == "error" and plan.targets == [] and plan.requests == [] and llm.usage.calls == 0


def test_pool_version_mismatch_is_reported():
    plan = plan_searches(load_c1(), load_pool(), load_c3(pool_version="old"), FakeLLM({PURPOSE: echo(["장비"])}))
    assert plan.status == "partial" and "pool_version" in plan.errors[0]


def test_clean_queries_drops_name_only_query():
    names = ["SK하이닉스", "LG전자"]
    assert clean_queries(["lg전자", "SK하이닉스 의", "냉각  설비", "설비 냉각"], names) == ["냉각 설비"]


def test_plan_requests_feed_the_adapter():
    plan = plan_searches(load_c1(), load_pool(), load_c3(), FakeLLM({PURPOSE: echo(["적층 장비"])}))

    def search(query, corp_codes=None, k=5):
        code = corp_codes[0]
        return [{"chunk_id": f"{code}-20990101000001-0001", "corp_code": code, "item_ids": [], "company": "가상",
                 "report": "사업보고서", "rcept_no": "20990101000001", "section": "II",
                 "source_url": "https://example.com", "text": "가상 본문", "score": 0.1}]

    result = retrieve(search, plan.requests)
    assert result.status == "ok" and set(result.chunks) == {c for t in plan.targets for c in t.corp_codes}
