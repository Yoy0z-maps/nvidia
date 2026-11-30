"""[1]→[2]→[3] 연결 테스트. LLM·MCP·DART는 가짜이고 기업 관계는 가상 데이터다."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

import scripts.run_ripple_classification as rc
from src.contracts import C1Bundle
from src.ingestion.corp_registry import CorpInfo, CorpRegistry
from src.news_agent.news import company_terms
from src.ripple import flow as fl
from src.ripple.pool_builder import PoolBuildError, PoolBuilder, find_pool, fit_tiers, get_or_build_pool
from tests.fake_llm import FakeLLM

ROOT = Path(__file__).resolve().parent.parent
C1_PATH = ROOT / "tests" / "fixtures" / "c1_sample.json"


def load_c1() -> C1Bundle:
    data = json.loads(C1_PATH.read_text(encoding="utf-8"))
    data.pop("_note", None)
    return C1Bundle.model_validate(data)


def registry(n: int = 60) -> CorpRegistry:
    corps = [CorpInfo(corp_code="00164779", corp_name="SK하이닉스", stock_code="000660")]
    corps += [CorpInfo(corp_code=f"{10000000 + i}", corp_name=f"가상기업{i:02d}", stock_code=f"{900000 + i}")
              for i in range(n)]
    return CorpRegistry(corps)


def draft(n_companies: int, n_themes: int, tiers=(1, 2, 3), extra_bad: bool = True, start: int = 0) -> dict:
    comps = [{"name": f"가상기업{start + i:02d}", "tier": tiers[i % len(tiers)], "relation": "[가상] 연결 고리",
              "keywords": ["가상", "HBM"]} for i in range(n_companies)]
    if extra_bad:
        comps += [{"name": "존재하지않는회사", "tier": 1, "relation": "x", "keywords": ["x"]},
                  {"name": "SK하이닉스", "tier": 1, "relation": "자기 자신", "keywords": ["x"]}]
    themes = [{"name": f"가상분야{start + i}", "item_type": "field" if i % 2 else "category",
               "tier": tiers[i % len(tiers)], "relation": "[가상] 테마", "keywords": ["가상"],
               "rep_companies": [f"가상기업{start + i % max(n_companies, 1):02d}", "없는회사"]}
              for i in range(n_themes)]
    return {"criteria": {"tier1": "직접", "tier2": "공급망", "tier3": "그 다음"}, "companies": comps, "themes": themes}


# ---------------------------------------------------------------------------
def test_company_terms():
    assert "하이닉스" in company_terms("SK하이닉스")
    assert company_terms("삼성전자") == ("삼성전자",)
    assert company_terms("(주)동진쎄미켐") == ("동진쎄미켐",)
    assert company_terms("LG디스플레이") == ("LG디스플레이", "디스플레이")
    assert company_terms("LG전자") == ("LG전자",)   # 너무 일반적인 줄임말은 쓰지 않는다


def test_fit_tiers_moves_overflow_and_promotes():
    items = [rc.PoolItem(item_id=f"COM-{10000000 + i}", name=f"c{i}", item_type="company", default_tier=1,
                         relation="r", keywords=["k"], corp_code=f"{10000000 + i}") for i in range(40)]
    out = fit_tiers(items, [])
    assert [sum(1 for x in out if x.default_tier == t) for t in (1, 2, 3)] == [5, 15, 20]
    only3 = [i.model_copy(update={"default_tier": 3}) for i in items[:36]]
    out = fit_tiers(only3, [])
    assert [sum(1 for x in out if x.default_tier == t) for t in (1, 2, 3)] == [5, 15, 16]
    assert fit_tiers(items[:30], []) is None


def test_pool_builder_resolves_and_validates():
    llm = FakeLLM({"ripple_pool": [draft(28, 14)]})
    pool, dropped = PoolBuilder(llm, registry()).build(load_c1(), "00164779")
    rc.check_pool(pool)
    names = [i.name for i in pool.items]
    assert "SK하이닉스" not in names and "존재하지않는회사" not in names
    assert any("존재하지않는회사" in d for d in dropped)
    themes = [i for i in pool.items if i.item_type != "company"]
    assert themes and all(i.item_id.startswith(("FLD-", "CAT-")) for i in themes)
    assert pool.anchor.corp_code == "00164779" and pool.pool_version.endswith("-llm")
    payload = json.loads(llm.calls[0][1])
    assert payload["disclosure"] and payload["want"]["tier1"] >= 5


def test_pool_builder_asks_again_when_short():
    llm = FakeLLM({"ripple_pool": [draft(10, 5), draft(20, 10, start=10)]})
    pool, _ = PoolBuilder(llm, registry()).build(load_c1(), "00164779")
    rc.check_pool(pool)
    assert len(llm.calls) == 2
    assert "가상기업00" in json.loads(llm.calls[1][1])["exclude"]


def test_pool_builder_gives_up():
    llm = FakeLLM({"ripple_pool": [draft(5, 2)]})
    with pytest.raises(PoolBuildError):
        PoolBuilder(llm, registry()).build(load_c1(), "00164779")


def test_get_or_build_pool_prefers_existing(settings):
    llm = FakeLLM({"ripple_pool": [draft(28, 14)]})
    pool, path, created, _ = get_or_build_pool(settings, load_c1(), "00164779", llm, registry())
    assert created and path.exists()
    again, path2, created2, _ = get_or_build_pool(settings, load_c1(), "00164779", llm, registry())
    assert not created2 and path2 == path and len(llm.calls) == 1
    assert find_pool(settings, "99999999") is None


def test_targets_from_c3_dedupes_and_follows_reps():
    pool = rc.Pool.model_validate_json((ROOT / "data" / "ripple_pool.json").read_text(encoding="utf-8-sig"))
    c3 = rc.C3(status="ok", errors=[], request_id="r", field="HBM", pool_version=pool.pool_version,
               assignments=[rc.Assignment(item_id=i.item_id, name=i.name, item_type=i.item_type, tier=i.default_tier,
                                          impact="unclear", reason="[가상]", confidence=0.5) for i in pool.items])
    targets = fl.targets_from_c3(c3, pool, pool.anchor.corp_code)
    codes = [t.corp_code for t in targets]
    assert len(codes) == len(set(codes)) == sum(1 for i in pool.items if i.item_type == "company")
    assert pool.anchor.corp_code not in codes
    assert [t.tier for t in targets] == sorted(t.tier for t in targets)


def test_build_skips_ready_companies(settings, storage, monkeypatch):
    storage.upsert_company("00000001", "준비된기업", "000001", status="READY")
    storage.upsert_document(document_id="D1", corp_code="00000001", rcept_no="20260101000001",
                            report_name="사업보고서", document_type="사업보고서", published_at="2026-01-01",
                            ingestion_status="READY")
    storage.upsert_company("00000002", "제외기업", "000002", status="EXCLUDED")
    collected = []

    def fake_collect(app, corp_code, corp_name, stock_code, **kw):
        collected.append(corp_code)
        storage.upsert_company(corp_code, corp_name, stock_code, status="READY")
        storage.upsert_document(document_id="D3", corp_code=corp_code, rcept_no="20260101000003",
                                report_name="사업보고서", document_type="사업보고서", published_at="2026-01-01",
                                ingestion_status="READY")
        return {"ingested": ["D3"], "skipped_existing": [], "failed": []}

    import src.pipeline as pl
    monkeypatch.setattr(pl, "collect_company", fake_collect)
    monkeypatch.setattr(pl, "embed_and_index", lambda app, progress: {"embedded": 3})
    monkeypatch.setattr(pl, "make_collector", lambda *a, **k: object())

    class App:
        pass
    import dataclasses

    @dataclasses.dataclass
    class FakeApp:
        settings: object
        storage: object
        dart: object = None
        llm: object = None
        collector: object = None

    app = FakeApp(settings, storage)
    targets = [fl.BuildItem("00000001", "준비된기업", "000001", 1), fl.BuildItem("00000002", "제외기업", "000002", 2),
               fl.BuildItem("00000003", "새기업", "000003", 2)]
    rep = fl.build_company_data(app, targets, use_mcp=False)
    assert collected == ["00000003"]
    assert [t.status for t in targets] == ["SKIPPED_READY", "SKIPPED_EXCLUDED", "READY"]
    assert rep.embedding == {"embedded": 3}


def test_build_does_not_embed_when_all_ready(settings, storage, monkeypatch):
    storage.upsert_company("00000001", "준비된기업", "000001", status="READY")
    storage.upsert_document(document_id="D1", corp_code="00000001", rcept_no="20260101000001",
                            report_name="사업보고서", document_type="사업보고서", published_at="2026-01-01",
                            ingestion_status="READY")
    import src.pipeline as pl
    monkeypatch.setattr(pl, "embed_and_index", lambda *a, **k: pytest.fail("임베딩하면 안 됨"))
    import types
    app = types.SimpleNamespace(settings=settings, storage=storage, dart=None, llm=None)
    rep = fl.build_company_data(app, [fl.BuildItem("00000001", "준비된기업", "000001", 1)], use_mcp=False)
    assert rep.counts() == {"SKIPPED_READY": 1}


def test_resolve_company():
    reg = registry()
    assert fl.resolve_company(reg, "000660").corp_name == "SK하이닉스"
    assert fl.resolve_company(reg, "SK하이닉스").stock_code == "000660"
    with pytest.raises(fl.CompanyNotFound):
        fl.resolve_company(reg, "없는회사이름")


# ---------------------------------------------------------------------------
# MCP 어댑터
# ---------------------------------------------------------------------------
class FakeMCP:
    def __init__(self, pages):
        self.pages = pages
        self.allowed_tools = set()
        self.tools = {"get_disclosure_list": None, "get_corp_code": None}
        self.timeout_s = 5
        self.args_seen = []

    def check_runtime(self):
        return ["KRX_API_KEY 미설정 - 주가(KRX) Tool이 실패합니다."]   # KRX 경고는 무시돼야 한다

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def call(self, name, args):
        self.args_seen.append((name, args))
        if name == "get_corp_code":
            return {"list": [{"corp_code": "00164779", "corp_name": "SK하이닉스", "stock_code": "000660"}]}
        page = int(args["page_no"])
        if page > len(self.pages):
            raise RuntimeError("MCP Tool 오류 (get_disclosure_list): 013 조회된 데이타가 없습니다")
        return {"status": "000", "total_page": len(self.pages), "list": self.pages[page - 1]}


class FakeDart:
    def __init__(self):
        self.calls = []

    def list_disclosures(self, *a, **k):
        self.calls.append("list")
        return [{"rcept_no": "direct"}]

    def download_document(self, rcept_no):
        self.calls.append(("download", rcept_no))
        return {f"{rcept_no}.xml": b"<DOCUMENT/>"}


def test_mcp_dart_lists_with_pagination(settings):
    from src.ingestion.mcp_dart import MCPDartClient
    mcp = FakeMCP([[{"rcept_no": "1"}], [{"rcept_no": "2"}]])
    dart = FakeDart()
    with MCPDartClient(settings, dart, mcp=mcp) as c:
        assert c.source == "mcp"
        items = c.list_disclosures("00164779", "20250101", "20261127", "A")
        assert [i["rcept_no"] for i in items] == ["1", "2"]
        assert mcp.args_seen[0][1]["page_no"] == "00001" and mcp.args_seen[0][1]["page_count"] == "100"
        assert mcp.args_seen[0][1]["pblntf_ty"] == "A"
        assert c.find_corp(stock_code="000660")["corp_code"] == "00164779"
        c.download_document("20260101000001")
    assert dart.calls == [("download", "20260101000001")]   # 원문은 OpenDART 원본 XML


def test_mcp_dart_falls_back_to_direct(settings):
    from src.ingestion.mcp_dart import MCPDartClient
    mcp = FakeMCP([])
    mcp.check_runtime = lambda: ["MCP 서버 미설치: x"]
    dart = FakeDart()
    with MCPDartClient(settings, dart, mcp=mcp) as c:
        assert c.source == "direct" and "미설치" in c.fallback_reason
        assert c.list_disclosures("00164779", "20250101", "20261127") == [{"rcept_no": "direct"}]
        assert c.find_corp(stock_code="000660") is None


def test_flow_end_to_end_with_fakes(settings, monkeypatch):
    """stage1(가짜 뉴스 agent) → 확정 → stage2(가짜 LLM, 저장된 풀) → stage3(수집 대체)."""
    import shutil
    import types

    shutil.copy(ROOT / "data" / "ripple_pool.json", settings.data_dir / "ripple_pool.json")
    pool = rc.Pool.model_validate_json((ROOT / "data" / "ripple_pool.json").read_text(encoding="utf-8-sig"))
    c1 = load_c1()

    class Agent:
        def run(self, c0, progress=None):
            assert (c0.company, c0.stock_code, c0.field) == ("SK하이닉스", "000660", "HBM")
            return c1.model_copy(update={"request_id": c0.request_id})

    assign = {"assignments": [{"item_id": i.item_id, "tier": i.default_tier, "impact": "positive",
                               "reason": "[가상]", "confidence": 0.6} for i in pool.items]}
    llm = FakeLLM({"ripple_classification": [assign]})
    built = []
    monkeypatch.setattr(fl, "build_company_data",
                        lambda app, targets, progress=None, **kw: (built.append((targets, kw)) or fl.BuildReport(items=targets)))
    reg = CorpRegistry([CorpInfo(corp_code=pool.anchor.corp_code, corp_name="SK하이닉스", stock_code="000660")])
    app = types.SimpleNamespace(settings=settings, storage=None, registry=reg)
    monkeypatch.setattr(fl, "company_is_ready", lambda storage, code: True)   # 기준 기업은 이미 임베딩됨

    flow = fl.RippleFlow(app, llm=llm, news_agent=Agent(), use_mcp=False)
    state = flow.stage1("SK하이닉스", "HBM")
    assert state.anchor_build.items[0].status == "SKIPPED_READY"
    flow.confirm_prompt(state, c1.prompt_draft + "\n추가 지시")
    assert state.c1.edited
    c3 = flow.stage2(state)
    assert c3.status == "ok" and not state.pool_created
    payload = json.loads(llm.calls[0][1])
    assert payload["prompt_final"].endswith("추가 지시") and "disclosure_excerpts" in payload
    flow.stage3(state)
    targets, kw = built[0]
    assert kw["anchor_code"] == pool.anchor.corp_code and targets
    d = flow.flow_dir(state.request_id)
    assert {p.name for p in d.iterdir()} >= {"c1_draft.json", "c1.json", "c3.json", "build.json"}

    # 4단계: 검색 계획은 실제 query_planner, 청크와 가설 LLM 응답은 가상
    from scripts import run_insight_search
    from src.insight import query_planner
    from src.insight.c5 import C5
    from src.insight.hypothesis_generator import PURPOSE as HYPOTHESIS
    from tests.test_c5_builder import answer
    from tests.test_hypothesis_input import corp_codes_of, make_result
    from tests.test_query_planner import echo

    def fake_search(app_, c1_, c3_, pool_, llm_):
        assert (c1_, c3_) == (state.c1, state.c3) and pool_ == pool
        plan = query_planner.plan_searches(c1_, pool_, c3_, llm_)
        return {"request_id": c1_.request_id, "field": c1_.field, "status": plan.status, "errors": plan.errors,
                "seconds": {"search": 0.1}, "search_calls": 0, "search_cache_hits": 0, "llm_usage": {},
                "plan": plan.model_dump(), "result": make_result(corp_codes_of(plan)[:10]).model_dump()}

    monkeypatch.setattr(run_insight_search, "search", fake_search)
    hyp_llm = FakeLLM({HYPOTHESIS: answer})
    c5 = flow.stage4(state, query_llm=FakeLLM({query_planner.PURPOSE: echo(["적층 장비"])}), hypothesis_llm=hyp_llm)
    assert c5.request_id == state.request_id and c5.insights and len(hyp_llm.calls) == len(c5.insights)
    assert C5.model_validate_json((d / "c5.json").read_text(encoding="utf-8")) == c5
    meta = json.loads((d / "c5_meta.json").read_text(encoding="utf-8"))
    assert meta["seconds"]["stage4_total"] >= meta["seconds"]["hypothesis_llm"]
    assert json.loads((d / "search.json").read_text(encoding="utf-8"))["request_id"] == state.request_id


def test_mcp_dart_error_falls_back_per_call(settings):
    from src.ingestion.mcp_dart import MCPDartClient
    mcp = FakeMCP([])

    async def boom(name, args):
        raise RuntimeError("MCP Tool 오류 (get_disclosure_list): fetch failed")
    mcp.call = boom
    dart = FakeDart()
    with MCPDartClient(settings, dart, mcp=mcp) as c:
        assert c.list_disclosures("00164779", "20250101", "20261127") == [{"rcept_no": "direct"}]
        assert c.source == "mcp" and c.calls["mcp_failed"] == 1


def test_load_saved_flow_state(settings):
    """저장된 단계 파일(c1·c3·build·c5)로 화면 상태를 다시 만든다 (API 호출 없음)."""
    import shutil
    import types

    from src.ui.flow_view import load_state

    shutil.copy(ROOT / "data" / "ripple_pool.json", settings.data_dir / "ripple_pool.json")
    pool = rc.Pool.model_validate_json((ROOT / "data" / "ripple_pool.json").read_text(encoding="utf-8-sig"))
    c1 = load_c1()
    d = settings.runs_dir / "flow" / c1.request_id
    d.mkdir(parents=True)
    (d / "c1.json").write_text(c1.model_dump_json(), encoding="utf-8")
    c3 = rc.C3(status="ok", errors=[], request_id=c1.request_id, field=c1.field, pool_version=pool.pool_version,
               assignments=[rc.Assignment(item_id=i.item_id, name=i.name, item_type=i.item_type, tier=i.default_tier,
                                          impact="unclear", reason="[가상]", confidence=0.5) for i in pool.items])
    (d / "c3.json").write_text(c3.model_dump_json(), encoding="utf-8")
    (d / "build.json").write_text(json.dumps(fl.BuildReport(items=[fl.BuildItem("00000001", "가상", "000001", 1,
                                                                                 "READY")]).to_dict()), encoding="utf-8")
    shutil.copy(ROOT / "tests" / "fixtures" / "c5_sample.json", d / "c5.json")

    flow = types.SimpleNamespace(settings=settings, app=types.SimpleNamespace(registry=None))
    state = load_state(flow, d)
    assert state.c1.request_id == c1.request_id and state.anchor.corp_code == c1.company_doc.corp_code
    assert len(state.c3.assignments) == len(pool.items) and state.pool_path.endswith("ripple_pool.json")
    assert state.build.items[0].status == "READY"
    assert state.c5 is not None and state.c5.insights
