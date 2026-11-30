"""사용 흐름 [1] → [2] → [3] → [4] 연결.

1. 사용자가 기업과 분야를 입력한다.
   - 뉴스 agent가 C1(최근 뉴스 요약 + 분석 프롬프트 + 사업보고서 I·II)을 만든다.
   - 그동안 기준 기업 공시 수집·임베딩을 별도 스레드에서 진행한다 (이미 임베딩된 기업이면 건너뜀).
   - 사용자가 프롬프트를 고쳐 확정한다 (C1.finalize).
2. 확정 C1 + 기준 기업 사업보고서(DART) 발췌로 1·2·3차 분류(C3)를 만든다.
   - 기준 기업의 사전 풀(C2)이 없으면 LLM으로 만들고 저장한다 (pool_builder).
3. C3에서 기업 항목을 모아 Korea Stock MCP로 공시를 찾아 수집하고 임베딩한다.
   - 이미 임베딩이 끝난 기업은 건너뛴다. 임베딩은 마지막에 한 번만 돈다.
4. 인사이트 RAG: C1 + C3 + 풀로 검색어를 만들어 공시를 검색하고(search.json),
   회사별로 근거·설명·가설을 만든 뒤 인용을 원문과 대조해 C5로 묶는다 (c5.json, c5_meta.json).

각 단계 결과는 data/runs/flow/{request_id}/ 에 JSON으로 남긴다
(c1.json, c3.json, build.json, search.json, c5.json, c5_meta.json).
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from scripts.run_ripple_classification import C3, Pool, classify
from src.contracts import C0Input, C1Bundle

log = logging.getLogger(__name__)
Progress = Callable[[str], None]


@dataclass
class CompanyRef:
    corp_code: str
    corp_name: str
    stock_code: str


class CompanyNotFound(ValueError):
    pass


def resolve_company(registry, text: str) -> CompanyRef:
    """기업명 또는 6자리 종목코드 → 상장사."""
    text = (text or "").strip()
    if re.fullmatch(r"\d{6}", text):
        corp = registry.get_by_stock_code(text)
        if corp is None:
            raise CompanyNotFound(f"종목코드 {text}를 기업 사전에서 찾지 못했습니다.")
    else:
        corp, why = registry.resolve_name(text, listed_only=True)
        if corp is None:
            raise CompanyNotFound(f"'{text}'를 상장사로 특정하지 못했습니다 ({why}). 정확한 회사명이나 종목코드를 입력하세요.")
    return CompanyRef(corp.corp_code, corp.corp_name, corp.stock_code)


# ---------------------------------------------------------------------------
# 데이터 구축 (수집 → 임베딩), 이미 있으면 건너뜀
# ---------------------------------------------------------------------------
def company_is_ready(storage, corp_code: str) -> bool:
    """수집·임베딩이 끝난 기업: 기업 상태 READY이고 임베딩이 끝난(READY) 사업보고서가 있다."""
    c = storage.get_company(corp_code)
    if not c or c["ingestion_status"] != "READY":
        return False
    row = storage.one("SELECT COUNT(*) n FROM documents WHERE corp_code=? AND document_type='사업보고서' "
                      "AND ingestion_status='READY'", (corp_code,))
    return bool(row and row["n"])


@dataclass
class BuildItem:
    corp_code: str
    corp_name: str
    stock_code: str
    tier: int | None
    status: str = "PENDING"     # SKIPPED_READY | SKIPPED_EXCLUDED | INGESTED | READY | FAILED
    detail: str = ""


@dataclass
class BuildReport:
    items: list[BuildItem] = field(default_factory=list)
    embedding: dict = field(default_factory=dict)
    dart_source: str = ""
    dart_fallback_reason: str = ""
    mcp_calls: int = 0

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in self.items:
            out[i.status] = out.get(i.status, 0) + 1
        return out

    def to_dict(self) -> dict:
        return {"items": [dataclasses.asdict(i) for i in self.items], "counts": self.counts(),
                "embedding": self.embedding, "dart_source": self.dart_source,
                "dart_fallback_reason": self.dart_fallback_reason, "mcp_calls": self.mcp_calls}


def build_company_data(app, targets: list[BuildItem], progress: Progress = log.info, *, anchor_code: str = "",
                       use_mcp: bool = True, mcp_client=None, embed: bool = True) -> BuildReport:
    """targets 기업의 공시를 수집하고 마지막에 한 번 임베딩한다. 이미 임베딩된 기업은 건너뛴다."""
    from src.pipeline import collect_company, embed_and_index, make_collector

    report = BuildReport(items=targets)
    todo = []
    for t in targets:
        c = app.storage.get_company(t.corp_code)
        if c and c["ingestion_status"] == "EXCLUDED":
            t.status, t.detail = "SKIPPED_EXCLUDED", "수동 제외된 기업"
        elif company_is_ready(app.storage, t.corp_code):
            t.status, t.detail = "SKIPPED_READY", "이미 임베딩됨"
        else:
            todo.append(t)
    progress(f"데이터 구축 대상 {len(targets)}개 중 이미 임베딩된 기업 "
             f"{sum(1 for t in targets if t.status == 'SKIPPED_READY')}개는 건너뛰고 {len(todo)}개를 수집합니다.")

    dart_client = None
    if todo:
        if use_mcp:
            from src.ingestion.mcp_dart import MCPDartClient
            dart_client = mcp_client or MCPDartClient(app.settings, app.dart)
            dart_client.start()
            report.dart_source, report.dart_fallback_reason = dart_client.source, dart_client.fallback_reason
            progress("공시 목록 조회: " + ("Korea Stock MCP" if dart_client.source == "mcp"
                                         else f"OpenDART 직접 (MCP 사용 불가: {dart_client.fallback_reason})"))
        else:
            dart_client, report.dart_source = app.dart, "direct"
        work = dataclasses.replace(app, collector=make_collector(app.settings, app.storage, dart_client, app.llm))
        try:
            for i, t in enumerate(todo, 1):
                progress(f"[{i}/{len(todo)}] {t.corp_name} ({t.stock_code}) 공시 수집")
                try:
                    res = collect_company(work, t.corp_code, t.corp_name, t.stock_code, progress=progress,
                                          discovery_hop=t.tier, discovered_from=anchor_code or None,
                                          discovery_reason=t.detail or "ripple 분류")
                    ok = res["ingested"] or res["skipped_existing"]
                    t.status = "INGESTED" if ok else "FAILED"
                    t.detail = "" if ok else json.dumps(res.get("failed", []), ensure_ascii=False)[:300]
                except Exception as exc:
                    log.exception("수집 실패 %s", t.corp_name)
                    t.status, t.detail = "FAILED", f"{type(exc).__name__}: {exc}"[:300]
        finally:
            if use_mcp and mcp_client is None and hasattr(dart_client, "close"):
                report.mcp_calls = dart_client.calls.get("mcp", 0)
                dart_client.close()
            elif hasattr(dart_client, "calls"):
                report.mcp_calls = dart_client.calls.get("mcp", 0)

    if embed and any(t.status == "INGESTED" for t in targets):
        progress("임베딩 및 FAISS 인덱스 갱신 (바뀌지 않은 Chunk는 기존 벡터 재사용)")
        report.embedding = {k: v for k, v in embed_and_index(app, progress).items() if k != "failed_chunk_ids"}
        for t in targets:
            if t.status == "INGESTED":
                t.status = "READY" if company_is_ready(app.storage, t.corp_code) else "FAILED"
                if t.status == "FAILED" and not t.detail:
                    t.detail = "임베딩된 사업보고서 없음"
    return report


def targets_from_c3(c3: C3, pool: Pool, anchor_code: str) -> list[BuildItem]:
    """C3의 기업 항목(차수 순) + 분야·카테고리 항목의 대표 기업. 기준 기업과 중복은 뺀다."""
    by_id = {i.item_id: i for i in pool.items}
    tier_of = {a.item_id: a.tier for a in c3.assignments}
    out: dict[str, BuildItem] = {}

    def add(item_id: str, tier: int, why: str) -> None:
        it = by_id.get(item_id)
        if not it or it.item_type != "company" or not it.corp_code or it.corp_code == anchor_code:
            return
        cur = out.get(it.corp_code)
        if cur is None or (tier or 9) < (cur.tier or 9):
            out[it.corp_code] = BuildItem(it.corp_code, it.name, it.stock_code or "", tier, detail=why)

    for a in sorted(c3.assignments, key=lambda x: x.tier):
        it = by_id.get(a.item_id)
        if it is None:
            continue
        if it.item_type == "company":
            add(it.item_id, a.tier, f"{a.tier}차 기업: {it.relation}"[:200])
        else:
            for rep in it.rep_companies or []:
                add(rep, tier_of.get(rep, a.tier), f"{a.tier}차 {it.name} 대표 기업"[:200])
    return sorted(out.values(), key=lambda b: (b.tier or 9, b.corp_name))


# ---------------------------------------------------------------------------
# 흐름
# ---------------------------------------------------------------------------
@dataclass
class FlowState:
    request_id: str
    anchor: CompanyRef
    field: str
    c1: C1Bundle | None = None
    c3: C3 | None = None
    pool_path: str = ""
    pool_created: bool = False
    pool_dropped: list[str] = field(default_factory=list)
    anchor_build: BuildReport | None = None
    build: BuildReport | None = None
    search: dict | None = None
    c5: object | None = None      # src.insight.c5.C5
    c5_meta: dict | None = None


class RippleFlow:
    def __init__(self, app, llm=None, news_agent=None, use_mcp: bool = True):
        """app: build_app(settings) 결과. news_agent가 없으면 실제 네이버·DART 클라이언트로 만든다."""
        self.app = app
        if llm is None:
            # 리서치 실행의 LLM 예산과 섞이지 않도록 흐름 전용 클라이언트를 쓴다
            from src.llm import OpenAILLM
            llm = OpenAILLM(app.settings.openai_api_key, app.settings.llm_model)
        self.llm = llm
        self._agent = news_agent
        self.use_mcp = use_mcp
        self._anchor_thread: threading.Thread | None = None
        self._anchor_error: BaseException | None = None

    @property
    def settings(self):
        return self.app.settings

    def flow_dir(self, request_id: str) -> Path:
        return self.settings.runs_dir / "flow" / request_id

    def _save(self, request_id: str, name: str, payload: str) -> Path:
        d = self.flow_dir(request_id)
        d.mkdir(parents=True, exist_ok=True)
        p = d / name
        p.write_text(payload, encoding="utf-8")
        return p

    @property
    def agent(self):
        if self._agent is None:
            from src.news_agent.agent import build_agent
            self._agent, _ = build_agent(self.settings, llm=self.llm)
        return self._agent

    # ---- 1단계 ----
    def start_anchor_build(self, state: FlowState, progress: Progress = log.info) -> threading.Thread | None:
        """기준 기업 수집·임베딩을 백그라운드로 시작한다. 이미 임베딩돼 있으면 시작하지 않는다."""
        a = state.anchor
        if company_is_ready(self.app.storage, a.corp_code):
            state.anchor_build = BuildReport(items=[BuildItem(a.corp_code, a.corp_name, a.stock_code, 0,
                                                              "SKIPPED_READY", "이미 임베딩됨")])
            progress(f"{a.corp_name}은 이미 임베딩돼 있어 공시 수집을 건너뜁니다.")
            return None

        def run():
            from src.pipeline import build_app
            try:
                # SQLite 연결은 스레드마다 따로 쓴다
                app = build_app(self.settings)
                state.anchor_build = build_company_data(
                    app, [BuildItem(a.corp_code, a.corp_name, a.stock_code, 0, detail="기준 기업")],
                    lambda m: log.info("[기준 기업] %s", m), anchor_code="", use_mcp=self.use_mcp)
            except BaseException as exc:   # noqa: BLE001 - 스레드 밖으로 전달
                log.exception("기준 기업 임베딩 실패")
                self._anchor_error = exc

        progress(f"{a.corp_name} 공시 수집·임베딩을 뒤에서 시작합니다.")
        self._anchor_thread = threading.Thread(target=run, name="anchor-build", daemon=True)
        self._anchor_thread.start()
        return self._anchor_thread

    def wait_anchor_build(self, timeout: float | None = None) -> BuildReport | None:
        if self._anchor_thread is not None:
            self._anchor_thread.join(timeout)
        if self._anchor_error is not None:
            raise RuntimeError(f"기준 기업 임베딩 실패: {self._anchor_error}") from self._anchor_error
        return None

    def stage1(self, company_text: str, field_name: str, progress: Progress = log.info,
               request_id: str | None = None, build_anchor: bool = True) -> FlowState:
        anchor = resolve_company(self.app.registry, company_text)
        c0 = C0Input(company=anchor.corp_name, stock_code=anchor.stock_code, field=field_name,
                     **({"request_id": request_id} if request_id else {}))
        state = FlowState(c0.request_id, anchor, c0.field)
        if build_anchor:
            self.start_anchor_build(state, progress)
        state.c1 = self.agent.run(c0, progress=progress)
        self._save(state.request_id, "c1_draft.json", state.c1.model_dump_json(indent=2))
        return state

    def confirm_prompt(self, state: FlowState, edited_prompt: str | None) -> C1Bundle:
        state.c1 = state.c1.finalize(edited_prompt)
        self._save(state.request_id, "c1.json", state.c1.model_dump_json(indent=2))
        return state.c1

    # ---- 2단계 ----
    def stage2(self, state: FlowState, progress: Progress = log.info, rebuild_pool: bool = False) -> C3:
        from src.ripple.pool_builder import get_or_build_pool

        if state.c1 is None:
            raise ValueError("C1이 없습니다. 1단계를 먼저 실행하세요.")
        progress("1·2·3차 후보 풀 확인")
        pool, path, created, dropped = get_or_build_pool(self.settings, state.c1, state.anchor.corp_code,
                                                         self.llm, self.app.registry, rebuild=rebuild_pool)
        state.pool_path, state.pool_created, state.pool_dropped = str(path), created, dropped
        progress(("LLM으로 후보 풀을 새로 만들었습니다" if created else "기존 후보 풀을 사용합니다")
                 + f": {path.name} ({len(pool.items)}개)")
        progress("확정 프롬프트와 사업보고서 발췌로 차수를 배정하는 중")
        state.c3 = classify(state.c1, pool, self.llm)
        self._save(state.request_id, "c3.json", state.c3.model_dump_json(indent=2))
        return state.c3

    def pool(self, state: FlowState) -> Pool:
        from src.ripple.pool_builder import load_pool
        return load_pool(Path(state.pool_path))

    # ---- 3단계 ----
    def stage3(self, state: FlowState, progress: Progress = log.info, max_companies: int | None = None) -> BuildReport:
        if state.c3 is None:
            raise ValueError("C3가 없습니다. 2단계를 먼저 실행하세요.")
        if self._anchor_thread is not None and self._anchor_thread.is_alive():
            progress("기준 기업 임베딩이 끝나기를 기다리는 중")
        self.wait_anchor_build()
        targets = targets_from_c3(state.c3, self.pool(state), state.anchor.corp_code)
        if max_companies:
            targets = targets[:max_companies]
        state.build = build_company_data(self.app, targets, progress, anchor_code=state.anchor.corp_code,
                                         use_mcp=self.use_mcp)
        self._save(state.request_id, "build.json", json.dumps(
            {"request_id": state.request_id, "anchor": dataclasses.asdict(state.anchor), "field": state.field,
             "finished_at": dt.datetime.now().isoformat(timespec="seconds"),
             "anchor_build": state.anchor_build.to_dict() if state.anchor_build else None,
             **state.build.to_dict()}, ensure_ascii=False, indent=2))
        return state.build

    # ---- 4단계 ----
    def stage4(self, state: FlowState, progress: Progress = log.info, *, query_llm=None, hypothesis_llm=None):
        """C1 + C3 + 풀 → 검색 → 회사별 가설 → C5. LLM은 단계마다 새 클라이언트를 써서 사용량을 따로 남긴다."""
        import time

        from scripts import run_insight_hypotheses, run_insight_search
        from src.llm import OpenAILLM

        if state.c1 is None or state.c3 is None:
            raise ValueError("C1·C3가 없습니다. 1·2단계를 먼저 실행하세요.")
        self.wait_anchor_build()   # 3단계를 건너뛴 경우에도 기준 기업 벡터가 들어간 뒤 검색한다
        if query_llm is None:
            query_llm = OpenAILLM(self.settings.openai_api_key, self.settings.llm_model)
        if hypothesis_llm is None:
            hypothesis_llm = run_insight_hypotheses.make_llm(self.settings)

        progress("검색어 생성과 공시 검색")
        start = time.perf_counter()
        state.search = run_insight_search.search(self.app, state.c1, state.c3, self.pool(state), query_llm)
        search_seconds = time.perf_counter() - start
        self._save(state.request_id, "search.json", json.dumps(state.search, ensure_ascii=False, indent=2) + "\n")

        progress("회사별 근거·설명·가설 생성 (동시 호출)과 인용 확인")
        state.c5, state.c5_meta = run_insight_hypotheses.generate(state.c1, state.search, hypothesis_llm)
        state.c5_meta["seconds"]["stage4_total"] = round(search_seconds + state.c5_meta["seconds"]["hypothesis_llm"], 2)
        d = self.flow_dir(state.request_id)
        run_insight_hypotheses.save(state.c5, state.c5_meta, d / "c5.json", d / "c5_meta.json")
        return state.c5
