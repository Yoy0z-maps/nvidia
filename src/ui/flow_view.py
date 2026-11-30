"""사용 흐름 화면: 기업·분야 입력 → [1] 뉴스·공시 프롬프트 → [2] 1·2·3차 분류 → [3] 데이터 구축 → [4] 가설 인사이트.

[1]의 뉴스·사업보고서 표시는 src/ui/news_prompt_view.py의 화면 조각을 그대로 쓴다.
기준 기업 임베딩은 [1]과 동시에 뒤에서 돌고, [3]을 시작하기 전에 끝나기를 기다린다.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.ui.news_prompt_view import STATUS_TEXT, _news_section, _report_section, _status_section
from src.ui.research_view import CSS, SOURCE_CSS, badge

FLOW_KEY = "flow_obj"
STATE_KEY = "flow_state"
PROMPT_KEY = "flow_prompt_edit"
TIER_LABEL = {1: "1차", 2: "2차", 3: "3차"}
IMPACT_LABEL = {"positive": "긍정", "negative": "부정", "mixed": "혼재", "unclear": "불명확"}
TYPE_LABEL = {"company": "기업", "field": "분야", "category": "카테고리"}
BUILD_LABEL = {"SKIPPED_READY": "건너뜀 (이미 임베딩)", "SKIPPED_EXCLUDED": "건너뜀 (수동 제외)",
               "READY": "임베딩 완료", "INGESTED": "수집됨", "FAILED": "실패", "PENDING": "대기"}


def _flow(get_app, settings):
    if FLOW_KEY not in st.session_state:
        from src.ripple.flow import RippleFlow
        st.session_state[FLOW_KEY] = RippleFlow(get_app(settings.seed_stock_code))
    return st.session_state[FLOW_KEY]


def _missing_keys(settings) -> list[str]:
    return [k for k, v in (("OPENAI_API_KEY", settings.openai_api_key), ("DART_API_KEY", settings.dart_api_key),
                           ("NAVER_CLIENT_ID", settings.naver_client_id),
                           ("NAVER_CLIENT_SECRET", settings.naver_client_secret)) if not v]


def _input(settings, get_app) -> None:
    missing = _missing_keys(settings)
    with st.form("flow_input", border=True):
        cols = st.columns([1.2, 1.6, 1], vertical_alignment="bottom")
        company = cols[0].text_input("기업", value=settings.seed_company, help="회사명 또는 6자리 종목코드")
        field = cols[1].text_input("분야", placeholder="예: HBM, DRAM, 2차전지 양극재", max_chars=30)
        go = cols[2].form_submit_button("1. 뉴스·공시 불러오기", type="primary", width="stretch",
                                        icon=":material/search:", disabled=bool(missing))
    if missing:
        st.error(f".env에 다음 키가 없어 실행할 수 없습니다: {', '.join(missing)}")
    if not go:
        return
    if not company.strip() or not field.strip():
        st.warning("기업과 분야를 모두 입력하세요.")
        return
    flow = _flow(get_app, settings)
    from src.ripple.flow import CompanyNotFound
    with st.status(f"{company} · {field} 분석 준비 중", expanded=True) as box:
        try:
            state = flow.stage1(company.strip(), field.strip(), progress=box.write)
        except CompanyNotFound as exc:
            box.update(label="기업을 찾지 못했습니다", state="error")
            st.error(str(exc))
            return
        box.update(label=f"완료: {STATUS_TEXT[state.c1.status]} · 뉴스 {len(state.c1.news)}건",
                   state="complete", expanded=False)
    st.session_state[STATE_KEY] = state
    st.session_state[PROMPT_KEY] = state.c1.prompt_final


def _anchor_status(flow, state) -> None:
    th = getattr(flow, "_anchor_thread", None)
    a = state.anchor
    if th is not None and th.is_alive():
        cols = st.columns([4, 1], vertical_alignment="center")
        cols[0].info(f"{a.corp_name} 공시 수집·임베딩 진행 중 (뒤에서 실행). 3단계 시작 전에 끝나기를 기다립니다.",
                     icon=":material/hourglass_top:")
        cols[1].button("상태 새로고침", key="flow_refresh", width="stretch")
    elif getattr(flow, "_anchor_error", None):
        st.error(f"{a.corp_name} 임베딩 실패: {flow._anchor_error}")
    elif state.anchor_build:
        it = state.anchor_build.items[0]
        st.success(f"{a.corp_name}: {BUILD_LABEL.get(it.status, it.status)}", icon=":material/check_circle:")


def _prompt_and_classify(flow, state) -> None:
    c1 = state.c1
    st.subheader("분석 프롬프트", divider="gray")
    if not c1.prompt_draft:
        st.caption("뉴스 요약이 없어 프롬프트를 만들지 못했습니다. 분야를 바꾸거나 다시 시도하세요.")
        return
    st.caption("필요하면 고친 뒤 '2. 1·2·3차 분류'를 누르세요. 확정 프롬프트와 사업보고서 발췌로 차수를 배정합니다.")
    text = st.text_area("프롬프트", key=PROMPT_KEY, height=320, label_visibility="collapsed")
    cols = st.columns([1, 1, 2], vertical_alignment="center")
    rebuild = cols[1].toggle("후보 풀 새로 만들기", value=False,
                             help="기준 기업의 1·2·3차 후보 풀을 LLM으로 다시 만듭니다. 끄면 저장된 풀을 재사용합니다.")
    if cols[0].button("2. 1·2·3차 분류", type="primary", icon=":material/account_tree:", width="stretch",
                      disabled=not text.strip(), key="flow_classify"):
        flow.confirm_prompt(state, text)
        with st.status("1·2·3차 분류 중", expanded=True) as box:
            try:
                flow.stage2(state, progress=box.write, rebuild_pool=rebuild)
            except Exception as exc:
                box.update(label="분류 실패", state="error")
                st.error(f"{type(exc).__name__}: {exc}")
                return
            box.update(label=f"분류 완료: {state.c3.status} · {len(state.c3.assignments)}개", state="complete",
                       expanded=False)
    cols[2].caption("수정됨" if text.strip() != c1.prompt_draft.strip() else "수정 없음")


def _classification(state) -> None:
    c3 = state.c3
    if c3 is None:
        return
    st.subheader("1·2·3차 분류", divider="gray")
    if c3.errors:
        st.warning("\n".join(f"- {e}" for e in c3.errors))
    pool_note = "새로 만든 후보 풀" if state.pool_created else "저장된 후보 풀"
    st.caption(f"{pool_note}: `{state.pool_path}` · 풀 버전 {c3.pool_version}")
    if state.pool_dropped:
        with st.expander(f"후보 풀에서 뺀 후보 {len(state.pool_dropped)}개 (상장사로 확인되지 않음 등)"):
            st.caption("\n".join(f"- {d}" for d in state.pool_dropped[:60]))
    counts = {t: sum(1 for a in c3.assignments if a.tier == t) for t in (1, 2, 3)}
    for col, t in zip(st.columns(3), (1, 2, 3)):
        col.metric(f"{TIER_LABEL[t]}", f"{counts[t]}개")
    df = pd.DataFrame([{"차수": TIER_LABEL[a.tier], "구분": TYPE_LABEL[a.item_type], "항목": a.name,
                        "영향": IMPACT_LABEL[a.impact], "확신도": a.confidence, "이유": a.reason}
                       for a in sorted(c3.assignments, key=lambda x: (x.tier, -x.confidence))])
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"확신도": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                                "이유": st.column_config.TextColumn(width="large")})


def _build(flow, state) -> None:
    if state.c3 is None:
        return
    from src.ripple.flow import targets_from_c3
    targets = targets_from_c3(state.c3, flow.pool(state), state.anchor.corp_code)
    st.subheader("데이터 구축", divider="gray")
    from src.ripple.flow import company_is_ready
    ready = sum(1 for t in targets if company_is_ready(flow.app.storage, t.corp_code))
    st.caption(f"분류 결과의 기업 {len(targets)}개 (분야·카테고리의 대표 기업 포함) · 이미 임베딩된 기업 {ready}개는 건너뜁니다. "
               "공시 목록은 Korea Stock MCP로 조회하고, 원문 XML을 받아 섹션별로 나눠 임베딩합니다.")
    if st.button(f"3. 데이터 구축 ({len(targets) - ready}개 수집)", type="primary", icon=":material/database:",
                 key="flow_build", disabled=not targets):
        with st.status("공시 수집·임베딩 중", expanded=True) as box:
            try:
                flow.stage3(state, progress=box.write)
            except Exception as exc:
                box.update(label="데이터 구축 실패", state="error")
                st.error(f"{type(exc).__name__}: {exc}")
                return
            c = state.build.counts()
            box.update(label="데이터 구축 완료: " + ", ".join(f"{BUILD_LABEL.get(k, k)} {v}" for k, v in c.items()),
                       state="complete", expanded=False)
    if state.build:
        b = state.build
        if b.dart_source == "direct" and b.dart_fallback_reason:
            st.warning(f"MCP를 쓸 수 없어 OpenDART를 직접 호출했습니다: {b.dart_fallback_reason}")
        df = pd.DataFrame([{"차수": TIER_LABEL.get(i.tier, "-"), "기업": i.corp_name, "종목코드": i.stock_code,
                            "상태": BUILD_LABEL.get(i.status, i.status), "비고": i.detail} for i in b.items])
        st.dataframe(df, hide_index=True, width="stretch")
        if b.embedding:
            e = b.embedding
            st.caption(f"임베딩: 신규 {e.get('embedded', 0)} · 재사용 {e.get('reused_same_text', 0) + e.get('reused_cache', 0)}"
                       f" · 추정 비용 ${e.get('estimated_cost_usd', 0)} · 인덱스 {e.get('index_total', '-')}개 · "
                       f"MCP 호출 {b.mcp_calls}회")


# ---------------------------------------------------------------------------
# [4] 가설 인사이트 (C5)
# ---------------------------------------------------------------------------
EVIDENCE_LABEL = {  # C5 1.2 화면 표시 규칙
    "verified": ("원문 인용 있음", "#065f46", "#d1fae5"),
    "recovered": ("복원 인용 있음", "#92400e", "#fef3c7"),
    "none": ("근거 없음", "#6b7280", "#f3f4f6"),
}
TIER_COLOR = {1: ("#1e40af", "#dbeafe"), 2: ("#0f766e", "#ccfbf1"), 3: ("#6b21a8", "#f3e8ff")}


def _evidence_kind(ins) -> str:
    if ins.evidence_status == "verified":
        return "verified"
    return "recovered" if ins.evidence else "none"


def _evidence_html(ev) -> str:
    e = html.escape
    # 원문 그대로인 인용은 따로 표시하지 않고, 복원한 인용만 표시한다
    match = "" if ev.match == "exact" else badge("복원한 인용", "#92400e", "#fef3c7")
    return (f"<div class='mr-src'><div class='mr-src-h'>{e(ev.company)} · {e(ev.report)} · {e(ev.date)} "
            f"<a href='{e(ev.source_url)}' target='_blank'>DART 원문 ↗</a> {match}</div>"
            f"<div class='mr-src-sec'>📄 {e(ev.section or '(본문)')}</div>"
            f"<blockquote>{e(ev.quote)}</blockquote></div>")


def _insight_card(ins, names: dict[str, str]) -> None:
    kind = _evidence_kind(ins)
    lab, fg, bg = EVIDENCE_LABEL[kind]
    tfg, tbg = TIER_COLOR.get(ins.tier, ("#374151", "#e5e7eb"))
    items = [names.get(i, i) for i in ins.item_ids]
    with st.container(border=True, key=f"mrcard_c5_{ins.insight_id}"):
        st.markdown(f"<div class='mr-tags'>{badge(f'{ins.tier}차', tfg, tbg)}{badge(lab, fg, bg)}"
                    + "".join(f"<span class='mr-chip'>{html.escape(n)}</span>" for n in items) + "</div>",
                    unsafe_allow_html=True)
        if kind == "none":
            st.caption("근거로 쓸 공시를 찾지 못해 가설을 만들지 않았습니다.")
            return
        st.markdown(f"**{ins.hypothesis}**")
        st.markdown(f"<div style='font-size:13.5px;line-height:1.55;opacity:.85'>{html.escape(ins.background)}</div>",
                    unsafe_allow_html=True)
        with st.expander(f"근거 보기 (공시 원문 {len(ins.evidence)}건)"):
            st.markdown("".join(_evidence_html(ev) for ev in ins.evidence), unsafe_allow_html=True)


def _insight_grid(state) -> None:
    c5 = state.c5
    names = {a.item_id: a.name for a in state.c3.assignments}
    order = sorted(c5.insights, key=lambda i: (_evidence_kind(i) == "none", i.tier, i.insight_id))
    for start in range(0, len(order), 2):
        for col, ins in zip(st.columns(2), order[start:start + 2]):
            with col:
                _insight_card(ins, names)


def _insights(flow, state) -> None:
    if state.c3 is None:
        return
    st.subheader("인사이트 도출", divider="gray")
    st.caption("분류 결과와 확정 프롬프트로 검색어를 만들어 임베딩된 공시를 검색하고, 회사별로 근거·설명·가설을 만듭니다. "
               "인용문은 원문과 대조해 '원문 인용 있음 / 복원 인용 있음 / 근거 없음'으로 표시합니다.")
    if not hasattr(flow, "stage4"):
        st.info("이 버전의 흐름에는 4단계가 없습니다.")
        return
    th = getattr(flow, "_anchor_thread", None)
    if th is not None and th.is_alive():
        st.caption("기준 기업 임베딩이 끝나야 검색할 수 있어, 시작하면 끝날 때까지 기다립니다.")
    if state.build is None:
        st.caption("3단계(데이터 구축)를 건너뛰면 이미 임베딩된 기업의 공시만 검색합니다.")
    if st.button("4. 인사이트 도출", type="primary", icon=":material/lightbulb:", key="flow_insight"):
        with st.status("검색과 가설 생성 중", expanded=True) as box:
            try:
                flow.stage4(state, progress=box.write)
            except Exception as exc:
                box.update(label="인사이트 도출 실패", state="error")
                st.error(f"{type(exc).__name__}: {exc}")
                return
            box.update(label=f"완료: {state.c5.status} · 가설 {len(state.c5.insights)}개", state="complete",
                       expanded=False)
    c5 = getattr(state, "c5", None)
    if c5 is None:
        return
    st.markdown(SOURCE_CSS, unsafe_allow_html=True)
    if c5.errors:
        with st.expander(f"인사이트 단계 경고 {len(c5.errors)}건", icon=":material/info:",
                         expanded=c5.status == "error"):
            for e in c5.errors:
                st.caption(e)
    from src.ui.flow_result import render_final
    pool = None
    try:
        pool = flow.pool(state) if state.pool_path else None
    except Exception:
        pool = None
    render_final(state, pool, lambda: _insight_grid(state))


# ---------------------------------------------------------------------------
# 저장된 실행 불러오기 (data/runs/flow/{request_id}/)
# ---------------------------------------------------------------------------
def _saved_runs(settings) -> list[Path]:
    d = settings.runs_dir / "flow"
    if not d.exists():
        return []
    runs = [p for p in d.iterdir() if p.is_dir() and (p / "c1.json").exists()]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


def _run_label(p: Path) -> str:
    try:
        c1 = json.loads((p / "c1.json").read_text(encoding="utf-8"))
        stages = [n for n, f in (("분류", "c3.json"), ("구축", "build.json"), ("인사이트", "c5.json")) if (p / f).exists()]
        return f"{c1.get('company', '')} · {c1.get('field', '')} · {' → '.join(['프롬프트', *stages])} · {p.name[:8]}"
    except Exception:
        return p.name


def load_state(flow, run_dir: Path):
    """저장된 단계 파일로 FlowState를 다시 만든다 (API 호출 없음)."""
    from scripts.run_ripple_classification import C3
    from src.contracts import C1Bundle
    from src.ripple.flow import BuildItem, BuildReport, CompanyRef, FlowState, resolve_company
    from src.ripple.pool_builder import find_pool

    c1 = C1Bundle.model_validate_json((run_dir / "c1.json").read_text(encoding="utf-8"))
    doc = c1.company_doc
    anchor = (CompanyRef(doc.corp_code, c1.company, doc.stock_code) if doc.corp_code
              else resolve_company(flow.app.registry, c1.company))
    state = FlowState(run_dir.name, anchor, c1.field, c1=c1)
    if (run_dir / "c3.json").exists():
        state.c3 = C3.model_validate_json((run_dir / "c3.json").read_text(encoding="utf-8"))
        found = find_pool(flow.settings, anchor.corp_code)
        if found:
            state.pool_path = str(found[1])
    if (run_dir / "build.json").exists():
        b = json.loads((run_dir / "build.json").read_text(encoding="utf-8"))
        state.build = BuildReport(items=[BuildItem(**i) for i in b.get("items", [])], embedding=b.get("embedding", {}),
                                  dart_source=b.get("dart_source", ""),
                                  dart_fallback_reason=b.get("dart_fallback_reason", ""),
                                  mcp_calls=b.get("mcp_calls", 0))
    if (run_dir / "search.json").exists():
        state.search = json.loads((run_dir / "search.json").read_text(encoding="utf-8"))
    if (run_dir / "c5.json").exists():
        from src.insight.c5 import C5
        state.c5 = C5.model_validate_json((run_dir / "c5.json").read_text(encoding="utf-8"))
        if (run_dir / "c5_meta.json").exists():
            state.c5_meta = json.loads((run_dir / "c5_meta.json").read_text(encoding="utf-8"))
    return state


def _load_saved(settings, get_app) -> None:
    runs = _saved_runs(settings)
    if not runs:
        return
    with st.expander("저장된 실행 불러오기 (API를 다시 부르지 않음)", icon=":material/history:"):
        cols = st.columns([4, 1], vertical_alignment="bottom")
        pick = cols[0].selectbox("저장된 실행", runs, format_func=_run_label, key="flow_saved_pick")
        if cols[1].button("불러오기", width="stretch", key="flow_load"):
            flow = _flow(get_app, settings)
            try:
                state = load_state(flow, pick)
            except Exception as exc:
                st.error(f"불러오지 못했습니다: {type(exc).__name__}: {exc}")
                return
            st.session_state[STATE_KEY] = state
            st.session_state[PROMPT_KEY] = state.c1.prompt_final


def render(settings, get_app) -> None:
    st.caption("기업과 분야를 입력하면 ① 최근 뉴스와 사업보고서로 분석 프롬프트를 만들고, ② 1·2·3차 파급 대상을 분류한 뒤, "
               "③ 분류된 기업의 공시를 수집·임베딩하고, ④ 사업보고서 원문을 근거로 가설 인사이트를 만듭니다. "
               "기준 기업 임베딩은 ①과 동시에 진행됩니다.")
    _input(settings, get_app)
    _load_saved(settings, get_app)
    state = st.session_state.get(STATE_KEY)
    if state is None or state.c1 is None:
        return
    flow = st.session_state[FLOW_KEY]
    c1 = state.c1
    st.markdown(f"**{c1.company} ({state.anchor.stock_code}) · {c1.field}** · 상태: {STATUS_TEXT[c1.status]} · "
                f"request_id `{state.request_id}`")
    _anchor_status(flow, state)
    _status_section(c1)
    _news_section(c1)
    _report_section(c1)
    _prompt_and_classify(flow, state)
    _classification(state)
    _build(flow, state)
    _insights(flow, state)
