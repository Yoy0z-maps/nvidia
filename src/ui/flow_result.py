"""Pipeline 최종 결과 화면: Research 탭과 같은 모양으로 [1]~[4] 결과를 한 번에 보여 준다.

요약 카드 → 분석 요약(뉴스 이슈) → 파급 경로 흐름(Sankey) → 항목별 영향 분석 표 → 가설 인사이트 카드.
데이터: C1(뉴스·프롬프트), C3(1·2·3차 분류), 풀(C2, 항목 종류·종목코드), C5(가설·근거).
"""
from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

from src.ui.research_view import CSS, _rgba, badge

TYPE_LABEL = {"company": "기업", "field": "분야", "category": "카테고리"}
TYPE_COLOR = {"company": "#2563eb", "field": "#7c3aed", "category": "#16a34a"}
IMPACT = {  # 라벨, 글자색, 배경색, 선 색
    "positive": ("긍정", "#065f46", "#d1fae5", "#16a34a"),
    "negative": ("부정", "#991b1b", "#fee2e2", "#dc2626"),
    "mixed": ("혼재", "#92400e", "#fef3c7", "#f59e0b"),
    "unclear": ("불명확", "#4b5563", "#f3f4f6", "#9ca3af"),
}
EVENT_COLOR, ANCHOR_COLOR, CHAIN_COLOR = "#dc2626", "#64748b", "#8b5cf6"   # 밝은·어두운 테마 모두에서 보이는 색
EVIDENCE_TEXT = {"verified": "원문 인용 있음", "recovered": "복원 인용 있음", "none": "근거 없음"}
EVIDENCE_COLORS = {"verified": ("#065f46", "#d1fae5"), "recovered": ("#92400e", "#fef3c7"), "none": ("#6b7280", "#f3f4f6")}


def _e(s) -> str:
    return html.escape(str(s if s is not None else ""))


def evidence_kind(ins) -> str:
    if ins.evidence_status == "verified":
        return "verified"
    return "recovered" if ins.evidence else "none"


def insight_by_item(c5) -> dict[str, list]:
    out: dict[str, list] = {}
    for ins in (c5.insights if c5 else []):
        for iid in ins.item_ids:
            out.setdefault(iid, []).append(ins)
    return out


# ---------------------------------------------------------------------------
def render_header(state, pool) -> None:
    c1, c3, c5 = state.c1, state.c3, state.c5
    counts = [sum(1 for a in c3.assignments if a.tier == t) for t in (1, 2, 3)]
    kinds = [evidence_kind(i) for i in c5.insights] if c5 else []
    n_hyp = sum(k != "none" for k in kinds)
    meta = state.c5_meta or {}
    secs = (meta.get("seconds") or {}).get("stage4_total")
    cards = [("기준 기업", f"{c1.company} {state.anchor.stock_code}"),
             ("분야", c1.field),
             ("분류 항목", f"{len(c3.assignments)}개 ({counts[0]}·{counts[1]}·{counts[2]})"),
             ("가설", f"{n_hyp}개 · 원문 인용 {kinds.count('verified')}" if c5 else "4단계 전"),
             ("뉴스 · 인사이트 시간", f"{len(c1.news)}건 · {secs}초" if secs is not None else f"{len(c1.news)}건")]
    st.markdown('<div class="mr-cards">' + "".join(
        f'<div class="mr-card"><div class="mr-card-k">{_e(k)}</div><div class="mr-card-v">{_e(v)}</div></div>'
        for k, v in cards) + "</div>", unsafe_allow_html=True)
    chips = "".join(f'<span class="mr-chip">핵심어 · {_e(k)}</span>' for k in c1.keywords)
    pos = sum(1 for a in c3.assignments if a.impact == "positive")
    neg = sum(1 for a in c3.assignments if a.impact == "negative")
    st.markdown(f"**{_e(c1.company)} · {_e(c1.field)}** — 긍정 {pos} · 부정 {neg} · "
                f"혼재·불명확 {len(c3.assignments) - pos - neg}<br>{chips}", unsafe_allow_html=True)


def render_summary(state) -> None:
    with st.container(border=True):
        st.markdown("##### 분석 요약 (최근 뉴스 이슈)")
        st.markdown(state.c1.issue_summary or "-")
        st.caption("ⓘ 차수·영향은 확정 프롬프트와 기준 기업 사업보고서로 LLM이 배정한 판단이고, 가설은 공시 원문 인용에 근거한 "
                   "추론입니다. 투자 권유가 아니며 종합 점수는 제공하지 않습니다.")


def _flow_legend(types: list[str], impacts: list[str]) -> str:
    def item(color: str, label: str, line: bool = False) -> str:
        sw = (f"<span style='display:inline-block;width:22px;height:6px;border-radius:3px;background:{color};opacity:.75;"
              f"margin-right:5px;vertical-align:1px'></span>" if line else
              f"<span style='display:inline-block;width:11px;height:11px;border-radius:50%;background:{color};"
              f"margin-right:5px;vertical-align:-1px'></span>")
        return f"<span style='margin-right:14px;white-space:nowrap'>{sw}{_e(label)}</span>"
    nodes = (item(EVENT_COLOR, "뉴스 이슈") + item(ANCHOR_COLOR, "기준 기업")
             + "".join(item(TYPE_COLOR[t], TYPE_LABEL[t]) for t in types))
    links = item(CHAIN_COLOR, "뉴스 이슈 → 기준 기업", True) + "".join(
        item(IMPACT[i][3], f"영향 {IMPACT[i][0]}", True) for i in IMPACT if i in impacts)
    return (f"<div style='font-size:12.5px;line-height:2;border:1px solid rgba(128,128,128,.2);border-radius:8px;"
            f"padding:6px 12px;margin-bottom:6px'><b style='margin-right:8px'>노드 색</b>{nodes}<br>"
            f"<b style='margin-right:8px'>선 색</b>{links}<br>"
            f"<span style='opacity:.65'>항목 위에 마우스를 올리면 배정 이유가, ★는 가설 카드가 있는 항목입니다.</span></div>")


def render_flow(state, pool) -> None:
    c3 = state.c3
    by_item = {i.item_id: i for i in pool.items} if pool else {}
    has_ins = insight_by_item(state.c5)
    only = st.toggle("가설이 있는 항목만 보기", value=False, key=f"flow_only_ins_{state.request_id}",
                     disabled=not has_ins)
    rows = [a for a in c3.assignments if not only or a.item_id in has_ins]
    if not rows:
        st.caption("표시할 항목이 없습니다.")
        return
    labels, colors, hover, cols = [], [], [], []
    # 열 위치: 이슈 → 기준 기업 → 1차 항목 → 2차 항목 → 3차 항목 (차수는 열 위치로만 보여 준다)
    col_x = [0.001, 0.13, 0.42, 0.71, 0.999]

    def node(label: str, color: str, tip: str = "", col: int = 0) -> int:
        labels.append(label)
        colors.append(color)
        hover.append(tip or label)
        cols.append(col)
        return len(labels) - 1

    src, dst, val, lcol, ltip = [], [], [], [], []

    def link(a: int, b: int, v: int, color: str, tip: str) -> None:
        src.append(a), dst.append(b), val.append(v), lcol.append(_rgba(color, .45)), ltip.append(tip)

    issue = node(f"이슈 · {state.c1.field}", EVENT_COLOR, "최근 뉴스 이슈 (분석 요약 참고)", 0)
    anchor = node(state.c1.company, ANCHOR_COLOR, "기준 기업", 1)
    link(issue, anchor, len(rows), CHAIN_COLOR, "뉴스 이슈 → 기준 기업")
    for t in (1, 2, 3):
        for a in sorted((a for a in rows if a.tier == t), key=lambda a: -a.confidence):
            it = by_item.get(a.item_id)
            itype = it.item_type if it else a.item_type
            star = " ★" if a.item_id in has_ins else ""
            code = f" {it.stock_code}" if it and it.stock_code else ""
            i = node(f"{a.name}{star}", TYPE_COLOR.get(itype, "#9ca3af"),
                     f"{a.name}{code} · {t}차 {TYPE_LABEL.get(itype, itype)}", t + 1)
            link(anchor, i, 1, IMPACT[a.impact][3],
                 f"{t}차 · 영향 {IMPACT[a.impact][0]} · 확신도 {a.confidence:.2f}<br>{_e(a.reason)[:160]}")

    # 같은 열 안에서는 위에서부터 차례로 놓는다 (확신도 높은 항목이 위)
    xs, ys = [], []
    members: dict[int, list[int]] = {}
    for i, c in enumerate(cols):
        members.setdefault(c, []).append(i)
    # 노드 높이는 들어오고 나가는 값 중 큰 쪽에 비례하므로, 크기만큼 자리를 나눠 위치를 잡는다
    size = [max(sum(v for s_, v in zip(src, val) if s_ == i), sum(v for d_, v in zip(dst, val) if d_ == i), 1)
            for i in range(len(labels))]
    pos = {}
    for idx in members.values():
        total, acc = sum(size[i] for i in idx), 0.0
        for i in idx:
            pos[i] = (acc + size[i] / 2) / total
            acc += size[i]
    for i, c in enumerate(cols):
        xs.append(col_x[c])
        ys.append(min(max(pos[i], 0.001), 0.999))
    tallest = max(sum(size[i] for i in v) for v in members.values())
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=labels, color=colors, pad=8, thickness=14, line=dict(width=0), x=xs, y=ys,
                  customdata=hover, hovertemplate="%{customdata}<extra></extra>"),
        link=dict(source=src, target=dst, value=val, color=lcol, customdata=ltip,
                  hovertemplate="%{customdata}<extra></extra>"),
    ))
    fig.update_layout(height=max(420, min(1400, 22 * tallest + 160)), margin=dict(l=10, r=10, t=34, b=10),
                      font=dict(size=12.5))
    for t in (1, 2, 3):   # 열 제목 (개수는 표시하지 않는다)
        if any(c == t + 1 for c in cols):
            fig.add_annotation(x=col_x[t + 1], y=1.0, xref="paper", yref="paper", yanchor="bottom", showarrow=False,
                               xanchor="right" if t == 3 else "center", text=f"<b>{t}차</b>", font=dict(size=13))
    st.markdown("##### 파급 경로 흐름")
    types = [t for t in TYPE_LABEL if any((by_item.get(a.item_id).item_type if by_item.get(a.item_id) else a.item_type) == t
                                          for a in rows)]
    st.markdown(_flow_legend(types, [a.impact for a in rows]), unsafe_allow_html=True)
    st.plotly_chart(fig, width="stretch", key=f"flow_sankey_{state.request_id}_{only}",
                    config={"displayModeBar": False})


def _row_cells(a, ins) -> tuple[str, str, str, str]:
    """(영향 배지, 이유, 확신도 막대, 가설 근거 배지)"""
    lab, fg, bg, _ = IMPACT[a.impact]
    kinds = [evidence_kind(i) for i in ins.get(a.item_id, [])]
    ev = ("verified" if "verified" in kinds else "recovered" if "recovered" in kinds else "none") if kinds else ""
    ev_html = badge(EVIDENCE_TEXT[ev], *EVIDENCE_COLORS[ev]) if ev else "<span style='opacity:.45'>-</span>"
    bar = (f"<div style='width:70px;height:6px;border-radius:3px;background:rgba(128,128,128,.18)'>"
           f"<div style='width:{a.confidence * 100:.0f}%;height:6px;border-radius:3px;background:#6366f1'></div></div>"
           f"<span style='font-size:11.5px;opacity:.7'>{a.confidence:.2f}</span>")
    return badge(lab, fg, bg), f"<td style='font-size:13px'>{_e(a.reason)}</td>", bar, ev_html


def _table(head: list[str], rows: list[str]) -> None:
    st.markdown('<table class="mr-table"><thead><tr>' + "".join(f"<th style='white-space:nowrap'>{h}</th>" for h in head)
                + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>", unsafe_allow_html=True)


def render_item_table(state, pool) -> None:
    """항목별 영향 분석을 기업 표와 분야·카테고리 표 두 개로 나눠 보여 준다."""
    by_item = {i.item_id: i for i in pool.items} if pool else {}
    ins = insight_by_item(state.c5)
    rows = sorted(state.c3.assignments, key=lambda a: (a.tier, -a.confidence))
    companies = [a for a in rows if a.item_type == "company"]
    themes = [a for a in rows if a.item_type != "company"]

    st.markdown(f"##### 기업별 영향 분석 ({len(companies)}개)")
    body = []
    for a in companies:
        it = by_item.get(a.item_id)
        impact, reason, bar, ev = _row_cells(a, ins)
        code = it.stock_code if it and it.stock_code else ""
        body.append(f"<tr><td><b>{_e(a.name)}</b><br><span style='opacity:.6;font-size:12px'>{_e(code)}</span></td>"
                    f"<td style='white-space:nowrap'>{a.tier}차</td><td style='white-space:nowrap'>{impact}</td>{reason}<td>{bar}</td><td>{ev}</td></tr>")
    if body:
        _table(["기업", "차수", "영향 방향", "배정 이유", "확신도", "가설 근거"], body)
    else:
        st.caption("분류된 기업이 없습니다.")

    st.markdown(f"##### 분야·카테고리별 영향 분석 ({len(themes)}개)")
    body = []
    for a in themes:
        it = by_item.get(a.item_id)
        impact, reason, bar, ev = _row_cells(a, ins)
        reps = ", ".join(by_item[r].name for r in (it.rep_companies or []) if r in by_item) if it else ""
        body.append(f"<tr><td><b>{_e(a.name)}</b></td><td style='white-space:nowrap'>{_e(TYPE_LABEL.get(a.item_type, a.item_type))}</td>"
                    f"<td style='font-size:13px'>{_e(reps) or '-'}</td>"
                    f"<td style='white-space:nowrap'>{a.tier}차</td><td style='white-space:nowrap'>{impact}</td>{reason}<td>{bar}</td><td>{ev}</td></tr>")
    if body:
        _table(["분야·카테고리", "구분", "대표 기업", "차수", "영향 방향", "배정 이유", "확신도", "가설 근거"], body)
    else:
        st.caption("분류된 분야·카테고리가 없습니다.")


def render_final(state, pool, insight_cards) -> None:
    """insight_cards: 가설 카드 격자를 그리는 함수 (flow_view의 카드 재사용)."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.subheader("최종 결과", divider="gray")
    render_header(state, pool)
    render_summary(state)
    render_flow(state, pool)
    render_item_table(state, pool)
    if state.c5 is not None:
        st.markdown("##### 가설 인사이트")
        insight_cards()
