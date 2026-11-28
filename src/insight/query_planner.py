"""[4] 1단계: 검색 대상 선정과 검색어 생성.

    C1(이슈) + C2(사전 풀) + C3(차수 배정)
      → select_targets(): 1차 전부, 2·3차는 confidence 상위 5개. 분야·카테고리는 대표 기업으로 바꾼다.
      → LLM: 항목별 검색어 1~2개. 빠진 항목은 1회 재요청, 그래도 없으면 사전 풀 키워드로 만든다
      → 회사명 제거
      → SearchPlan (targets는 3단계 가설 생성에서, requests는 2단계 어댑터에서 쓴다)
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict

# C2·C3 모델은 [2]가 정의한 것을 그대로 쓴다 (같은 계약을 두 곳에 적지 않는다)
from scripts.run_ripple_classification import C3, Assignment, Impact, ItemType, Pool, PoolItem, Tier
from src.contracts import C1Bundle, Status
from src.insight.search_adapter import SearchRequest
from src.llm import LLM, load_prompt

PURPOSE = "insight_queries"
TOP_PER_TIER: dict[int, int | None] = {1: None, 2: 5, 3: 5}  # None = 전부 (PRD [4] 1단계)
MAX_QUERIES = 2
LLM_ATTEMPTS = 2  # 첫 요청 + 빠진 항목 재요청 1회
RULE_C1_KEYWORDS = 3  # 규칙 검색어에 섞는 C1 핵심어 수


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchTarget(_Model):
    item_id: str
    name: str
    item_type: ItemType
    tier: Tier
    impact: Impact
    reason: str
    confidence: float
    corp_codes: list[str]  # 이 항목의 근거를 찾을 회사
    queries: list[str]


class SearchPlan(_Model):
    request_id: str
    status: Status
    errors: list[str]
    targets: list[SearchTarget]  # 1차 → 3차, 같은 차수는 confidence 높은 순

    @property
    def requests(self) -> list[SearchRequest]:
        """2단계 어댑터에 넣는 목록. 같은 회사의 같은 검색어는 한 번만 담는다."""
        pairs = dict.fromkeys((code, q) for t in self.targets for code in t.corp_codes for q in t.queries)
        return [SearchRequest(corp_code=code, query=q) for code, q in pairs]


class _ItemQueries(BaseModel):
    item_id: str
    queries: list[str]


class QueryDraft(BaseModel):
    """LLM 구조화 출력."""

    items: list[_ItemQueries]


# ---------------------------------------------------------------------------
# 검색 대상 선정
# ---------------------------------------------------------------------------
def select_targets(assignments: Iterable[Assignment]) -> list[Assignment]:
    rows = list(assignments)
    picked: list[Assignment] = []
    for tier, limit in TOP_PER_TIER.items():
        ranked = sorted((a for a in rows if a.tier == tier), key=lambda a: -a.confidence)  # 동점은 C3 순서 유지
        picked += ranked[:limit]
    return picked


def corp_codes_of(item: PoolItem, by_id: dict[str, PoolItem]) -> list[str]:
    """기업은 자신의 corp_code, 분야·카테고리는 대표 기업들의 corp_code (rep_companies는 항목 ID다)."""
    sources = [item] if item.item_type == "company" else [by_id.get(r) for r in item.rep_companies or []]
    return [s.corp_code for s in sources if s is not None and s.corp_code]


# ---------------------------------------------------------------------------
# 검색어
# ---------------------------------------------------------------------------
def company_names(pool: Pool) -> list[str]:
    names = {pool.anchor.name} | {i.name for i in pool.items if i.item_type == "company"}
    return sorted(names, key=len, reverse=True)  # 긴 이름부터 지워야 이름 일부만 남지 않는다


def clean_queries(queries: Iterable[str], names: list[str]) -> list[str]:
    """회사명·화살표를 지우고, 빈 것과 중복(단어 순서만 다른 것 포함)을 버린 뒤 최대 MAX_QUERIES개."""
    out: list[str] = []
    seen: set[frozenset[str]] = set()
    for query in queries:
        for name in names:
            query = re.sub(re.escape(name), " ", query, flags=re.IGNORECASE)
        query = " ".join(re.sub(r"→|->|[\"'“”‘’]", " ", query).split())
        # 검색기의 키워드 검색은 2글자 이상 단어만 센다
        words = frozenset(query.lower().split())
        if any(len(word) >= 2 for word in words) and words not in seen:
            seen.add(words)
            out.append(query)
    return out[:MAX_QUERIES]


def rule_query(item: PoolItem, c1_keywords: list[str]) -> str:
    head = [] if item.item_type == "company" else [item.name]
    words = " ".join(head + item.keywords + c1_keywords[:RULE_C1_KEYWORDS]).split()
    return " ".join(dict.fromkeys(words))  # 같은 단어는 한 번만


def draft_queries(llm: LLM, payload: dict, names: list[str]) -> tuple[dict[str, list[str]], str]:
    """LLM 검색어를 만든다. 빠진 항목만 한 번 더 요청한다. 반환: (item_id -> 검색어, 호출 오류)."""
    drafted: dict[str, list[str]] = {}
    pending = payload["items"]
    for _ in range(LLM_ATTEMPTS):
        try:
            draft = llm.parse(load_prompt("insight_queries"),
                              json.dumps(payload | {"items": pending}, ensure_ascii=False), QueryDraft,
                              purpose=PURPOSE)
        except Exception as exc:  # 검색어는 규칙으로도 만들 수 있으므로 멈추지 않는다
            return drafted, f"검색어 LLM 호출 실패 ({type(exc).__name__}). 남은 항목은 기본 규칙으로 만들었습니다."
        wanted = {item["item_id"] for item in pending}
        for row in draft.items:
            queries = clean_queries(row.queries, names)
            if row.item_id in wanted and queries:
                drafted[row.item_id] = queries
        pending = [item for item in pending if item["item_id"] not in drafted]
        if not pending:
            break
    return drafted, ""


# ---------------------------------------------------------------------------
def plan_searches(c1: C1Bundle, pool: Pool, c3: C3, llm: LLM) -> SearchPlan:
    def failed(message: str) -> SearchPlan:
        return SearchPlan(request_id=c1.request_id, status="error", errors=[message], targets=[])

    # 입력 검증: 서로 다른 요청의 C1·C3가 섞이면 안 된다
    if c1.request_id != c3.request_id:
        return failed("C1과 C3의 request_id가 다릅니다.")
    if c1.status == "error" or not c1.prompt_final.strip():
        return failed("유효한 C1 확정 프롬프트가 없습니다.")
    if c3.status == "error" or not c3.assignments:
        return failed("유효한 C3 차수 배정이 없습니다.")

    errors: list[str] = []
    if c1.status == "partial":
        errors.append("C1이 partial 상태입니다.")
    if c3.status == "partial":
        errors.append("C3가 partial 상태입니다.")
    if c3.pool_version != pool.pool_version:
        errors.append(f"C3의 pool_version({c3.pool_version})이 C2({pool.pool_version})와 다릅니다.")

    by_id = {item.item_id: item for item in pool.items}
    selected: list[tuple[Assignment, PoolItem, list[str]]] = []
    for assignment in select_targets(c3.assignments):
        item = by_id.get(assignment.item_id)
        codes = corp_codes_of(item, by_id) if item else []
        if item is None or not codes:
            errors.append(f"{assignment.item_id}: 사전 풀에서 검색할 회사를 찾지 못해 제외했습니다.")
            continue
        selected.append((assignment, item, codes))
    if not selected:
        return failed("검색할 대상이 없습니다.")

    payload = {
        "field": c1.field,
        "keywords": c1.keywords,
        "issue_summary": c1.issue_summary,
        "prompt_final": c1.prompt_final,
        "items": [{"item_id": a.item_id, "name": item.name, "item_type": item.item_type, "tier": a.tier,
                   "impact": a.impact, "reason": a.reason, "keywords": item.keywords}
                  for a, item, _ in selected],
    }
    names = company_names(pool)
    drafted, llm_error = draft_queries(llm, payload, names)
    if llm_error:
        errors.append(llm_error)

    targets: list[SearchTarget] = []
    for assignment, item, codes in selected:
        queries = drafted.get(item.item_id, [])
        if not queries:
            queries = clean_queries([rule_query(item, c1.keywords)], names)
            if not llm_error:
                errors.append(f"{item.item_id}: LLM 검색어가 없어 기본 규칙으로 만들었습니다.")
        if not queries:
            errors.append(f"{item.item_id}: 검색어를 만들지 못해 제외했습니다.")
            continue
        targets.append(SearchTarget(
            item_id=item.item_id, name=item.name, item_type=item.item_type, tier=assignment.tier,
            impact=assignment.impact, reason=assignment.reason, confidence=assignment.confidence,
            corp_codes=codes, queries=queries))

    status: Status = "error" if not targets else "partial" if errors else "ok"
    return SearchPlan(request_id=c1.request_id, status=status, errors=errors, targets=targets)
