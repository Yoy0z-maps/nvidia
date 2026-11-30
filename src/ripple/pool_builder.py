"""[2] 사전 풀(C2) 준비: 기준 기업별 1·2·3차 후보 풀과 차수 기준.

- 기준 기업의 풀이 이미 있으면 그대로 쓴다.
  data/ripple_pool.json (팀이 손으로 다듬은 SK하이닉스 풀) → data/pools/pool_{corp_code}.json (생성한 풀)
- 없으면 LLM이 C1(분야·핵심어·확정 프롬프트)과 기준 기업 사업보고서(DART) 발췌로 차수 기준과 후보를 만든다.
  기업 후보는 DART 기업 사전으로 상장사인지 확인해 corp_code를 붙이고, 확인되지 않은 이름은 버린다.
  분야·카테고리 후보는 풀 안의 대표 기업 1~3개와 연결한다.
- 개수 규칙은 scripts.run_ripple_classification.check_pool과 같다:
  전체 35~40개, 기본 차수 1차 5개 · 2차 15개 · 3차 나머지(15~20개).

풀은 분야와 무관한 '사전' 풀이다. 분야가 바뀌면 [2] 분류(classify)가 차수만 다시 배정한다.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from scripts.run_ripple_classification import Anchor, Criteria, Pool, PoolItem, check_pool
from src.contracts import C1Bundle
from src.ingestion.corp_registry import CorpRegistry, normalize_name

log = logging.getLogger(__name__)

TIER_COUNTS = {1: 5, 2: 15}
TIER3_RANGE = (15, 20)
MAX_ROUNDS = 3            # 후보가 모자라면 LLM에 추가 후보를 요청하는 최대 횟수 (첫 요청 포함)
DOC_SECTIONS = ("II-1", "II-2", "II-3", "II-4", "II-6")
DOC_CHARS = 9000          # 프롬프트에 넣는 사업보고서 발췌 길이 상한

INSTRUCTIONS = """
너는 한국 주식시장의 산업 파급효과 분석가다. 기준 기업 하나를 중심으로 1·2·3차 파급 후보 풀을 만든다.

1) criteria: 이 기준 기업에 맞는 1차·2차·3차 구분 기준을 한국어 한두 문장씩 쓴다.
   1차는 기준 기업과 직접 거래·경쟁하거나 같은 제품 시장을 나누는 대상,
   2차는 1차를 거쳐 영향을 받는 공급망(장비·소재·부품·후공정 등)과 수요처,
   3차는 그 다음 단계(원자재, 인프라, 전방 산업, 대체 기술 등)로 정한다. 기준 기업의 실제 사업에 맞게 구체적으로 쓴다.
2) companies: 한국 유가증권시장·코스닥 상장사만 고른다. name에는 DART에 등록된 정확한 한글 회사명을 쓴다
   (예: 삼성전자, 한미반도체, 솔브레인). 해외 기업, 비상장사, 그룹명만 있는 이름은 쓰지 않는다. 기준 기업 자신은 넣지 않는다.
3) themes: 기업이 아닌 분야(field: 기술·공정·제품 분야) 또는 카테고리(category: 산업군·시장·원자재 등)를 고른다.
   rep_companies에는 이 테마를 대표하는 기업을 1~3개 쓰되, 반드시 companies에 넣은 이름을 그대로 쓴다.
4) 각 후보의 tier는 criteria에 따라 1·2·3 중 하나로 제안한다. relation에는 기준 기업과의 연결 고리를
   한국어 한 문장으로 쓰고, keywords는 2~4개 쓴다.
5) 근거는 사업보고서 발췌(disclosure)와 확정 프롬프트(prompt_final)를 우선한다. 일반 산업 지식으로 보완해도 되지만
   확인되지 않은 거래 관계나 수치를 지어내지 않는다. relation에는 '~할 수 있다'처럼 가능성으로 쓴다.
6) want에 적힌 차수별 개수 이상을 제안한다. exclude에 있는 이름은 다시 쓰지 않는다.
""".strip()


class DraftCompany(BaseModel):
    name: str
    tier: Literal[1, 2, 3]
    relation: str
    keywords: list[str]


class DraftTheme(BaseModel):
    name: str
    item_type: Literal["field", "category"]
    tier: Literal[1, 2, 3]
    relation: str
    keywords: list[str]
    rep_companies: list[str]


class PoolDraft(BaseModel):
    criteria: Criteria
    companies: list[DraftCompany]
    themes: list[DraftTheme]


class PoolBuildError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# 저장 위치
# ---------------------------------------------------------------------------
def curated_pool_path(settings) -> Path:
    return settings.data_dir / "ripple_pool.json"


def generated_pool_path(settings, corp_code: str) -> Path:
    return settings.data_dir / "pools" / f"pool_{corp_code}.json"


def load_pool(path: Path) -> Pool:
    return Pool.model_validate_json(path.read_text(encoding="utf-8-sig"))


def find_pool(settings, corp_code: str) -> tuple[Pool, Path] | None:
    """기준 기업의 기존 풀 (손으로 다듬은 풀 우선)."""
    for path in (curated_pool_path(settings), generated_pool_path(settings, corp_code)):
        if path.exists():
            pool = load_pool(path)
            if pool.anchor.corp_code == corp_code:
                check_pool(pool)
                return pool, path
    return None


def save_pool(pool: Pool, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pool.model_dump_json(indent=2, exclude_none=True) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 생성
# ---------------------------------------------------------------------------
def doc_excerpt(c1: C1Bundle, limit: int = DOC_CHARS) -> str:
    """사업보고서 II(사업의 내용) 주요 섹션 원문 앞부분 + 분야 관련 줄."""
    doc = c1.company_doc
    if doc.status != "ok":
        return ""
    parts, budget = [], limit
    for sec in doc.sections:
        if sec.section_id in DOC_SECTIONS and budget > 0:
            text = sec.text[: min(len(sec.text), max(800, budget // 3))]
            parts.append(f"[{sec.section_id} {sec.title}]\n{text}")
            budget -= len(text)
    if doc.field_highlights:
        parts.append("[분야 관련 줄]\n" + "\n".join(f"- {h.text}" for h in doc.field_highlights[:20]))
    return "\n\n".join(parts)


class PoolBuilder:
    def __init__(self, llm, registry: CorpRegistry):
        self.llm = llm
        self.registry = registry

    def _ask(self, c1: C1Bundle, anchor: Anchor, want: dict[str, int], exclude: list[str],
             criteria: Criteria | None) -> PoolDraft:
        payload = {
            "anchor": anchor.name, "field": c1.field, "keywords": c1.keywords,
            "prompt_final": c1.prompt_final, "disclosure": doc_excerpt(c1),
            "want": want, "exclude": exclude,
        }
        if criteria is not None:
            payload["criteria_fixed"] = criteria.model_dump()   # 추가 요청에서는 기준을 바꾸지 않는다
        return self.llm.parse(INSTRUCTIONS, json.dumps(payload, ensure_ascii=False), PoolDraft,
                              purpose="ripple_pool")

    def build(self, c1: C1Bundle, anchor_corp_code: str, today: dt.date | None = None) -> tuple[Pool, list[str]]:
        """반환: (검증된 풀, 버린 후보와 사유 목록)."""
        anchor = Anchor(name=c1.company, corp_code=anchor_corp_code)
        anchor_norm = normalize_name(anchor.name)
        companies: dict[str, PoolItem] = {}     # item_id -> item
        by_norm: dict[str, str] = {}             # 정규화 이름(LLM 표기·정식 이름) -> item_id
        themes: list[tuple[DraftTheme, int]] = []
        dropped: list[str] = []
        criteria: Criteria | None = None
        seen_theme: set[str] = set()
        order = 0

        for round_no in range(1, MAX_ROUNDS + 1):
            have = _count_by_tier(companies.values(), [t for t, _ in themes])
            want = {f"tier{t}": max(0, n + 3 - have.get(t, 0)) for t, n in {**TIER_COUNTS, 3: TIER3_RANGE[1]}.items()}
            if round_no > 1 and not any(want.values()):
                break
            exclude = sorted({*(i.name for i in companies.values()), *(t.name for t, _ in themes)})
            draft = self._ask(c1, anchor, want, exclude, criteria)
            criteria = criteria or draft.criteria

            for dc in draft.companies:
                corp, why = self.registry.resolve_name(dc.name, listed_only=True)
                if corp is None:
                    dropped.append(f"기업 '{dc.name}': {why}")
                    continue
                if normalize_name(corp.corp_name) == anchor_norm or corp.corp_code == anchor_corp_code:
                    continue
                item_id = f"COM-{corp.corp_code}"
                by_norm[normalize_name(dc.name)] = item_id
                by_norm[normalize_name(corp.corp_name)] = item_id
                if item_id in companies:
                    continue
                order += 1
                companies[item_id] = PoolItem(
                    item_id=item_id, name=corp.corp_name, item_type="company", default_tier=dc.tier,
                    relation=dc.relation.strip(), keywords=_clean_kw(dc.keywords),
                    corp_code=corp.corp_code, stock_code=corp.stock_code)
            for th in draft.themes:
                key = normalize_name(th.name)
                if key in seen_theme:
                    continue
                seen_theme.add(key)
                order += 1
                themes.append((th, order))

            theme_drops: list[str] = []
            pool = self._assemble(anchor, criteria, companies, by_norm, themes, today, dropped=theme_drops)
            if pool is not None:
                return pool, dropped + theme_drops
            log.info("풀 후보 부족 (%d회차) - 추가 후보 요청", round_no)

        raise PoolBuildError("LLM 후보로 35~40개 풀(1차 5 · 2차 15 · 3차 15~20)을 채우지 못했습니다. "
                             f"버린 후보 {len(dropped)}개: {dropped[:10]}")

    # ---- 개수 맞추기 ----
    def _assemble(self, anchor, criteria, companies, by_norm, themes, today, dropped):
        theme_items: list[PoolItem] = []
        for th, idx in themes:
            reps = []
            for name in th.rep_companies:
                iid = by_norm.get(normalize_name(name))
                if iid and iid not in reps:
                    reps.append(iid)
            if not reps:
                if dropped is not None:
                    dropped.append(f"테마 '{th.name}': 대표 기업을 풀에서 찾지 못함")
                continue
            theme_items.append(PoolItem(
                item_id=f"TMP-{idx}", name=th.name.strip(), item_type=th.item_type, default_tier=th.tier,
                relation=th.relation.strip(), keywords=_clean_kw(th.keywords), rep_companies=reps[:3]))
        chosen = fit_tiers(list(companies.values()), theme_items)
        if chosen is None:
            return None
        # 대표 기업이 잘려 나간 테마는 대표를 줄이고, 하나도 없으면 같은 차수의 다른 후보로 바꿔 다시 맞춘다
        for _ in range(5):
            ids = {i.item_id for i in chosen if i.item_type == "company"}
            bad = []
            for i in chosen:
                if i.item_type != "company":
                    i.rep_companies = [r for r in (i.rep_companies or []) if r in ids]
                    if not i.rep_companies:
                        bad.append(i.item_id)
            if not bad:
                break
            theme_items = [t for t in theme_items if t.item_id not in bad]
            chosen = fit_tiers(list(companies.values()), theme_items)
            if chosen is None:
                return None
        else:
            return None
        # 테마 ID를 FLD-001 / CAT-001 형식으로
        n = {"field": 0, "category": 0}
        for i in chosen:
            if i.item_type != "company":
                n[i.item_type] += 1
                i.item_id = f"{'FLD' if i.item_type == 'field' else 'CAT'}-{n[i.item_type]:03d}"
        pool = Pool(schema_version="1.0", pool_version=f"{(today or dt.date.today()).isoformat()}-llm",
                    anchor=anchor, criteria=criteria, items=chosen)
        try:
            check_pool(pool)
        except ValueError as exc:
            log.info("풀 검증 실패: %s", exc)
            return None
        return pool


def fit_tiers(companies: list[PoolItem], themes: list[PoolItem]) -> list[PoolItem] | None:
    """제안 차수를 최대한 지키며 1차 5 · 2차 15 · 3차 15~20개로 맞춘다. 모자라면 None.

    넘치는 차수는 다음 차수로 내리고(1→2→3), 모자란 차수는 다음 차수 앞쪽 후보를 올린다.
    기업과 테마가 섞이도록 같은 차수 안에서는 기업·테마를 번갈아 고른다.
    """
    def interleave(t: int) -> list[PoolItem]:
        cs = [c for c in companies if c.default_tier == t]
        ts = [x for x in themes if x.default_tier == t]
        out = []
        for i in range(max(len(cs), len(ts))):
            out += cs[i:i + 1] + ts[i:i + 1]
        return out

    queues = {t: interleave(t) for t in (1, 2, 3)}
    if sum(len(q) for q in queues.values()) < TIER_COUNTS[1] + TIER_COUNTS[2] + TIER3_RANGE[0]:
        return None
    picked: dict[int, list[PoolItem]] = {1: [], 2: [], 3: []}
    for t, need in ((1, TIER_COUNTS[1]), (2, TIER_COUNTS[2])):
        q = queues[t]
        picked[t], rest = q[:need], q[need:]
        queues[t + 1] = rest + queues[t + 1]           # 넘친 후보는 다음 차수로
        for src in range(t + 1, 4):                      # 모자라면 다음 차수 앞쪽을 올림
            while len(picked[t]) < need and queues[src]:
                picked[t].append(queues[src].pop(0))
        if len(picked[t]) < need:
            return None
    picked[3] = queues[3][:TIER3_RANGE[1]]
    if len(picked[3]) < TIER3_RANGE[0]:
        return None
    out = []
    for t in (1, 2, 3):
        for item in picked[t]:
            out.append(item.model_copy(update={"default_tier": t}))
    return out


def _count_by_tier(companies, themes) -> dict[int, int]:
    out: dict[int, int] = {}
    for x in [*companies, *themes]:
        t = getattr(x, "default_tier", None) or getattr(x, "tier", None)
        out[t] = out.get(t, 0) + 1
    return out


def _clean_kw(keywords: list[str]) -> list[str]:
    out = [k.strip() for k in keywords if k and k.strip()]
    return list(dict.fromkeys(out))[:4] or ["-"]


def get_or_build_pool(settings, c1: C1Bundle, anchor_corp_code: str, llm, registry: CorpRegistry,
                      rebuild: bool = False) -> tuple[Pool, Path, bool, list[str]]:
    """반환: (풀, 파일 경로, 새로 만들었는지, 버린 후보)."""
    if not rebuild:
        found = find_pool(settings, anchor_corp_code)
        if found:
            return found[0], found[1], False, []
    pool, dropped = PoolBuilder(llm, registry).build(c1, anchor_corp_code)
    path = save_pool(pool, generated_pool_path(settings, anchor_corp_code))
    return pool, path, True, dropped
