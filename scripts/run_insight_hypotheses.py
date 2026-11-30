"""[4] C1 + 검색 결과 → 가설 생성 → 인용 검증 → C5. 실제 데이터로 돌려 보고 결과와 시간을 남긴다.

uv run python -m scripts.run_insight_hypotheses --c1 "<C1 파일>" --search "<검색 결과 파일>"

결과: data/runs/c5/c5_{분야}_{request_id}.json       (C5)
      data/runs/c5/c5_meta_{분야}_{request_id}.json  (LLM 초안, 시간, 토큰. 품질 확인용)
회사마다 LLM을 1회 부른다 (최대 10회, 동시 호출). 검색 계획과 청크는 같은 검색 결과 파일에서 읽는다.
같은 request_id의 결과 파일이 있으면 덮어쓴다.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import Settings, setup_logging  # noqa: E402
from src.contracts import C1Bundle  # noqa: E402
from src.insight.c5 import C5, MAX_INSIGHTS  # noqa: E402
from src.insight.c5_builder import build_c5  # noqa: E402
from src.insight.hypothesis_generator import draft_hypotheses  # noqa: E402
from src.insight.hypothesis_input import build_hypothesis_input  # noqa: E402
from src.insight.query_planner import SearchPlan  # noqa: E402
from src.insight.search_adapter import AdapterResult  # noqa: E402
from src.llm import LLM, OpenAILLM  # noqa: E402

CALL_TIMEOUT = 20  # 초. PRD의 30초 안에 끝내기 위한 호출 하나의 제한 (PRD에 없는 값)


def generate(c1: C1Bundle, search: dict, llm: LLM) -> tuple[C5, dict]:
    """C1 + 검색 결과(run_insight_search.search가 만든 dict) → C5와 품질 확인용 meta."""
    hin = build_hypothesis_input(c1, SearchPlan.model_validate(search["plan"]),
                                 AdapterResult.model_validate(search["result"]))

    start = time.perf_counter()
    draft, llm_errors = draft_hypotheses(llm, hin)
    llm_seconds = time.perf_counter() - start
    c5 = build_c5(hin, draft, llm_errors)

    meta = {
        "request_id": c1.request_id,
        "field": c1.field,
        "status": c5.status,
        "seconds": {"hypothesis_llm": round(llm_seconds, 2)},
        "search_seconds": search.get("seconds", {}),  # 검색 결과 파일에 남아 있는 값
        "search_cache_hits": search.get("search_cache_hits"),
        "llm_usage": llm.usage.to_dict(),
        "input": {"items": len(hin.items), "chunks": len(hin.chunks), "calls": len(hin.calls)},
        "draft": draft.model_dump(),
    }
    return c5, meta


def save(c5: C5, meta: dict, c5_path: Path, meta_path: Path) -> None:
    c5_path.parent.mkdir(parents=True, exist_ok=True)
    c5_path.write_text(json.dumps(c5.model_dump(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(c1_path: Path, search_path: Path, llm: LLM, out_dir: Path) -> tuple[C5, dict, Path]:
    c1 = C1Bundle.model_validate_json(c1_path.read_text(encoding="utf-8-sig"))
    search = json.loads(search_path.read_text(encoding="utf-8-sig"))
    c5, meta = generate(c1, search, llm)
    path = out_dir / f"c5_{c1.field}_{c1.request_id}.json"
    save(c5, meta, path, out_dir / f"c5_meta_{c1.field}_{c1.request_id}.json")
    return c5, meta, path


def make_llm(settings) -> OpenAILLM:
    """가설 생성 전용 클라이언트. 30초 제한이 있어 재시도하지 않는다 (openai 자체 재시도와 래퍼 재시도 모두)."""
    from openai import OpenAI
    client = OpenAI(api_key=settings.openai_api_key, timeout=CALL_TIMEOUT, max_retries=0)
    return OpenAILLM(settings.openai_api_key, settings.llm_model, max_calls=MAX_INSIGHTS, max_retries=1, client=client)


def summary_lines(c5: C5, meta: dict) -> list[str]:
    verified = sum(i.evidence_status == "verified" for i in c5.insights)
    recovered_only = sum(i.evidence_status == "unverified" and bool(i.evidence) for i in c5.insights)
    quotes = sum(len(row["evidence"]) for row in meta["draft"]["insights"])
    matches = [e.match for i in c5.insights for e in i.evidence]
    before = sum(meta["search_seconds"].values())
    lines = [
        f"status    : {c5.status}",
        f"가설      : {len(c5.insights)}개 (원문 인용 있음 {verified}, 복원 인용 있음 {recovered_only}, "
        f"근거 없음 {len(c5.insights) - verified - recovered_only})",
        f"인용      : LLM이 쓴 {quotes}개 → C5 근거 원문 {matches.count('exact')}개, 복원 {matches.count('recovered')}개",
        f"시간(초)  : 가설 생성 {meta['seconds']['hypothesis_llm']} + 검색 단계 {before:.2f} "
        f"(검색 캐시 {meta['search_cache_hits']}건)",
    ]
    for i in c5.insights:
        label = "원문 인용 있음" if i.evidence_status == "verified" else "복원 인용 있음" if i.evidence else "근거 없음"
        lines.append(f"  {i.insight_id} {i.tier}차 [{label}] {', '.join(i.item_ids)} {i.hypothesis}")
    return lines + [f"  - {e}" for e in c5.errors]


def main() -> int:
    ap = argparse.ArgumentParser(description="C1 + 검색 결과 → C5 가설 인사이트")
    ap.add_argument("--c1", required=True, type=Path)
    ap.add_argument("--search", required=True, type=Path)
    args = ap.parse_args()

    s = Settings.from_env()
    if not s.openai_api_key:
        print(".env에 OPENAI_API_KEY가 없습니다.", file=sys.stderr)
        return 2
    setup_logging(s)

    c5, meta, path = run(args.c1, args.search, make_llm(s), s.runs_dir / "c5")
    print("\n".join(summary_lines(c5, meta)))
    print(f"저장      : {path}")
    return 0 if c5.status != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main())
