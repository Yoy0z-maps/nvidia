"""[4] C1 + C3 → 검색어 생성 → 검색. 실제 데이터로 이어서 돌려 보고 결과와 시간을 남긴다.

uv run python -m scripts.run_insight_search --c1 "<C1 파일>" --c3 "<C3 파일>"

결과: data/runs/search/search_{분야}_{request_id}.json  (검색 계획, 회사별 청크, 단계별 시간)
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


def search(app, c1, c3, pool, llm, setup_seconds: float = 0.0) -> dict:
    """C1 + C3 + 풀 → 검색 계획과 회사별 청크. 저장할 결과(dict)를 돌려준다.

    llm은 검색어 생성에만 쓰고, 결과의 llm_usage에 그대로 남는다 (이 단계 전용 클라이언트를 넘길 것).
    """
    from src.insight import query_planner, search_adapter

    seconds: dict[str, float] = {}
    start = time.perf_counter()
    app.vector_store.load()  # 다른 단계·스레드가 디스크에 추가한 벡터까지 읽는다
    seconds["setup"] = setup_seconds + time.perf_counter() - start

    start = time.perf_counter()
    plan = query_planner.plan_searches(c1, pool, c3, llm)
    seconds["plan"] = time.perf_counter() - start

    requests = plan.requests
    app.retriever.reset_budget(len(requests))  # 요청 수만큼 검색할 수 있게 예산을 맞춘다
    fn = search_adapter.make_c4_search(app.retriever, app.storage,
                                       search_adapter.item_ids_by_corp(pool.model_dump()))
    start = time.perf_counter()
    try:
        app.retriever.prime_queries(r.query for r in requests)  # 검색어 임베딩을 한 번에 받는다
    except Exception as exc:  # 실패해도 검색할 때 하나씩 임베딩한다
        print(f"검색어 묶음 임베딩 실패 ({type(exc).__name__}). 하나씩 임베딩합니다.", file=sys.stderr)
    seconds["embed_queries"] = time.perf_counter() - start
    start = time.perf_counter()
    result = search_adapter.retrieve(fn, requests)
    seconds["search"] = time.perf_counter() - start

    status = ("error" if "error" in (plan.status, result.status)
              else "partial" if "partial" in (plan.status, result.status) else "ok")
    return {
        "request_id": c1.request_id,
        "field": c1.field,
        "status": status,
        "errors": plan.errors + result.errors,
        "seconds": {k: round(v, 2) for k, v in seconds.items()},
        "search_calls": app.retriever.calls,
        "search_cache_hits": app.retriever.cache_hits,  # 0이 아니면 search 시간은 처음 실행보다 짧다
        "llm_usage": llm.usage.to_dict(),
        "plan": plan.model_dump(),
        "result": result.model_dump(),
    }


def summary_lines(out: dict) -> list[str]:
    plan, result = out["plan"], out["result"]
    n_requests = len(dict.fromkeys((c, q) for t in plan["targets"] for c in t["corp_codes"] for q in t["queries"]))
    lines = [
        f"status      : {out['status']} (계획 {plan['status']}, 검색 {result['status']})",
        f"검색 대상   : {len(plan['targets'])}개 항목, 검색 요청 {n_requests}건 "
        f"(실행 {out['search_calls']}, 캐시 {out['search_cache_hits']})",
        f"결과        : 회사 {len(result['chunks'])}곳, 청크 {sum(map(len, result['chunks'].values()))}개",
        f"시간(초)    : {out['seconds']}",
    ]
    return lines + [f"  - {e}" for e in out["errors"]]


def main() -> int:
    ap = argparse.ArgumentParser(description="C1 + C3 → 검색 계획과 근거 청크")
    ap.add_argument("--c1", required=True, type=Path)
    ap.add_argument("--c3", required=True, type=Path)
    ap.add_argument("--pool", type=Path, default=ROOT / "data" / "ripple_pool.json")
    args = ap.parse_args()

    s = Settings.from_env()
    if not s.openai_api_key:
        print(".env에 OPENAI_API_KEY가 없습니다.", file=sys.stderr)
        return 2
    setup_logging(s)

    from scripts.run_ripple_classification import C3, Pool
    from src.contracts import C1Bundle
    from src.pipeline import build_app

    c1 = C1Bundle.model_validate_json(args.c1.read_text(encoding="utf-8-sig"))
    c3 = C3.model_validate_json(args.c3.read_text(encoding="utf-8-sig"))
    pool = Pool.model_validate_json(args.pool.read_text(encoding="utf-8-sig"))

    start = time.perf_counter()
    app = build_app(s, need_dart=False)
    out = search(app, c1, c3, pool, app.llm, setup_seconds=time.perf_counter() - start)

    path = s.runs_dir / "search" / f"search_{c1.field}_{c1.request_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n".join(summary_lines(out)))
    print(f"저장        : {path}")
    return 0 if out["status"] != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main())
