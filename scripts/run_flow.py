"""사용 흐름 [1] → [2] → [3] → [4] 한 번에 실행.

uv run python -m scripts.run_flow --company SK하이닉스 --field HBM
uv run python -m scripts.run_flow --company 005930 --field 파운드리 --yes          # 프롬프트 수정 없이 진행
uv run python -m scripts.run_flow --company 삼성전자 --field HBM --until 2         # 분류까지만
uv run python -m scripts.run_flow --company SK하이닉스 --field HBM --until 3      # 데이터 구축까지만
uv run python -m scripts.run_flow --c1 data/runs/flow/<id>/c1.json --from 2       # 확정 C1부터 다시

1. 뉴스·공시로 분석 프롬프트 생성 (기준 기업 공시 수집·임베딩은 동시에 진행, 이미 있으면 건너뜀)
   → data/runs/flow/<request_id>/prompt.txt 를 고친 뒤 Enter (--yes면 그대로 진행)
2. 확정 프롬프트 + 사업보고서 발췌로 1·2·3차 분류 (기준 기업 후보 풀이 없으면 LLM으로 생성해 data/pools/에 저장)
3. 분류된 기업 공시를 Korea Stock MCP로 찾아 수집·임베딩 (이미 임베딩된 기업은 건너뜀)
4. 인사이트 RAG: 검색어 생성 → 공시 검색 → 회사별 가설 생성(동시 호출) → 인용 확인 → C5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import Settings, setup_logging  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--company", help="기업명 또는 6자리 종목코드 (기본: SEED_COMPANY)")
    ap.add_argument("--field", help="분야 (예: HBM, DRAM)")
    ap.add_argument("--c1", type=Path, help="확정 C1 JSON (--from 2 와 함께)")
    ap.add_argument("--from", dest="start", type=int, default=1, choices=[1, 2])
    ap.add_argument("--until", type=int, default=4, choices=[1, 2, 3, 4])
    ap.add_argument("--yes", action="store_true", help="프롬프트를 고치지 않고 바로 진행")
    ap.add_argument("--rebuild-pool", action="store_true", help="기준 기업 후보 풀을 LLM으로 다시 생성")
    ap.add_argument("--no-mcp", action="store_true", help="공시 목록도 OpenDART로 직접 조회")
    ap.add_argument("--max-companies", type=int, help="3단계에서 수집할 기업 수 상한 (차수 순)")
    args = ap.parse_args()

    s = Settings.from_env()
    need = [("OPENAI_API_KEY", s.openai_api_key), ("DART_API_KEY", s.dart_api_key)]
    if args.start == 1:
        need += [("NAVER_CLIENT_ID", s.naver_client_id), ("NAVER_CLIENT_SECRET", s.naver_client_secret)]
    missing = [k for k, v in need if not v]
    if missing:
        print(f".env에 다음 키가 없습니다: {', '.join(missing)}", file=sys.stderr)
        return 2
    setup_logging(s)

    from src.contracts import C1Bundle
    from src.pipeline import build_app
    from src.ripple.flow import CompanyNotFound, FlowState, RippleFlow, resolve_company

    app = build_app(s)
    flow = RippleFlow(app, use_mcp=not args.no_mcp)

    if args.start == 1:
        if not args.field:
            print("--field 가 필요합니다.", file=sys.stderr)
            return 2
        try:
            state = flow.stage1(args.company or s.seed_company, args.field, progress=print)
        except CompanyNotFound as exc:
            print(exc, file=sys.stderr)
            return 2
        c1 = state.c1
        print(f"\n[1] C1 {c1.status} · 뉴스 {len(c1.news)}건 · 사업보고서 {c1.company_doc.status}")
        for e in c1.errors:
            print(f"  - {e}")
        if not c1.prompt_draft:
            print("프롬프트를 만들지 못해 중단합니다.", file=sys.stderr)
            flow.wait_anchor_build()
            return 1
        prompt_file = flow.flow_dir(state.request_id) / "prompt.txt"
        prompt_file.write_text(c1.prompt_draft, encoding="utf-8")
        edited = None
        if not args.yes:
            input(f"\n프롬프트: {prompt_file}\n필요하면 파일을 고친 뒤 Enter를 누르세요 (그대로 쓰려면 바로 Enter) ")
            edited = prompt_file.read_text(encoding="utf-8")
        flow.confirm_prompt(state, edited)
        print(f"확정 C1: {flow.flow_dir(state.request_id) / 'c1.json'} (수정 {'있음' if state.c1.edited else '없음'})")
    else:
        if not args.c1:
            print("--from 2 에는 --c1 이 필요합니다.", file=sys.stderr)
            return 2
        c1 = C1Bundle.model_validate_json(args.c1.read_text(encoding="utf-8"))
        anchor = resolve_company(app.registry, c1.company_doc.stock_code or c1.company)
        state = FlowState(c1.request_id, anchor, c1.field, c1=c1)
        flow.start_anchor_build(state, print)

    if args.until >= 2:
        c3 = flow.stage2(state, progress=print, rebuild_pool=args.rebuild_pool)
        print(f"\n[2] C3 {c3.status} · 풀 {Path(state.pool_path).name} ({'새로 생성' if state.pool_created else '기존'})")
        for t in (1, 2, 3):
            names = [f"{a.name}" for a in c3.assignments if a.tier == t]
            print(f"  {t}차 {len(names)}개: {', '.join(names)}")
        for e in c3.errors:
            print(f"  - {e}")

    if args.until >= 3:
        rep = flow.stage3(state, progress=print, max_companies=args.max_companies)
        print(f"\n[3] 데이터 구축: {rep.counts()} · 공시 목록 {rep.dart_source}"
              + (f" (MCP 사용 불가: {rep.dart_fallback_reason})" if rep.dart_fallback_reason else ""))
        if rep.embedding:
            print(json.dumps(rep.embedding, ensure_ascii=False))
        for i in rep.items:
            if i.status == "FAILED":
                print(f"  실패: {i.corp_name} {i.detail}")
    else:
        print("\n기준 기업 임베딩이 끝나기를 기다리는 중")
        flow.wait_anchor_build()

    if args.until >= 4:
        from scripts.run_insight_hypotheses import summary_lines as c5_lines
        from scripts.run_insight_search import summary_lines as search_lines

        c5 = flow.stage4(state, progress=print)
        print("\n[4] 검색")
        print("\n".join(search_lines(state.search)))
        print("\n[4] 가설 (C5)")
        print("\n".join(c5_lines(c5, state.c5_meta)))
        print(f"[4] 합계 {state.c5_meta['seconds']['stage4_total']}초")

    print(f"\n결과: {flow.flow_dir(state.request_id)}")
    return 1 if args.until >= 4 and state.c5.status == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
