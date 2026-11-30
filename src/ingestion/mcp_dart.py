"""Korea Stock MCP로 DART를 조회하는 동기 어댑터 ([3] 데이터 구축용).

수집기(DisclosureCollector)는 `list_disclosures`, `download_document`, `company_info`만 쓴다.
- 공시 목록(list_disclosures)과 기업 식별(find_corp)은 MCP Tool(get_disclosure_list, get_corp_code)로 조회한다.
- 원문(download_document)은 OpenDART document.xml 원본 ZIP을 그대로 받는다.
  MCP get_disclosure는 원문을 JSON으로 바꿔 돌려주는데, 이때 문단·표 순서가 섞이고 200KB가 넘는 섹션은 잘린다.
  섹션 단위 청킹과 원문 인용 검증에는 원본 XML이 필요하므로 원문만 직접 받는다 (같은 API 키, 같은 DART 원본).
- MCP를 띄울 수 없으면(Node 미설치 등) 모든 호출을 OpenDART 직접 호출로 대신하고 `source`에 기록한다.

MCP 세션은 비동기라서 전용 스레드의 이벤트 루프에 한 번 띄워 두고 재사용한다.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import Future

from src.financial.mcp_client import KoreaStockMCP, MCPUnavailable, make_mcp

log = logging.getLogger(__name__)

DART_TOOLS = {"get_disclosure_list", "get_corp_code"}
NO_DATA_MARKERS = ("013", "조회된 데이타가 없습니다", "조회된 데이터가 없습니다")


class MCPDartClient:
    def __init__(self, settings, dart_client, mcp: KoreaStockMCP | None = None, max_calls: int = 500):
        """dart_client: 원문 다운로드와 MCP 실패 시 대체용 OpenDART 클라이언트."""
        self.dart = dart_client
        self.mcp = mcp or make_mcp(settings, max_calls=max_calls)
        self.mcp.allowed_tools = set(self.mcp.allowed_tools) | DART_TOOLS
        self.source = "mcp"
        self.fallback_reason = ""
        self.calls = {"mcp": 0, "direct": 0}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._started = False

    # ---- MCP 세션 ----
    def start(self) -> "MCPDartClient":
        if self._started:
            return self
        self._started = True
        problems = [p for p in self.mcp.check_runtime() if "KRX" not in p]
        if problems:
            self._fallback("; ".join(problems))
            return self
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-dart", daemon=True)
        self._thread.start()
        try:
            self._run(self.mcp.__aenter__())
            missing = DART_TOOLS - set(self.mcp.tools)
            if missing:
                raise MCPUnavailable(f"MCP에 DART Tool이 없습니다: {sorted(missing)}")
        except Exception as exc:
            self._fallback(str(exc))
        return self

    def close(self) -> None:
        if self._loop is not None:
            try:
                if self.source == "mcp":
                    self._run(self.mcp.__aexit__(None, None, None), timeout=10)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._loop = None

    def __enter__(self) -> "MCPDartClient":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    def _run(self, coro, timeout: float | None = None):
        fut: Future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout or self.mcp.timeout_s + 10)

    def _fallback(self, reason: str) -> None:
        log.warning("MCP를 쓸 수 없어 OpenDART를 직접 호출합니다: %s", reason)
        self.source = "direct"
        self.fallback_reason = reason

    def _call(self, tool: str, args: dict):
        self.start()
        if self.source != "mcp":
            raise MCPUnavailable(self.fallback_reason)
        self.calls["mcp"] += 1
        return self._run(self.mcp.call(tool, args))

    # ---- 수집기 인터페이스 ----
    def list_disclosures(self, corp_code: str, bgn_de: str, end_de: str, pblntf_ty: str | None = None,
                         page_count: int = 100, max_pages: int = 20) -> list[dict]:
        self.start()
        if self.source != "mcp":
            self.calls["direct"] += 1
            return self.dart.list_disclosures(corp_code, bgn_de, end_de, pblntf_ty, page_count, max_pages)
        items: list[dict] = []
        for page in range(1, max_pages + 1):
            args = {"corp_code": corp_code, "bgn_de": bgn_de, "end_de": end_de,
                    "page_no": f"{page:05d}", "page_count": f"{min(page_count, 100):03d}"}
            if pblntf_ty:
                args["pblntf_ty"] = pblntf_ty
            try:
                data = self._call("get_disclosure_list", args)
            except RuntimeError as exc:
                if any(m in str(exc) for m in NO_DATA_MARKERS):
                    break
                # MCP 쪽 일시 오류는 이 호출만 OpenDART로 대신한다
                log.warning("MCP get_disclosure_list 실패 → OpenDART 직접 조회: %s", str(exc)[:200])
                self.calls["mcp_failed"] = self.calls.get("mcp_failed", 0) + 1
                self.calls["direct"] += 1
                return self.dart.list_disclosures(corp_code, bgn_de, end_de, pblntf_ty, page_count, max_pages)
            body = data.get("result", data) if isinstance(data, dict) else {}
            if str(body.get("status", "000")) == "013":
                break
            items += body.get("list", []) or []
            if page >= int(body.get("total_page", 1) or 1):
                break
        return items

    def download_document(self, rcept_no: str) -> dict[str, bytes]:
        self.calls["direct"] += 1
        return self.dart.download_document(rcept_no)

    def company_info(self, corp_code: str) -> dict:
        self.calls["direct"] += 1
        return self.dart.company_info(corp_code)

    def download_corp_codes(self) -> bytes:
        self.calls["direct"] += 1
        return self.dart.download_corp_codes()

    @staticmethod
    def viewer_url(rcept_no: str) -> str:
        from src.ingestion.dart_client import DartClient
        return DartClient.viewer_url(rcept_no)

    # ---- 기업 식별 ----
    def find_corp(self, *, stock_code: str = "", corp_name: str = "") -> dict | None:
        """MCP get_corp_code로 기업을 찾는다. 반환: {corp_code, corp_name, stock_code} 또는 None (MCP 없으면 None)."""
        try:
            args = {"stock_code": stock_code} if stock_code else {"corp_name": corp_name}
            data = self._call("get_corp_code", args)
        except (MCPUnavailable, RuntimeError, ValueError) as exc:
            log.info("get_corp_code 실패: %s", exc)
            return None
        rows = data if isinstance(data, list) else (data.get("list") or data.get("result") or [data]) \
            if isinstance(data, dict) else []
        if isinstance(rows, dict):
            rows = [rows]
        rows = [r for r in rows if isinstance(r, dict) and r.get("corp_code")]
        if stock_code:
            rows = [r for r in rows if str(r.get("stock_code", "")).strip() == stock_code] or rows
        elif corp_name:
            exact = [r for r in rows if r.get("corp_name") == corp_name]
            rows = exact or rows
        if len(rows) != 1:
            return None
        r = rows[0]
        return {"corp_code": r["corp_code"], "corp_name": r.get("corp_name", ""),
                "stock_code": str(r.get("stock_code") or "").strip()}
