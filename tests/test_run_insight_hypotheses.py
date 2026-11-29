"""[4] 가설 실행 스크립트 테스트. 파일 내용과 LLM 응답은 모두 가상이다."""
import json

from scripts.run_insight_hypotheses import run
from src.insight.c5 import C5
from src.insight.hypothesis_generator import PURPOSE
from tests.fake_llm import FakeLLM
from tests.test_hypothesis_input import corp_codes_of, load_c1, make_plan, make_result


def test_reads_saved_files_and_writes_c5_and_meta(tmp_path):
    c1, plan = load_c1(), make_plan()
    result = make_result(corp_codes_of(plan))
    item = plan.targets[0]
    chunk = result.chunks[item.corp_codes[0]][0]
    draft = {"insights": [{
        "item_ids": [item.item_id], "hypothesis": "[가상] 가설", "path": ["[가상] 출발", "[가상] 도착"],
        "impact": "mixed", "evidence": [{"id": "E01", "quote": chunk.text.split("\n")[0]}]}]}
    c1_path, search_path = tmp_path / "c1.json", tmp_path / "search.json"
    c1_path.write_text(c1.model_dump_json(), encoding="utf-8")
    search_path.write_text(json.dumps({"plan": plan.model_dump(), "result": result.model_dump()}), encoding="utf-8")

    c5, meta, path = run(c1_path, search_path, FakeLLM({PURPOSE: draft}), tmp_path / "c5")

    assert C5.model_validate_json(path.read_text(encoding="utf-8")) == c5
    assert c5.status == "partial" and c5.insights[0].evidence_status == "verified"
    saved = json.loads((path.parent / path.name.replace("c5_", "c5_meta_", 1)).read_text(encoding="utf-8"))
    assert saved == meta and saved["draft"] == draft
