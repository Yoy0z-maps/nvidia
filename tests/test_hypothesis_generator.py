"""[4] 가설 초안 생성 테스트. 입력·LLM 응답은 모두 가상이다."""
from src.insight.hypothesis_generator import PURPOSE, HypothesisDraft, draft_hypotheses
from src.insight.hypothesis_input import build_hypothesis_input
from tests.fake_llm import FakeLLM
from tests.test_hypothesis_input import corp_codes_of, load_c1, make_plan, make_result

DRAFT = {"insights": [{"item_ids": ["COM-00000000"], "hypothesis": "[가상] 가설", "path": ["[가상] 출발", "[가상] 도착"],
                       "impact": "mixed", "evidence": [{"id": "E01", "quote": "[가상] 인용"}]}]}


def make_input():
    plan = make_plan()
    return build_hypothesis_input(load_c1(), plan, make_result(corp_codes_of(plan)))


def test_sends_prepared_data_once_and_returns_draft():
    llm = FakeLLM({PURPOSE: DRAFT})
    hin = make_input()

    draft, error = draft_hypotheses(llm, hin)

    assert error == "" and draft == HypothesisDraft.model_validate(DRAFT)
    assert llm.calls == [(PURPOSE, hin.data)]


def test_empty_input_does_not_call_llm():
    llm = FakeLLM({PURPOSE: DRAFT})
    hin = make_input().model_copy(update={"data": ""})

    draft, error = draft_hypotheses(llm, hin)

    assert llm.calls == [] and draft.insights == [] and error == ""


def test_llm_failure_becomes_reason():
    def boom(data):
        raise TimeoutError("가상 실패")

    draft, error = draft_hypotheses(FakeLLM({PURPOSE: boom}), make_input())

    assert draft.insights == [] and "TimeoutError" in error
