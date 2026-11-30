"""[4] 가설 초안 생성 테스트. 입력·LLM 응답은 모두 가상이다."""
import json
import threading

from src.insight.hypothesis_generator import PURPOSE, draft_hypotheses
from tests.fake_llm import FakeLLM
from tests.test_hypothesis_input import make_input

CARD = {"evidence": [{"id": "E01", "quote": "[가상] 인용"}], "background": "[가상] 설명", "hypothesis": "[가상] 가설"}


def test_calls_each_company_once_and_code_attaches_company_and_items():
    llm = FakeLLM({PURPOSE: lambda data: CARD | {"background": json.loads(data)["company"]}})
    hin = make_input()

    draft, errors = draft_hypotheses(llm, hin)

    assert errors == []
    assert sorted(llm.calls) == sorted((PURPOSE, call.data) for call in hin.calls)
    assert [(d.corp_code, d.item_ids, d.background) for d in draft.insights] == [
        (call.corp_code, call.item_ids, call.company) for call in hin.calls]  # 결과는 호출 순서다


def test_calls_run_at_the_same_time():
    hin = make_input()
    barrier = threading.Barrier(len(hin.calls), timeout=5)  # 모두 동시에 들어와야 통과한다

    def wait(data):
        barrier.wait()
        return CARD

    draft, errors = draft_hypotheses(FakeLLM({PURPOSE: wait}), hin)

    assert errors == [] and len(draft.insights) == len(hin.calls)


def test_one_worker_calls_in_order():
    llm = FakeLLM({PURPOSE: CARD})
    hin = make_input()

    draft_hypotheses(llm, hin, max_workers=1)

    assert [data for _, data in llm.calls] == [call.data for call in hin.calls]


def test_empty_input_does_not_call_llm():
    llm = FakeLLM({PURPOSE: CARD})
    hin = make_input().model_copy(update={"calls": []})

    draft, errors = draft_hypotheses(llm, hin)

    assert llm.calls == [] and draft.insights == [] and errors == []


def test_one_failed_company_keeps_the_others():
    hin = make_input()
    failed = hin.calls[2]

    def answer(data):
        if data == failed.data:
            raise TimeoutError("가상 실패")
        return CARD

    draft, errors = draft_hypotheses(FakeLLM({PURPOSE: answer}), hin)

    assert [d.corp_code for d in draft.insights] == [c.corp_code for c in hin.calls if c is not failed]
    assert errors == [f"{failed.company}: 가설 생성 LLM 호출 실패 (TimeoutError)."]
