"""[4] 인용 검증 테스트. 청크 본문·인용문은 모두 가상이다."""
import pytest

from src.insight.evidence_check import MIN_QUOTE_CHARS, check_evidence, quote_length
from src.insight.hypothesis_generator import DraftInsight
from src.insight.hypothesis_input import build_hypothesis_input
from tests.test_hypothesis_input import corp_codes_of, load_c1, make_plan, make_result

TEXT = ('[가상]   당사는 "적층 장비"를\n공급하고 있습니다.\n'
        "| 구분 | 내용 |\n|---|---|---|---|---|\n| 종료일 | 2099-04-01 |")
QUOTE = "당사는 “적층 장비”를 공급하고 있습니다."  # 원문과 공백·따옴표 표기만 다르다


def make_input():
    plan = make_plan()
    hin = build_hypothesis_input(load_c1(), plan, make_result(corp_codes_of(plan)))
    hin.chunks["E01"] = hin.chunks["E01"].model_copy(update={"text": TEXT})
    return hin


def make_insight(hin, *evidence, item_ids=None):
    first = next(i for i, t in hin.items.items() if hin.chunks["E01"].corp_code in t.corp_codes)
    return DraftInsight(item_ids=item_ids or [first], hypothesis="[가상] 가설", path=["[가상] 출발", "[가상] 도착"],
                        impact="mixed", evidence=[{"id": i, "quote": q} for i, q in evidence])


def check(hin, insight):
    return check_evidence(insight, hin.chunks, hin.items)


def test_passing_quote_gets_metadata_from_chunk():
    hin = make_input()
    passed, rejected = check(hin, make_insight(hin, (" E01 ", f"  {QUOTE}  ")))
    chunk = hin.chunks["E01"]

    assert rejected == [] and len(passed) == 1
    assert passed[0].model_dump() == {
        "chunk_id": chunk.chunk_id, "company": chunk.company, "section": "", "quote": QUOTE,
        "source_url": chunk.source_url, "report": "단일판매ㆍ공급계약체결", "date": "2099-01-02"}


@pytest.mark.parametrize("evidence_id, quote, expected", [
    ("E99", QUOTE, "근거 번호가 아니어서"),
    ("E01", "당사는 적층 장비를 납품하고 있습니다.", "원문에 없어"),
    ("E01", "당사는 “적층 장비”를 … 있습니다.", "원문에 없어"),  # 줄여 쓴 인용
    ("E01", "적층 장비", "너무 짧아"),
    ("E01", "|---|---|---|---|---|", "너무 짧아"),  # 원문에 있고 길지만 글자·숫자가 없다
    ("E01", "   ", "너무 짧아"),
])
def test_rejected_quotes(evidence_id, quote, expected):
    hin = make_input()
    passed, rejected = check(hin, make_insight(hin, (evidence_id, quote)))

    assert passed == [] and len(rejected) == 1
    assert rejected[0].startswith(evidence_id) and expected in rejected[0]


def test_length_boundary_counts_only_letters_and_digits():
    assert MIN_QUOTE_CHARS == 10 and quote_length("| 종료일 | 2099-04-01 |") == 11
    hin = make_input()
    hin.chunks["E01"] = hin.chunks["E01"].model_copy(update={"text": "가나다라마바사아자차"})

    assert check(hin, make_insight(hin, ("E01", "가나다라마바사아자차")))[0]
    assert not check(hin, make_insight(hin, ("E01", "가나다라마바사아자")))[0]


def test_chunk_of_company_outside_the_insight_items_is_rejected():
    hin = make_input()
    own = hin.chunks["E01"].corp_code
    other = next(i for i, t in hin.items.items() if own not in t.corp_codes)

    passed, rejected = check(hin, make_insight(hin, ("E01", QUOTE), item_ids=[other]))

    assert passed == [] and "회사가 아닌" in rejected[0]


def test_unknown_item_gives_no_company():
    hin = make_input()
    passed, rejected = check(hin, make_insight(hin, ("E01", QUOTE), item_ids=["COM-99999999"]))

    assert passed == [] and "회사가 아닌" in rejected[0]


def test_repeated_evidence_is_kept_once_and_bad_one_does_not_remove_good_one():
    hin = make_input()
    passed, rejected = check(hin, make_insight(hin, ("E01", QUOTE), ("E01", TEXT.split("\n| ")[0]),
                                               ("E01", QUOTE), ("E99", QUOTE)))

    assert [e.quote for e in passed] == [QUOTE, TEXT.split("\n| ")[0]]  # 같은 인용문은 한 번만
    assert len(rejected) == 1


def test_chunk_that_does_not_fit_c5_is_rejected_not_raised():
    hin = make_input()
    hin.chunks["E01"] = hin.chunks["E01"].model_copy(update={"source_url": "파일 경로"})

    passed, rejected = check(hin, make_insight(hin, ("E01", QUOTE)))

    assert passed == [] and "C5 형식" in rejected[0]
