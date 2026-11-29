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
    return DraftInsight(corp_code=hin.chunks["E01"].corp_code, item_ids=item_ids or [first],
                        evidence=[{"id": i, "quote": q} for i, q in evidence],
                        background="[가상] 설명", hypothesis="[가상] 가설")


def check(hin, insight):
    return check_evidence(insight, hin.chunks, hin.items)


def test_passing_quote_gets_metadata_from_chunk():
    hin = make_input()
    passed, rejected = check(hin, make_insight(hin, (" E01 ", f"  {QUOTE}  ")))
    chunk = hin.chunks["E01"]

    assert rejected == [] and len(passed) == 1
    assert passed[0].model_dump() == {
        "chunk_id": chunk.chunk_id, "company": chunk.company, "section": "", "quote": QUOTE, "match": "exact",
        "source_url": chunk.source_url, "report": "단일판매ㆍ공급계약체결", "date": "2099-01-02"}


LONG = "[가상] 당사는 2099년에 설립된 장비 회사로 박막 공정에 쓰는 증착 장비를 공급하고 있습니다."
ROW = "| 3. 계약상대 | [가상]예시전자 주식회사 |"
RECOVERY_TEXT = f"[표] [가상] 단일판매 공급계약 체결\n{LONG} 다른 문장은 시험용으로만 씁니다.\n{ROW}"


def make_recovery_input():
    hin = make_input()
    hin.chunks["E01"] = hin.chunks["E01"].model_copy(update={"text": RECOVERY_TEXT})
    return hin


@pytest.mark.parametrize("quote, originals", [
    ("[가상] 당사는 박막 공정에 쓰는 증착 장비를 공급하고 있습니다.", [LONG]),  # 가운데를 뺀 문장
    ("계약상대 [가상]예시전자 주식회사", [ROW]),  # 표 칸 구분선을 뺀 인용
    ("박막 공정에 쓰는 증착 장비 ... 계약상대 [가상]예시전자", [LONG, ROW]),  # 말줄임표로 이은 인용
])
def test_altered_quote_is_replaced_with_original(quote, originals):
    hin = make_recovery_input()
    passed, rejected = check(hin, make_insight(hin, ("E01", quote)))

    assert rejected == [] and [(e.match, e.quote) for e in passed] == [("recovered", o) for o in originals]
    assert all(e.quote in RECOVERY_TEXT for e in passed)


@pytest.mark.parametrize("quote", [
    "[가상] 당사는 1999년에 설립된 장비 회사로 박막 공정에 쓰는 증착 장비를 공급",  # 원문에 없는 숫자
    "[가상] 단일판매 공급계약을 체결하였음",  # 표 제목은 근거가 아니다
    "원문과 전혀 관계없는 지어낸 문장입니다",
])
def test_quote_that_cannot_be_recovered_is_rejected(quote):
    hin = make_recovery_input()
    passed, rejected = check(hin, make_insight(hin, ("E01", quote)))

    assert passed == [] and rejected == ["E01: 인용문이 원문에 없어 제외했습니다."]


def test_recovered_piece_is_kept_and_failed_piece_is_reported():
    hin = make_recovery_input()
    passed, rejected = check(hin, make_insight(hin, ("E01", "계약상대 [가상]예시전자 ... 지어낸 두 번째 조각입니다")))

    assert [(e.match, e.quote) for e in passed] == [("recovered", ROW)] and len(rejected) == 1


def test_recovery_looks_only_inside_the_cited_chunk():
    hin = make_input()  # E01의 본문에는 ROW가 없다
    hin.chunks["E02"] = hin.chunks["E02"].model_copy(update={"text": RECOVERY_TEXT})

    assert check(hin, make_insight(hin, ("E01", "계약상대 [가상]예시전자 주식회사")))[0] == []


@pytest.mark.parametrize("quotes", [[ROW, "계약상대 [가상]예시전자 주식회사"], ["계약상대 [가상]예시전자 주식회사", ROW]])
def test_exact_wins_over_recovered_for_the_same_original(quotes):
    hin = make_recovery_input()
    passed, _ = check(hin, make_insight(hin, *[("E01", q) for q in quotes]))

    assert [(e.match, e.quote) for e in passed] == [("exact", ROW)]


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


def test_other_representative_company_of_the_same_item_is_rejected():
    hin = make_input()
    own = hin.chunks["E01"].corp_code
    other_id, other = next((i, c) for i, c in hin.chunks.items() if c.corp_code != own)
    item_id = next(i for i, t in hin.items.items() if own in t.corp_codes)
    hin.items[item_id] = hin.items[item_id].model_copy(update={"corp_codes": [own, other.corp_code]})

    passed, rejected = check(hin, make_insight(hin, (other_id, other.text.split("\n")[0]), item_ids=[item_id]))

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
