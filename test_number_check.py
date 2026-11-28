"""Tests for number_check: numbers in an answer that the cited pages don't hold, and wrong sums."""
import number_check as nc
import school_app as app

PAGE = "Grade | Total term fee\nGrade 1 | 4,650\nGrade 8 | 6,250\nTensile strength 240 MPa at 20 mm."


def test_supported_numbers_pass():
    assert nc.check("What is the fee for Grade 8?", "The Grade 8 fee is $6,250 (fees.pdf, page 2).", PAGE) == ([], [])


def test_number_not_on_page_is_reported():
    missing, wrong = nc.check("What is the fee for Grade 8?", "The Grade 8 fee is $7,100.", PAGE)
    assert missing and missing[0].startswith("7100") and wrong == []


def test_question_numbers_and_citation_pages_are_ignored():
    assert nc.check("What is the fee for Grade 8?", "It is 6,250 (fees.pdf, page 373).", PAGE) == ([], [])


def test_difference_of_supported_numbers_counts_as_checked():
    assert nc.check("How much more is Grade 8 than Grade 1?",
                    "Grade 8 is 6,250 and Grade 1 is 4,650, so it is 1,600 more.", PAGE) == ([], [])


def test_written_out_arithmetic_is_verified():
    assert nc.check("Difference?", "6,250 - 4,650 = 1,600", PAGE) == ([], [])


def test_wrong_sum_is_reported_once():
    missing, wrong = nc.check("Total?", "4650 + 6250 = 10000", PAGE)
    assert missing == [] and len(wrong) == 1 and "10900" in wrong[0]


def test_rounded_result_is_accepted():
    assert nc.calculations("4650 / 6250 = 0.74")[0][3] is True


def test_division_by_zero_is_skipped():
    assert nc.calculations("5 / 0 = 1") == []


def test_units_between_numbers_do_not_hide_the_sum():
    calc = nc.calculations("380 HV - 320 HV = 60 HV")
    assert calc and calc[0][3] is True


def test_warning_text_in_app():
    used = [{"text": PAGE, "meta": {"source": "fees.pdf", "page": 2}}]
    warn = app.number_warnings("Grade 8 fee?", "The Grade 8 fee is $17,100.", used)
    assert len(warn) == 1 and '"17,100"' in warn[0] and "cited page." in warn[0]


def test_no_warning_when_program_calculated():
    used = [{"text": PAGE, "meta": {"source": "fees.pdf", "page": 2}}]
    assert app.number_warnings("Total?", "Adding gives **99999**.\n" + app.calc_route.CALC_DONE, used) == []


def test_pretty_number():
    assert app.pretty_number("40000") == "40,000" and app.pretty_number("240 MPa") == "240 MPa"
    assert app.pretty_number("2026") == "2026"


if __name__ == "__main__":                 # runs without pytest, like the other test files
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as e:             # noqa: BLE001 - report every failure
            failed += 1
            print(f"FAIL {name}: {e!r}")
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
