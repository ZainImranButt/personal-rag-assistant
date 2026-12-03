"""Tests for clickable sources (the link opens the original file at the cited page, only from documents/)
and for pausing the answering model while a document is read."""
import tempfile
from pathlib import Path

import school_app as app

TMP = Path(tempfile.mkdtemp())
(TMP / "company").mkdir()
(TMP / "company" / "Std RevC.pdf").write_bytes(b"%PDF-1.4")
(TMP / "school").mkdir()
(TMP / "school" / "Handbook.docx").write_bytes(b"PK")
(TMP / "personal_tests").mkdir()
(TMP / "personal_tests" / "Private.pdf").write_bytes(b"%PDF-1.4")
app.DOCS_DIR = TMP


def test_pdf_opens_at_page_and_spaces_are_encoded():
    link = app.page_link({"source": "Std RevC.pdf", "group": "company", "page": 4}, "Std RevC.pdf, page 4")
    assert link.startswith("[Std RevC.pdf, page 4](/gradio_api/file=") and "Std%20RevC.pdf#page=4)" in link


def test_page_range_opens_at_first_page():
    assert app.page_link({"source": "Std RevC.pdf", "group": "company", "page": "2-3"}, "x").endswith("#page=2)")


def test_wrong_group_still_finds_the_file():
    assert "company/Std%20RevC.pdf" in app.page_link({"source": "Std RevC.pdf", "group": "old", "page": 1}, "x")


def test_word_file_has_no_page_anchor():
    link = app.page_link({"source": "Handbook.docx", "group": "school", "page": 1}, "x")
    assert link.endswith("Handbook.docx)")


def test_missing_file_is_plain_text():
    assert app.page_link({"source": "Gone.pdf", "group": "school", "page": 1}, "Gone.pdf, page 1") == "Gone.pdf, page 1"


def test_personal_tests_folder_is_never_linked_by_search():
    assert app.page_link({"source": "Private.pdf", "group": "other", "page": 1}, "p") == "p"


def test_sources_block_contains_links():
    hits = [{"text": "t", "meta": {"source": "Std RevC.pdf", "group": "company", "page": 4, "status": "verified"}}]
    assert "](/gradio_api/file=" in app.sources_block(hits)


class FakeClient:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def generate(self, **kw):
        if self.fail:
            raise ConnectionError("down")
        self.calls.append(kw)
        return {"response": "OK"}


def test_pause_unloads_the_model():
    c = FakeClient()
    admin = app.AdminActions(None, None, "kb", model_client=c)
    assert admin.pause_model() is True and c.calls[-1]["keep_alive"] == 0


def test_pause_never_raises_when_server_is_down():
    assert app.AdminActions(None, None, "kb", model_client=FakeClient(fail=True)).pause_model() is False
    assert app.AdminActions(None, None, "kb").pause_model() is False


def test_resume_loads_the_model_in_background():
    import time
    c = FakeClient()
    app.AdminActions(None, None, "kb", model_client=c).resume_model()
    for _ in range(50):
        if c.calls:
            break
        time.sleep(0.02)
    assert c.calls and c.calls[-1]["keep_alive"] == app.KEEP_LOADED


def test_standalone_questions_are_not_rewritten():
    for q in ("What was the accuracy achieved by the resnet models?",
              "What was the final accuracy achieved by the resnet models?",
              "For a lot of 300 units, what sample size is required?",
              "What is the minimum yield strength for property class 8.8?"):
        assert not app.needs_rewrite(q), q


def test_follow_ups_are_rewritten():
    for q in ("What about Grade 3?", "And for the custom CNN?", "Is it the same for multiclass?", "Grade 3?",
              "How did they compare?", "Which one is newer?"):
        assert app.needs_rewrite(q), q


def test_rewrite_skips_the_model_for_standalone_questions():
    c = FakeClient()
    q = "What was the final accuracy achieved by the resnet models?"
    assert app.rewrite_query(q, [{"role": "user", "content": "x"}], c) == q and c.calls == []


def test_source_lines_and_repeated_pages_are_removed():
    a = app.clean_answer("It was 90% (FPR.pdf, page 49, page 49).\n\nSOURCE: FPR.pdf, page 49, ROW, CURRENT")
    assert a == "It was 90% (FPR.pdf, page 49)."
    assert app.clean_answer("84.1%. (FPR.pdf, page 56)\n\nSOURCES: FPR.pdf, page 56") == "84.1%. (FPR.pdf, page 56)"


def test_echoed_chunk_text_and_bracket_source_lines_are_removed():
    raw = ("Two tests are performed.\n\n[report.pdf, page 112, CURRENT]\n[report.pdf | page 112 | DESCRIPTION]\n"
           "Hull or frame mounted Class III equipment that falls within the medium weight category.\n\nSee also clause 3.")
    assert " ".join(app.clean_answer(raw).split()) == "Two tests are performed. (report.pdf, page 112) See also clause 3."


def test_bracket_line_with_program_notes_becomes_plain_citation():
    raw = "The sample size is 50.\n\n[Std.docx, page 1, revision A, ROW, RANGE CHECK DONE BY THE PROGRAM: 300 is inside, CURRENT]"
    assert app.clean_answer(raw) == "The sample size is 50.\n(Std.docx, page 1)"


def test_mixed_words_match_their_parts():
    import school_search as ss
    assert {"resnet", "50"} <= set(ss.tokenize("ResNet50")) and "resnet" in ss.tokenize("ResNet-50")
    assert "20" in ss.tokenize("M20 gland")


def test_plurals_match_singulars_but_not_other_words():
    import school_search as ss
    assert ss.tokenize("accuracies rates boxes") == ["accuracy", "rate", "box"]
    assert ss.tokenize("class status analysis series bus") == ["class", "status", "analysis", "series", "bus"]


def test_one_place_per_table_but_range_rows_and_other_pages_stay():
    import school_search as ss

    class KB(ss.KnowledgeBase):
        def __init__(self):
            self.metas = [{"source": "a.pdf", "table": 1, "type": "table_row"}, {"source": "a.pdf", "table": 1, "type": "table_row"},
                          {"source": "a.pdf", "table": 1, "type": "table"}, {"source": "a.pdf", "type": "text"},
                          {"source": "a.pdf", "table": 1, "type": "table_row"}]
            self.ids = ["r1", "r2", "t", "p", "r3"]
            self.index = {c: i for i, c in enumerate(self.ids)}
            self.wholes = {("a.pdf", 1): 2}
    kb = KB()
    assert kb.distinct(["r1", "r2", "t", "p", "r3"], 5) == ["r1", "p"]
    assert kb.distinct(["r1", "r2", "t", "p", "r3"], 5, keep={"r3"}) == ["r1", "p", "r3"]


def test_wrong_document_warning():
    class KB:
        def named_sources(self, q):
            return ["HIP-STD-205_RevA.docx", "HIP-STD-205_RevA_scan_rough.pdf"] if "205" in q else []
    hits = [{"text": "t", "meta": {"source": "HIP-STD-101_RevC.pdf", "page": 1}}]
    w = app.document_mismatch(KB(), "Who approved Revision B of HIP-STD-205?",
                              "R. Almeida approved it (HIP-STD-101_RevC.pdf, page 1).", hits)
    assert len(w) == 1 and w[0].count("HIP-STD-205") == 2 and "HIP-STD-101" in w[0]   # named once in each sentence
    ok = [{"text": "t", "meta": {"source": "HIP-STD-205_RevA.docx", "page": 1}}]
    assert app.document_mismatch(KB(), "What AQL does HIP-STD-205 give?", "1.0% (HIP-STD-205_RevA.docx, page 1)", ok) == []
    assert app.document_mismatch(KB(), "What is the AQL?", "1.0% (HIP-STD-101_RevC.pdf, page 1)", hits) == []


def test_follow_up_prompt_keeps_typed_words():
    assert app.prompt_question("Grade 6 fee?", "Grade 6 fee?") == "Grade 6 fee?"
    q = app.prompt_question("And for Grade 3?", "What is the total fee per term for Grade 3?")
    assert q.startswith("What is the total fee per term for Grade 3?") and '"And for Grade 3?"' in q
    assert app.needs_rewrite("How is Procedure IV different?")


def test_examples_from_file_or_built_in():
    f = TMP / "examples.txt"
    f.write_text("# questions for the welcome screen\nWhen is the staff meeting?\n\nWhat is the bus fee?\n")
    assert app.load_examples(f) == ["When is the staff meeting?", "What is the bus fee?"]
    assert app.load_examples(TMP / "missing.txt") == app.EXAMPLES


def test_documents_are_known_by_their_code():
    import school_search as ss
    head = "[report3.pdf | page {p} | Scope | INCH-POUND MIL-STD-167-1A 2 November 2005 SUPERSEDING MIL-STD-167-1(SHIPS) 1974]"
    docs = [head.format(p=p) + " see MIL-STD-167-2 for propulsion" if p == 1 else head.format(p=p) + " text" for p in range(1, 6)]
    metas = [{"page": p} for p in range(1, 6)]
    assert ss.document_codes(docs, metas) == ("MIL-STD-167-1A",)          # not the superseded one, not the cited one
    running = [f"[r2.pdf | page {p} | MIL-STD-810H METHOD 500.6 | DEPARTMENT OF DEFENSE] text" if p % 2 else
               f"[r2.pdf | page {p} | Scope | DEPARTMENT OF DEFENSE] text" for p in range(1, 9)]
    running[1] += " see MIL-HDBK-310"                                       # cited once: not this document's code
    assert ss.document_codes(running, [{"page": p} for p in range(1, 9)]) == ("MIL-STD-810H",)
    even = [f"[x.pdf | page {p} | Scope | Report] compares MIL-A-100 and MIL-B-200" for p in range(1, 5)]
    assert ss.document_codes(even, [{"page": p} for p in range(1, 5)]) == ()   # no code clearly dominates
    assert ss.document_codes(["[a.pdf | page 1 | x | Staff Handbook] text"], [{"page": 1}]) == ()


def test_mixed_documents_warning_names_the_codes():
    hits = [{"text": "t", "meta": {"source": "report2.pdf", "page": 1026}}, {"text": "t", "meta": {"source": "report3.pdf", "page": 22}}]

    class KB:
        doc_codes = {"report3.pdf": ("MIL-STD-167-1A",), "report2.pdf": ("MIL-STD-810H",)}

        def named_sources(self, q):
            return ["report3.pdf"] if "167-1a" in q.lower() else []
    w = app.document_mismatch(KB(), "Factors as per MIL-STD-167-1A?", "a (report2.pdf, page 1026); b (report3.pdf, page 22)", hits)
    assert len(w) == 1 and w[0].startswith("Part of this answer comes from **MIL-STD-810H (report2.pdf)**")
    assert app.document_mismatch(KB(), "Factors as per MIL-STD-167-1A?", "b (report3.pdf, page 22)", hits) == []


def test_source_number_and_page_are_not_repeated():
    hits = [{"text": "t", "meta": {"source": "report3.pdf", "page": 21}}]
    assert app.clean_answer("Integrity affected (SOURCE 1, page 21).", hits) == "Integrity affected (report3.pdf, page 21)."

def test_codes_written_with_spaces_years_or_bodies_are_found():
    import school_search as ss
    text = ("This plan meets ISO 9001:2015 and EN ISO 14001. Bolts to ASTM A325, welding to BS EN 1090-2. "
            "Tested per MIL-STD 810H, see TABLE 3, METHOD 528 and FIGURE 24. Grade 5 fees in Q1 2026, CLASS 10.9 bolts.")
    found = ss.find_codes(text)
    for code in ("ISO 9001:2015", "EN ISO 14001", "ASTM A325", "BS EN 1090-2", "MIL-STD 810H"):
        assert any(code in f for f in found), (code, found)
    assert not any(w in " ".join(found) for w in ("TABLE", "METHOD", "FIGURE", "Grade", "CLASS", "Q1"))
    assert not ss.find_codes("Grade 5 fees in Q1 2026")
    assert ss.find_codes("MIL-STD-167-1A 2 November 2005 SUPERSEDING MIL-STD-167-1(SHIPS)") == {"MIL-STD-167-1A"}


def test_a_code_is_matched_however_it_is_typed():
    import school_search as ss
    codes = ("ISO 9001:2015", "MIL-STD-167-1A", "ASTM A325", "BS EN 1090-2", "EN ISO 14001", "IEC 60068-2-6")

    def named(q):
        return [c for c in codes if any(ss.name_in_words(n, ss.tokenize(q)) for n in ss.code_names(c))]
    assert named("as per MIL STD 167 1A") == ["MIL-STD-167-1A"]            # no dashes
    assert named("per milstd1671a?") == ["MIL-STD-167-1A"]                 # run together
    assert named("what does iso 9001 require?") == ["ISO 9001:2015"]       # without the year
    assert named("EN 1090-2 welding class?") == ["BS EN 1090-2"]           # without the national body
    assert named("iso 14001 audits") == ["EN ISO 14001"]
    assert named("what does MIL-STD-167-2 say?") == []                     # a different part is not a match
    assert named("ISO 9002 scope") == [] and named("iec 60068-2-27 shock") == []


def test_a_code_with_spaces_in_odd_places_is_still_matched():
    import school_search as ss
    codes = ("MIL-STD-1325A", "MIL-DTL-901E", "MIL-STD-167-1A")

    def named(q):
        words, runs = ss.tokenize(q), ss.joined_runs(q)
        return [c for c in codes if any(ss.name_in_words(n, words) or (len(n) == 1 and n[0] in runs) for n in ss.code_names(c))]
    assert named("mil std 132 5A requirements") == ["MIL-STD-1325A"]
    assert named("MIL-DTL-901 E grade A") == ["MIL-DTL-901E"]
    assert named("milstd 1325a") == ["MIL-STD-1325A"]
    assert named("std 13 table") == [] and named("MIL-STD-167-2 limits") == []   # part of a code is not the code

def test_thinking_models_are_asked_to_answer_directly():
    import types
    class Client:
        def __init__(self, caps=None, fail=False):
            self.caps, self.fail, self.sent = caps, fail, []
        def show(self, model):
            if self.fail:
                raise ConnectionError("no show")
            return types.SimpleNamespace(capabilities=self.caps)
        def generate(self, **kw):
            self.sent.append(kw)
            return {"response": "ok"}
    app._THINKS.clear()
    c = Client(["completion", "thinking"]); app.ask_model(c, model="qwen-x", prompt="p")
    assert c.sent[-1].get("think") is False                       # thinking model: reasoning switched off
    c = Client(["completion"]); app.ask_model(c, model="llama-x", prompt="p")
    assert "think" not in c.sent[-1]                              # ordinary model: nothing added
    c = Client(fail=True); app.ask_model(c, model="old-x", prompt="p")
    assert "think" not in c.sent[-1]                              # Ollama cannot say: left as it is
    c = Client(["thinking"]); app.ask_model(c, model="qwen-x", prompt="p", think=True)
    assert c.sent[-1]["think"] is True                            # an explicit choice is kept
    assert app.trim_answer("<think>\nlet me see\n</think>\n\nANSWER: 42 (a.pdf, page 1)") == "42 (a.pdf, page 1)"
    assert app.trim_answer("42 (a.pdf, page 1)") == "42 (a.pdf, page 1)"



if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as e:             # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {e!r}")
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)

