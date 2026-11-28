"""Tests for school_search.py and the prompt/warning helpers in school_app.py.
Run in the rag-assistant env:  python3 test_school_search.py"""
import hashlib, re, shutil, tempfile
from pathlib import Path
import chromadb
from school_search import KnowledgeBase
import school_app as app
import school_search as ss
app.DOCS_DIR = Path(tempfile.mkdtemp())   # no original files: source lines stay plain text (links are tested in test_app_extras.py)

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else: failed += 1; print(f"  FAIL  {name}  {detail}")

def embed(texts):           # stand-in embedder: hashed bag of words (real model is used in production)
    out = []
    for t in texts:
        v = [0.0] * 128
        for w in re.findall(r"\w+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 128] += 1.0
        n = sum(x * x for x in v) ** 0.5 or 1.0
        out.append([x / n for x in v])
    return out

def meta(source, **kw):
    base = {"source": source, "type": "table_row", "page": 1, "group": "company", "revision": "", "current": "yes", "status": "verified", "flagged": 0}
    return {**base, **kw}

CH = [
 ("a1", "[HIP-STD-101_RevC.pdf | page 1 | table 2] Property Class: 8.8; Min Tensile Strength (MPa): 800; Min Yield Strength (MPa): 640", meta("HIP-STD-101_RevC.pdf", revision="C")),
 ("b1", "[HIP-STD-101_RevB_SUPERSEDED.pdf | page 1 | table 2] Property Class: 8.8; Min Tensile Strength (MPa): 800; Min Yield Strength (MPa): 600", meta("HIP-STD-101_RevB_SUPERSEDED.pdf", revision="B", current="no")),
 ("c1", "[HIP-STD-101_RevC_scan.pdf | page 1 | table 2] Property Class: 8.8; Min Tensile Strength (MPa): 800; Min Yield Strength (MPa): 840", meta("HIP-STD-101_RevC_scan.pdf", revision="C", status="unverified", flagged=1)),
 ("d1", "[Staff_Handbook.docx | page 1 | table 1 | Fees per term] Grade: Grade 6; Tuition: 5100; Total per Term: 5800", meta("Staff_Handbook.docx", group="school")),
 ("d2", "[Staff_Handbook.docx | page 1 | table 1 | Fees per term] Grade: Grade 7; Tuition: 5400; Total per Term: 6250", meta("Staff_Handbook.docx", group="school")),
 ("e1", "[HIP-STD-205_RevA.docx | page 2 | table 2] Lot Size: 281-500; Sample Size: 50; Accept (Ac): 5; Reject (Re): 6", meta("HIP-STD-205_RevA.docx", page=2, revision="A", table=2)),
 ("e0", "[HIP-STD-205_RevA.docx | page 2 | table 2] Lot Size: 151-280; Sample Size: 32; Accept (Ac): 3; Reject (Re): 4", meta("HIP-STD-205_RevA.docx", page=2, revision="A", table=2)),
 ("ew", "[HIP-STD-205_RevA.docx | page 2 | table 2]\n| Lot Size | Sample Size | Accept (Ac) | Reject (Re) |\n|---|---|---|---|\n| 151-280 | 32 | 3 | 4 |\n| 281-500 | 50 | 5 | 6 |", meta("HIP-STD-205_RevA.docx", type="table", page=2, revision="A", table=2)),
 ("e2", "[HIP-STD-205_RevA.docx | page 2 | table 2] Lot Size: 501-1200; Sample Size: 80; Accept (Ac): 7; Reject (Re): 8", meta("HIP-STD-205_RevA.docx", page=2, revision="A", table=2)),
 ("e3", "[HIP-STD-205_RevA.docx | page 2 | table 2] Lot Size: 91-150; Sample Size: 20; Accept (Ac): 2; Reject (Re): 3", meta("HIP-STD-205_RevA.docx", page=2, revision="A", table=2)),
 ("e4", "[HIP-STD-205_RevA.docx | page 2 | table 2] Lot Size: 16-25; Sample Size: 5; Accept (Ac): 0; Reject (Re): 1", meta("HIP-STD-205_RevA.docx", page=2, revision="A", table=2)),
 ("eo", "[HIP-STD-205_RevOLD.docx | page 2 | table 2] Lot Size: 501-1200; Sample Size: 100; Accept (Ac): 9; Reject (Re): 10", meta("HIP-STD-205_RevOLD.docx", page=2, revision="OLD", current="no", table=2)),
 ("g1", "[Staff_Handbook.docx | page 1 | table 3] Grade: B; Percentage Range: 70 - 79; Description: Good; Grade Points: 3.0", meta("Staff_Handbook.docx", group="school", table=3)),
 ("g2", "[Staff_Handbook.docx | page 1 | table 3] Grade: F; Percentage Range: 0 - 49; Description: Fail; Grade Points: 0.0", meta("Staff_Handbook.docx", group="school", table=3)),
 ("t1", "[HIP-STD-101_RevC.pdf | page 1 | 3 Requirements] Zinc plated bolts shall have a minimum coating thickness of 12 micrometres.", meta("HIP-STD-101_RevC.pdf", type="text", revision="C")),
]
tmp = Path(tempfile.mkdtemp())
try:
    col = chromadb.PersistentClient(path=str(tmp / "kb")).get_or_create_collection("test_kb")
    col.upsert(ids=[c[0] for c in CH], documents=[c[1] for c in CH], metadatas=[c[2] for c in CH], embeddings=embed([c[1] for c in CH]))
    kb = KnowledgeBase(col, embed)

    print("1. Search")
    ids = lambda hits: [h["id"] for h in hits]
    r = kb.search("minimum yield strength property class 8.8", 5)
    check("current verified revision found first, old revision hidden by default", r[0]["id"] == "a1" and "b1" not in ids(r), str(ids(r)))
    check("old revision appears when asked", "b1" in ids(kb.search("minimum yield strength property class 8.8", 5, include_old=True)))
    check("verified chunk ranks above near-identical flagged scan", ids(r).index("a1") < ids(r).index("c1"), str(ids(r)))
    check("unverified scan is included by default", "c1" in ids(r), str(ids(r)))
    check("verified-only drops the scan", "c1" not in ids(kb.search("minimum yield strength property class 8.8", 5, verified_only=True)))
    check("exact keyword query finds the right row", kb.search("Grade 6 total per term", 3)[0]["id"] == "d1")
    check("group filter: school only", set(h["meta"]["group"] for h in kb.search("total", 10, group="school")) == {"school"})
    check("group filter: company only", "d1" not in ids(kb.search("total", 10, group="company")))
    check("zinc coating question finds the text chunk", kb.search("minimum zinc coating thickness", 3)[0]["id"] == "t1")
    check("sample size for lot 281-500", kb.search("sample size lot of 300 units 281-500", 3)[0]["id"] == "e1")
    hits300 = kb.search("sample size lot of 300 units", 3)
    check("a retrieved table row brings the whole table with it", "ew" in ids(hits300), str(ids(hits300)))
    check("whole table contains the 281-500 row", any("281-500 | 50 | 5 | 6" in h["text"] for h in hits300 if h["id"] == "ew"))
    byid = {i: {"id": i, "text": d, "meta": m} for i, d, m in zip(kb.ids, kb.docs, kb.metas)}
    check("add_whole_tables: a lone row gets its table appended", ids(kb.add_whole_tables([byid["e0"]])) == ["e0", "ew"])
    check("add_whole_tables: no duplicate when the table is already there", ids(kb.add_whole_tables([byid["e0"], byid["ew"]])) == ["e0", "ew"])
    check("add_whole_tables: rows without a stored table are left alone", ids(kb.add_whole_tables([byid["d1"]])) == ["d1"])
    check("nothing allowed -> empty list", kb.search("anything", 5, group="nonexistent") == [])
    check("n_results respected", len(kb.search("total", 2)) == 2)
    check("groups listed", kb.groups() == ["company", "school"])
    print("1a. Reading the whole database in pages (large knowledge bases)")
    paged = ss.fetch_all(col, ["documents", "metadatas"], page=3)
    full = col.get(include=["documents", "metadatas"])
    check("paged read returns every chunk once", sorted(paged["ids"]) == sorted(full["ids"]) and len(set(paged["ids"])) == len(paged["ids"]))
    check("paged read keeps text and metadata aligned with ids", all(d == full["documents"][full["ids"].index(i)] and m == full["metadatas"][full["ids"].index(i)] for i, d, m in zip(paged["ids"], paged["documents"], paged["metadatas"])))
    check("paged read with a filter", sorted(ss.fetch_all(col, ["metadatas"], where={"group": "school"}, page=2)["ids"]) == sorted(col.get(where={"group": "school"})["ids"]))
    check("paged read of an empty selection", ss.fetch_all(col, ["metadatas"], where={"group": "nobody"})["ids"] == [])

    print("1b. Numbers inside ranges")
    check("parse_ranges reads a range cell", ss.parse_ranges(CH[8][1]) == [({"lot"}, 501.0, 1200.0)], str(ss.parse_ranges(CH[8][1])))
    check("parse_ranges handles spaces and a percentage column", ss.parse_ranges(CH[12][1]) == [({"percentage"}, 70.0, 79.0)])
    check("parse_ranges ignores plain numbers", ss.parse_ranges("[x] Grade: Grade 6; Tuition: 5100") == [])
    check("number pairs: lot of 600", ("lot", 600.0) in ss.query_numbers_near_words("For a lot of 600 M12 bolts"))
    check("number pairs: plural and comma", ("lot", 1000.0) in ss.query_numbers_near_words("lots of 1,000 units"))
    check("number pairs: 20 bolts is not the lot size", ("lot", 20.0) not in ss.query_numbers_near_words("A sample of 20 bolts is inspected from a lot of 100"))
    r600 = kb.search("For a lot of 600 M12 bolts, how many samples are inspected and how many failures may be accepted?", 6)
    check("lot of 600 finds the 501-1200 row first", ids(r600)[0] == "e2", str(ids(r600)))
    check("...and brings the whole table with it", "ew" in ids(r600), str(ids(r600)))
    check("the forced row carries a code-written range note", "600 is inside this row's range 501-1200" in r600[0].get("note", ""), str(r600[0].get("note")))
    pr = app.build_prompt("lot of 600?", r600)
    check("the note reaches the prompt header of that source", "SOURCE 1 - " in pr and "RANGE CHECK DONE BY THE PROGRAM: 600 is inside" in pr)
    check("only the matching row is annotated", sum(1 for h in r600 if h.get("note")) == 1, str([h["id"] for h in r600 if h.get("note")]))
    r2 = kb.search("How many more units must be sampled from a lot of 1000 than from a lot of 200?", 8)
    notes2 = {h["id"]: h.get("note", "") for h in r2}
    check("two lot sizes in one question: both rows found and annotated", "1000 is inside" in notes2.get("e2", "") and "200 is inside" in notes2.get("e0", ""), str(notes2))
    check("old revision's 501-1200 row is not forced in", "eo" not in ids(r600), str(ids(r600)))
    check("old revision's row appears when old revisions are requested", "eo" in ids(kb.search("lot of 600 units sample size", 8, include_old=True)))
    r100 = kb.search("A sample of 20 bolts is inspected from a lot of 100, and 3 defective bolts are found. Is the lot accepted?", 6)
    check("lot of 100 finds the 91-150 row", "e3" in ids(r100)[:2], str(ids(r100)))
    check("the 16-25 row is not forced in by the '20 bolts'", ids(r100)[0] != "e4" and "e4" not in ids(r100)[:3], str(ids(r100)))
    r6 = kb.search("What is the total fee per term for Grade 6?", 4)
    check("'Grade 6' does not drag in the 0-49 grading row", "g2" not in ids(r6)[:3], str(ids(r6)))
    check("a question without a number gets no forced rows", kb.range_rows("what is the sample size", __import__("numpy").ones(len(kb.ids), dtype=bool)) == [])
    check("verified-only still applies to range rows", all(h["meta"].get("status") == "verified" for h in kb.search("lot of 300 sample size", 5, verified_only=True)))

    col.delete(ids=["d2"]); kb.reload()
    check("reload sees deletions", "d2" not in kb.ids)

    print("2. Prompt and warnings")
    by_id = {c[0]: {"id": c[0], "text": c[1], "meta": c[2]} for c in CH}
    hits = [by_id["a1"], by_id["b1"], by_id["c1"]]      # one verified current, one old revision, one flagged scan
    p = app.build_prompt("What is the yield strength of 8.8?", hits)
    check("prompt carries the refusal sentence and the rules", app.REFUSAL in p and "EXACTLY" in p and "CURRENT" in p)
    check("headers mark current / old / unverified / flagged", all(s in p for s in ["CURRENT", "OLD REVISION", "UNVERIFIED", "FLAGGED"]))
    check("sources are numbered and carry the page", "SOURCE 1 - " in p and "page 1" in p)
    check("question is included", "What is the yield strength of 8.8?" in p)
    w = app.warnings_for(hits)
    check("warnings for scan, flagged and old revision", len(w) == 3, str(w))
    clean = [h for h in hits if h["id"] == "a1"]
    check("no warnings for a verified current source", app.warnings_for(clean) == [])
    sb = app.sources_block(hits)
    check("sources block lists revision and status tags", "rev C" in sb and "UNVERIFIED" in sb and "OLD REVISION" in sb and "FLAGGED" in sb, sb)
    check("sources de-duplicated per document page", sb.count("HIP-STD-101_RevC.pdf, page 1") == 1)

    print("2b. Sources shown under an answer")
    mixed = [{"id": "r", "text": "row", "meta": meta("report.pdf", page=132, status="unverified", flagged=1)},
             {"id": "w", "text": "whole", "meta": meta("report.pdf", type="table", page=132)},
             {"id": "o", "text": "other", "meta": meta("report.pdf", type="text", page=35)}]
    sbm = app.sources_block(mixed)
    check("a page is UNVERIFIED and FLAGGED when any of its chunks is, even if the first one is verified", "page 132 (UNVERIFIED, FLAGGED)" in sbm, sbm)
    check("a page with only verified chunks stays verified", "page 35 (verified)" in sbm)
    check("cited by SOURCE number", app.cited_hits(mixed, "The depth is 30 feet. (SOURCE 1)") == [mixed[0]])
    check("cited by document and page", app.cited_hits(mixed, "See (report.pdf, page 35).") == [mixed[2]])
    check("a page number alone, without the document name, cites nothing", app.cited_hits(mixed, "On page 35 there is a table.") == [])
    check("cited by page range", app.cited_hits([{"id": "x", "text": "t", "meta": meta("report.pdf", page="2-3")}], "report.pdf, page 2-3") != [])
    sfa = app.sources_for_answer(mixed, "It is 30 feet (SOURCE 1, report.pdf, page 132).")
    check("answer-based source list names what was used", "Sources used in this answer" in sfa and "page 132 (UNVERIFIED, FLAGGED)" in sfa, sfa)
    check("other pages are listed separately (folded away) as not used",
          "<details><summary>Also searched (not used in the answer)</summary>" in sfa and "report.pdf p.35" in sfa.split("Also searched")[-1], sfa)
    check("the used page is not repeated in the 'also searched' line", "p.132" not in sfa.split("Also searched")[-1], sfa)
    check("answer naming nothing -> closest sources, capped at 3", "Closest sources" in app.sources_for_answer(mixed + mixed, "It is 30 feet."))
    check("warning no longer calls a digital table 'scanned'", all("SCANNED" not in w for w in app.warnings_for([mixed[0]])) and "automatic check" in app.warnings_for([mixed[0]])[0])

    ev = app.evidence_block([by_id["e0"], by_id["ew"]])
    check("evidence block shows the full table", "| 281-500 | 50 | 5 | 6 |" in ev and "Evidence" in ev, ev)
    check("evidence falls back to rows when no whole table", "Grade: Grade 6" in app.evidence_block([by_id["d1"]]))
    check("no evidence block for plain text answers", app.evidence_block([by_id["t1"]]) == "")
    check("ROW label for a table row", ", ROW," in app.source_header(1, by_id["e1"]["meta"]), app.source_header(1, by_id["e1"]["meta"]))
    check("FULL TABLE label for a whole table", "FULL TABLE" in app.source_header(1, by_id["ew"]["meta"]))
    check("no label for plain text", "ROW" not in app.source_header(1, by_id["t1"]["meta"]) and "TABLE" not in app.source_header(1, by_id["t1"]["meta"]))
    check("prompt explains ROW vs FULL TABLE", "marked ROW" in p and "FULL TABLE" in p and "neighbouring row" in p)
    check("prompt tells the model about inclusive ranges and no estimating", "ranges include both ends" in p and "Never estimate" in p)

    print("2b. What staff see: no prompt jargon, evidence folded")
    hx = [{"meta": {"source": "Budget.pdf", "page": 1}}, {"meta": {"source": "Budget_scan.pdf", "page": 2}}]
    check("citation labels removed", app.clean_answer("It is 7.5 mm. (HIP-STD-101_RevC.pdf, page 1, revision C, CURRENT, SOURCE 8)", hx)
          == "It is 7.5 mm. (HIP-STD-101_RevC.pdf, page 1, revision C)")
    check("repeated 'SOURCE: SOURCE 1 - ...' line removed",
          app.clean_answer("After the 15th day. (Staff_Handbook.docx, page 1)\n\nSOURCE: SOURCE 1 - Staff_Handbook.docx, page 1, CURRENT", hx)
          == "After the 15th day. (Staff_Handbook.docx, page 1)")
    check("range-check note removed", app.clean_answer("80 (HIP-STD-600_RevC.pdf, page 2, ROW, RANGE CHECK DONE BY THE PROGRAM: 600 is inside 501-1200, CURRENT)", hx)
          == "80 (HIP-STD-600_RevC.pdf, page 2)")
    check("bare 'SOURCE 2' becomes the document and page", app.clean_answer("Q4 is 86 (SOURCE 2).", hx) == "Q4 is 86 (Budget_scan.pdf, page 2).")
    check("'SOURCE 1' in a sentence becomes the document", app.clean_answer("According to SOURCE 1, it is 98.", hx) == "According to Budget.pdf, page 1, it is 98.")
    check("unverified / flagged kept in plain words", app.clean_answer("86 (SOURCE 2, UNVERIFIED, FLAGGED).", hx) == "86 (Budget_scan.pdf, page 2, unverified, may be wrong).")
    check("capital words in a sentence are left alone", app.clean_answer("The ROW for Grade 6 is CURRENT policy.", hx) == "The ROW for Grade 6 is CURRENT policy.")
    check("echoed source header line removed", app.clean_answer("It is 2500 psi. (report2.pdf, page 585)\n\nSOURCE 1 - report2.pdf, page 585, CURRENT", hx)
          == "It is 2500 psi. (report2.pdf, page 585)")
    check("echoed chunk line removed", app.clean_answer("It is 5800. (Staff_Handbook.docx, page 1)\n[Staff_Handbook.docx | page 1 | table 1] Grade: Grade 6; Total per Term: 5800", hx)
          == "It is 5800. (Staff_Handbook.docx, page 1)")
    check("a sentence about how sources are marked is removed",
          app.clean_answer("It is 2500 psi. (report2.pdf, page 585)\n\nNote: This answer comes from the first source, which is marked CURRENT.", hx)
          == "It is 2500 psi. (report2.pdf, page 585)")
    check("'marked' in a normal sentence is kept", app.clean_answer("Lots are marked with a tag.", hx) == "Lots are marked with a tag.")
    check("an answer without jargon is unchanged", app.clean_answer("The fee is 5800 (see the table).", hx) == "The fee is 5800 (see the table).")
    check("evidence is folded and labelled", "<details><summary><b>Evidence from the documents</b>" in ev and "</details>" in ev)
    check("evidence header is readable, not [a | b]", "*report.pdf · page" in ev or " · " in ev, ev[:300])
    txt = app.evidence_block([by_id["e0"], by_id["ew"]], used=[by_id["t1"]])
    check("answer from a sentence: that sentence is the evidence, not a table", "the text this answer is based on" in txt and "| 281-500 |" not in txt, txt[:300])
    check("history parts read as text", app.message_text([{"text": "hi", "type": "text"}]) == "hi" and app.message_text("x") == "x")
    check("scope labels", app.scope_label(app.EVERYTHING) == "All documents" and app.scope_label("school") == "School")

    print("3. Screen builds")
    try:
        import gradio  # noqa
        demo = app.build_demo(lambda m, h, a, b, c: "x", ["company", "school"])
        check("the staff screen builds", demo is not None and type(demo).__name__ == "Blocks")
    except ImportError:
        print("  SKIP  gradio not installed here")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
