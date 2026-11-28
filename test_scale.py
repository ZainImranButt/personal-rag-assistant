"""Tests for the scale-rehearsal pieces: make_corpus.py, the search changes that came out of it
(tokenizer, named-document search, range preference), the document title in chunk headers,
evaluate.py --retrieval-only and publish_docs.py --staging.
Run in the rag-assistant env:  python3 test_scale.py"""
import hashlib, json, re, shutil, subprocess, sys, tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
import chromadb
import convert_docs as cd
import evaluate as ev
import make_corpus as mc
import publish_docs as pdocs
import school_search as ss

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else: failed += 1; print(f"  FAIL  {name}  {detail}")

def embed(texts):       # stand-in embedder (hashed bag of words); the real model runs on the school PC
    out = []
    for t in texts:
        v = np.zeros(256)
        for w in ss.tokenize(t):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
        out.append((v / (np.linalg.norm(v) or 1)).tolist())
    return out

tmp = Path(tempfile.mkdtemp())
try:
    print("1. Tokenizer and document names")
    check("underscore splits words", ss.tokenize("HIP-STD-101_RevC.pdf") == ["hip", "std", "101", "revc", "pdf"], str(ss.tokenize("HIP-STD-101_RevC.pdf")))
    check("question and file name now share the token 101", "101" in ss.tokenize("What is in HIP-STD-101?") and "101" in ss.tokenize("[HIP-STD-101_RevC.pdf | page 1]"))
    check("decimal still splits (existing behaviour)", ss.tokenize("8.4") == ["8", "4"])
    n = ss.doc_name_tokens
    check("name ends at the document number", n("HIP-STD-101_RevC.pdf") == ("hip", "std", "101"))
    check("description after the number is dropped", n("HIP-DS-301_ZincPlatedHexBolt.pdf") == ("hip", "ds", "301"))
    check("revision/superseded tags are not part of the name", n("HIP-STD-101_RevB_SUPERSEDED.pdf") == ("hip", "std", "101"))
    check("name without a number keeps all words", n("Staff_Handbook.docx") == ("staff", "handbook"))
    check("school policy name stops at the year", n("Evening_Attendance_Policy_2024.docx") == ("evening", "attendance", "policy", "2024"))
    check("one-word names are not trusted", n("report.pdf") == () and n("Handbook_RevA.pdf") == ())
    w = lambda q: ss.tokenize(q)
    check("name in question", ss.name_in_words(("hip", "std", "120"), w("what is in HIP-STD-120?")))
    check("a lot size equal to another document's number does not name it",
          not ss.name_in_words(("hip", "std", "120"), w("Under HIP-STD-121 (Black Oxide Washer), what applies to a lot of 120 units?")))
    check("one extra word inside the name is allowed", ss.name_in_words(("evening", "attendance", "policy", "2024"), w("Evening School Attendance Policy 2024")))
    check("wrong order is not a match", not ss.name_in_words(("hip", "std", "120"), w("120 std hip")))

    print("2. Document title goes into every chunk header")
    def T(label, t, page=1): return NS(label=NS(value=label), text=t, prov=[NS(page_no=page)])
    def TB(df, page, cap): return NS(prov=[NS(page_no=page)], export_to_dataframe=lambda doc=None: df, caption_text=lambda doc: cap)
    df1 = pd.DataFrame([["M8", "8.4"], ["M10", "9.0"]], columns=["Size", "Head Height"])
    df2 = pd.DataFrame([["4.6", "410"], ["8.8", "830"]], columns=["Class", "Tensile"])
    doc = NS(texts=[T("title", "HIP-STD-101 Zinc Plated Hex Bolt Specification"), T("text", "Bolts shall be zinc plated.")],
             tables=[TB(df1, 1, "Table 1 - Dimensions"), TB(df2, 2, "Revision history")])
    pkg = cd.build_package(doc, "HIP-STD-101_RevC.pdf", "x", "company", False, False)
    rows = [c for c in pkg["chunks"] if c["meta"]["type"] == "table_row"]
    check("every table row names the document", rows and all("Zinc Plated Hex Bolt Specification" in c["text"] for c in rows))
    check("title is not replaced by the last table's caption (regression)", not any(c["text"].split("]")[0].endswith("| Revision history") and "Table 1" in c["text"] for c in rows))
    check("table 1 keeps its own caption", any("Table 1 - Dimensions | HIP-STD-101 Zinc" in c["text"] for c in rows))
    check("text chunks name the document", all("Zinc Plated Hex Bolt Specification" in c["text"] for c in pkg["chunks"] if c["meta"]["type"] == "text" and "shall be zinc" in c["text"]))
    check("no title -> header unchanged", "|  |" not in cd.build_package(NS(texts=[T("text", "Hello there.")], tables=[]), "a.pdf", "x", "g", False, False)["chunks"][0]["text"])
    check("falls back to the first heading", cd.document_title(NS(texts=[T("section_header", "Leave Policy")])) == "Leave Policy")
    check("a title deep in the document is ignored", cd.document_title(NS(texts=[T("title", "Appendix", page=9)])) == "")
    check("very long title is cut", len(cd.document_title(NS(texts=[T("title", "x " * 200)]))) <= 90)

    print("3. Corpus generator")
    a = mc.build(tmp / "a", 12, 6, 6, seed=3); b = mc.build(tmp / "b", 12, 6, 6, seed=3)
    check("same seed gives the same questions", json.dumps(a.gold) == json.dumps(b.gold))
    check("another seed gives different values", json.dumps(mc.build(tmp / "c", 12, 6, 6, seed=4).gold) != json.dumps(a.gold))
    pk = dict(a.packages)
    allchunks = [c for _, p in a.packages for c in p["chunks"]]
    check("chunk ids are unique across all documents", len({c["id"] for c in allchunks}) == len(allchunks))
    check("gold ids are unique", len({g["id"] for g in a.gold}) == len(a.gold))
    check("gold questions are unique", len({g["question"] for g in a.gold}) == len(a.gold))
    check("every table passed validation (nothing flagged or unverified)", all(c["meta"]["status"] == "verified" and c["meta"]["flagged"] == 0 for c in allchunks))
    titles = [re.search(r"\| (HIP-STD-\d+ .*?) Specification\]", p["chunks"][0]["text"]) for _, p in a.packages if p["source"].startswith("HIP-STD") and p["current"] == "yes"]
    names = [m.group(1).split(" ", 1)[1].lower() for m in titles if m]
    check("no product name is contained in another product's name (by-name questions are unambiguous)",
          len(names) > 5 and not any(x != y and x in y for x in names for y in names), str([(x, y) for x in names for y in names if x != y and x in y][:2]))
    check("numbers never collide with the real files", not any(re.search(r"HIP-(STD-(101|205)|DS-310)\b", p["source"]) for _, p in a.packages))
    check("old revisions exist and are marked not current", any(p["current"] == "no" for _, p in a.packages) and any(p["current"] == "yes" for _, p in a.packages))
    forbidden = re.compile(r"uniform|salary|\bprice|supplier|delivery|warranty", re.I)
    check("refusal topics appear in no document", not any(forbidden.search(c["text"]) for c in allchunks))
    srcs = {p["source"]: p for _, p in a.packages}
    ok_src = all(g["source"] in srcs and srcs[g["source"]]["current"] == "yes" for g in a.gold if g["type"] != "unnamed")
    check("every question points at a current document", ok_src)
    def locatable(g):
        return ev.find_rank(g, [{"meta": {"source": g["source"]}, "text": c["text"]} for c in srcs[g["source"]]["chunks"]]) is not None
    answerable = [g for g in a.gold if g["type"] not in ("refusal", "unnamed")]
    check("every question's answer is really in its document (one chunk holds all 'locate' words)", all(locatable(g) for g in answerable),
          str([g["id"] for g in answerable if not locatable(g)][:5]))
    check("every must_contain value is in its document", all(all(ev.token_found(t, ev.norm(" ".join(c["text"] for c in srcs[g["source"]]["chunks"]))) for t in g["must_contain"] if not t.startswith("re:")) for g in a.gold))
    rev = [g for g in a.gold if g["type"] == "revision"]
    check("revision questions warn on the old value, which differs", rev and all(g["warn_if_contains"][0] not in g["must_contain"] for g in rev))
    check("old value really is in the superseded document", all(any(ev.token_found(g["warn_if_contains"][0], ev.norm(c["text"])) for p in a.packages if p[1]["current"] == "no" and p[1]["source"].startswith(g["source"].split("_")[0]) for c in p[1]["chunks"]) for g in rev))
    check("question styles present", {g["type"] for g in a.gold} >= {"lookup", "range", "revision", "by_name", "keyword", "policy", "refusal"})
    # superseded files get the old revision tag; the pair share a name
    olds = [p for _, p in a.packages if p["current"] == "no" and p["source"].startswith("HIP-STD")]
    check("old standards are named like the real ones (_SUPERSEDED)", all("SUPERSEDED" in p["source"] for p in olds))

    print("4. Search over the generated corpus (stand-in embedder)")
    col = pdocs.get_collection(str(tmp / "kb"))
    for _, p in a.packages:
        pdocs.publish(p, col, embed)
    kb = ss.KnowledgeBase(col, embed)
    check("the collection holds every chunk", col.count() == len(allchunks))
    res = ev.retrieval_run(kb, a.gold, 10)
    rate = sum(r["passed"] for r in res if r["type"] != "unnamed") / len([r for r in res if r["type"] != "unnamed"])
    check(f"right row of right document found for >=98% of {len(res)} questions", rate >= 0.98, f"{rate:.3f}  failed: {[r['id'] for r in res if not r['passed']][:6]}")
    unnamed = [r for r in res if r["type"] == "unnamed"]
    check("refusal questions are skipped (nothing to find)", len(res) == len(answerable) + len(unnamed))
    old_src = next(p["source"] for _, p in a.packages if p["current"] == "no" and p["source"].startswith("HIP-STD"))
    old_no = old_src.split("_")[0]
    kb_old = kb.search(f"{old_no} minimum yield strength property class", 10, None, True, True)
    check("old revisions are found when the app is told to include them", any(h["meta"]["source"] == old_src for h in kb_old), str([h["meta"]["source"] for h in kb_old][:4]))
    kb_cur = kb.search(f"{old_no} minimum yield strength property class", 10, None, False, True)
    check("...and not otherwise (the current revision is found instead)", not any(h["meta"]["source"] == old_src for h in kb_cur) and kb_cur[0]["meta"]["source"].startswith(old_no))
    cur_only = kb.search("minimum yield strength property class", 10, None, False, True)
    check("default search never returns a superseded document", not any(h["meta"]["current"] == "no" for h in cur_only))
    named = a.gold[0]
    top = kb.search(named["question"], 10, None, False, True)
    check("a question naming a document ranks it first", top[0]["meta"]["source"] == named["source"], top[0]["meta"]["source"])

    print("4b. FastBM25 gives the same scores as rank_bm25, and is faster")
    from rank_bm25 import BM25Okapi
    import time as _t
    corpus = [ss.tokenize(d) for d in kb.docs]
    ref, fast = BM25Okapi(corpus), kb.bm25
    qs = [g["question"] for g in a.gold[:40]] + ["the", "zzzunknownword", "hip std 401 hip hip", ""]
    same = all(np.allclose(ref.get_scores(ss.tokenize(q)), fast.get_scores(ss.tokenize(q)), rtol=1e-9, atol=1e-9) for q in qs)
    check("scores equal rank_bm25's for 44 queries (incl. repeated, unknown and empty)", same)
    t0 = _t.time(); [ref.get_scores(ss.tokenize(q)) for q in qs]; t_ref = _t.time() - t0
    t0 = _t.time(); [fast.get_scores(ss.tokenize(q)) for q in qs]; t_fast = _t.time() - t0
    check("and at least 3x faster", t_fast * 3 < t_ref, f"{t_ref:.3f}s vs {t_fast:.3f}s")
    check("filter mask is cached between searches", kb._mask(None, False, True) is kb._mask(None, False, True))
    check("empty corpus works", ss.FastBM25([]).get_scores(["a"]).shape == (0,))

    print("4c. 'Several documents could answer this' warning")
    named = [r for r in res if r["type"] != "unnamed"]
    check("unnamed questions exist in the generated set", len(unnamed) >= 10, str(len(unnamed)))
    check("at least 80% of questions that name no document get the warning", sum(r["passed"] for r in unnamed) >= 0.8 * len(unnamed), f"{sum(r['passed'] for r in unnamed)}/{len(unnamed)}")
    check("at most 3% of questions that name their document/product get it (false alarms)", sum(1 for r in named if r["notice"]) <= 0.03 * len(named), f"{sum(1 for r in named if r['notice'])}/{len(named)}")
    comp = [r["complete"] for r in unnamed if r.get("complete")]
    check("the lists are complete (every different value and every document) for >=90% of unnamed questions",
          comp and sum(c["ok"] for c in comp) >= 0.9 * len(comp), str([c for c in comp if not c["ok"]][:2]))
    import school_app as app2
    row = lambda text: {"text": text, "meta": {"type": "table_row"}}
    desc = lambda text, q: app2.describe_lookalike(text["text"], text["meta"], q)
    dims = row("[A.pdf | page 1 | table 1 | cap | Title] Size: M12; Thread Pitch (mm): 1.75; Head Width AF (mm): 19; Head Height (mm): 7.5; Length Tolerance (+/- mm): 0.37")
    check("shows the row's first cell and only the column the question asks for", desc(dims, "What is the head height of size M12?") == "Size: M12; Head Height (mm): 7.5", desc(dims, "What is the head height of size M12?"))
    samp = row("[A.pdf | page 2 | table 3] Lot Size: 1201-3200; Sample Size: 125; Accept (Ac): 8; Reject (Re): 9")
    d = desc(samp, "What sample size and accept number apply to a lot of 2500 units?")
    check("sampling row shows lot range, sample size and accept number but not reject", "Sample Size: 125" in d and "Accept (Ac): 8" in d and "Lot Size: 1201-3200" in d and "Reject" not in d, d)
    check("no column named in the question -> the whole row", desc(dims, "tell me about M12") == "Size: M12; Thread Pitch (mm): 1.75; Head Width AF (mm): 19; Head Height (mm): 7.5; Length Tolerance (+/- mm): 0.37")
    check("a sentence is shown as it is", desc({"text": "[A.docx | page 1 | Policy] Fees are due. A late charge applies after the 8th day.", "meta": {"type": "text"}}, "late charge?") == "Fees are due. A late charge applies after the 8th day.")
    class K:      # the few things lookalike_block reads
        docs = [dims["text"], dims["text"].replace("7.5", "7.2"), dims["text"].replace("7.5", "7.2"), dims["text"]]
        metas = [{"type": "table_row"}] * 4
    block = app2.lookalike_block(K, [("HIP-STD-401_RevA.pdf", 0), ("HIP-STD-402_RevC.pdf", 1), ("HIP-STD-403_RevA.pdf", 2), ("HIP-STD-404_RevA.pdf", 3)], "head height of size M12")
    lines = block.strip().splitlines()
    check("block groups documents by value, most common first, and counts them", "(4 found)" in lines[0] and len(lines) == 3 and "Head Height (mm): 7.2" in lines[1] and "HIP-STD-402, HIP-STD-403" in lines[1] and "Head Height (mm): 7.5" in lines[2], block)
    many = app2.lookalike_block(K, [(f"HIP-STD-{400 + n}_RevA.pdf", 0) for n in range(9)], "head height of size M12", show_docs=4)
    check("long document lists are cut with 'and N more'", "and 5 more" in many, many)
    k_bad = type("K2", (), {"docs": [f"[A.pdf] Size: M{n}; Head Height (mm): {n}.0" for n in range(12)], "metas": [{"type": "table_row"}] * 12})
    cut = app2.lookalike_block(k_bad, [("A_%d.pdf" % n, n) for n in range(12)], "head height", max_groups=8)
    check("more than 8 different values -> 'and N more different values'", "and 4 more different values" in cut, cut)
    q_named = next(g for g in a.gold if g["type"] == "lookup")
    h_named = kb.search(q_named["question"], 10, None, False, True)
    check("a question that names the document never gets it", kb.ambiguous_documents(q_named["question"], h_named) == [])
    q_un = next(r["question"] for r in unnamed if r["passed"])
    h_un = kb.search(q_un, 10, None, False, True)
    docs = kb.ambiguous_documents(q_un, h_un)
    check("the warning lists different documents, best first", len(docs) >= 2 and len(set(docs)) == len(docs) and docs[0] == h_un[0]["meta"]["source"], str(docs))
    other = docs[1]
    check("it starts from the document the answer cited", kb.ambiguous_documents(q_un, h_un, other)[0] == other)
    sh = lambda text, typ="table_row": {"text": text, "meta": {"type": typ}}
    check("look-alike rows have the same shape whatever the numbers and the document",
          ss.chunk_shape(sh("[A.pdf | page 1 | table 1] Size: M8; Head Height: 8.4")) == ss.chunk_shape(sh("[B.pdf | page 2 | table 3] Size: M12; Head Height: 7.5")))
    whole = {"text": "[A.pdf | page 1 | table 1] | Size | Head Height |\n|---|---|\n| M8 | 8.4 |\n| M10 | 9.0 |", "meta": {"type": "table"}}
    check("a whole table and a row of another document with the same columns are look-alikes",
          ss.chunk_shape(whole) == ss.chunk_shape(sh("[B.pdf | page 2 | table 3] Size: M12; Head Height: 7.5")))
    check("a table with other columns is not", ss.chunk_shape(whole) != ss.chunk_shape(sh("[B.pdf] Class: 8.8; Tensile: 800")))
    check("different kinds of row do not", ss.chunk_shape(sh("[A.pdf] Size: M8; Head Height: 8.4")) != ss.chunk_shape(sh("[A.pdf] Class: 8.8; Tensile: 800")))
    check("an old and a current revision of ONE document are not two documents",
          kb.doc_names.get("HIP-STD-401_RevA.pdf") is None or kb.doc_names["HIP-STD-401_RevA.pdf"] == ss.doc_name_tokens("HIP-STD-401_RevB_SUPERSEDED.pdf"))
    import school_app as _app
    check("short names: standards by number, policies by words", _app.short_name("HIP-STD-461_RevA.pdf") == "HIP-STD-461" and _app.short_name("Primary_Fees_Policy_2024.docx") == "Primary Fees Policy 2024")

    print("5. Range rows: the document the question names comes first")
    lot_q = next(g for g in a.gold if g["type"] == "range")
    hits = kb.search(lot_q["question"], 10, None, False, True)
    check("sampling row of the named document is among the first hits", ev.find_rank(lot_q, hits) is not None and ev.find_rank(lot_q, hits) <= 3, str(ev.find_rank(lot_q, hits)))

    print("6. find_rank")
    item = {"source": "A.pdf", "must_contain": ["80"], "locate": ["501-1200", "80"]}
    mk = lambda src, text: {"meta": {"source": src}, "text": text}
    check("right document and row -> rank", ev.find_rank(item, [mk("B.pdf", "501-1200 80"), mk("A.pdf", "Lot: 501-1200; Sample: 80")]) == 2)
    check("right words in the WRONG document -> not found", ev.find_rank(item, [mk("B.pdf", "501-1200 80")]) is None)
    check("words split over two chunks -> not found", ev.find_rank(item, [mk("A.pdf", "501-1200"), mk("A.pdf", "80")]) is None)
    check("no locate -> must_contain is used", ev.find_rank({"source": "A.pdf", "must_contain": ["7"]}, [mk("A.pdf", "accept 7")]) == 1)
    check("a number inside a longer number does not count", ev.find_rank({"source": "A.pdf", "must_contain": ["80"]}, [mk("A.pdf", "sample 180")]) is None)

    print("6b. --sample")
    s1 = ev.select(a.gold, sample=40, seed=2); s2 = ev.select(a.gold, sample=40, seed=2); s3 = ev.select(a.gold, sample=40, seed=3)
    check("same seed gives the same sample", [g["id"] for g in s1] == [g["id"] for g in s2])
    check("another seed gives another sample", [g["id"] for g in s1] != [g["id"] for g in s3])
    check("sample is about the requested size and mixes the types", 30 <= len(s1) <= 55 and len({g["type"] for g in s1}) >= 5, f"{len(s1)} {sorted({g['type'] for g in s1})}")
    check("sample bigger than the file returns everything", len(ev.select(a.gold, sample=10 ** 6)) == len(a.gold))

    print("7. publish_docs.py --staging / --kb-dir")
    stage = tmp / "stg"; stage.mkdir()
    pkg_small = {"source": "HIP-STD-999_RevA.pdf", "group": "company", "revision": "A", "current": "yes", "approved": False,
                 "chunks": [{"id": "z1", "text": "[HIP-STD-999_RevA.pdf | page 1] Size: M8; Head Height: 8.4",
                             "meta": {"source": "HIP-STD-999_RevA.pdf", "type": "table_row", "page": 1, "group": "company", "revision": "A", "current": "yes", "status": "verified", "flagged": 0}}]}
    (stage / "HIP_STD_999_RevA.json").write_text(json.dumps(pkg_small))
    kbdir = tmp / "kb2"
    code = subprocess.run([sys.executable, "-c", "import publish_docs as p, sys; p.default_embedder = lambda: (lambda t: [[1.0] + [0.0] * 31 for _ in t]); sys.argv = ['x', '--staging', %r, '--kb-dir', %r]; p.main()" % (str(stage), str(kbdir))],
                          capture_output=True, text=True, cwd=str(Path(__file__).parent))
    check("publish --staging runs", code.returncode == 0, code.stderr[-300:] + code.stdout[-200:])
    check("it published into the chosen database", pdocs.get_collection(str(kbdir)).count() == 1)
    miss = subprocess.run([sys.executable, "-c", "import publish_docs as p, sys; sys.argv = ['x', '--staging', %r, '--kb-dir', %r]; p.main()" % (str(tmp / "nope"), str(tmp / "kb3"))],
                          capture_output=True, text=True, cwd=str(Path(__file__).parent))
    check("an empty/missing staging folder gives a clear message", "Nothing in" in (miss.stderr + miss.stdout), miss.stderr[-200:])
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
