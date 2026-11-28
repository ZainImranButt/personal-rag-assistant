"""Tests for admin_docs.py (the admin's Manage documents tab). Run in the rag-assistant env:  python3 test_admin_docs.py"""
import json, shutil, sys, tempfile
from pathlib import Path
import chromadb
import admin_docs as ad

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else: failed += 1; print(f"  FAIL  {name}  {detail}")

def pkg(source, status="verified", current="yes", **extra):
    stem = Path(source).stem.replace("-", "_")
    chunks = [{"id": f"{stem}-p1-x{i}", "text": f"[{source} | page 1] Part {i} of {source}.",
               "meta": {"source": source, "group": "school", "revision": "", "current": current, "page": 1, "type": "text",
                        "status": status, "flagged": 0}} for i in range(3)]
    return {"source": source, "sha256": "x", "group": "school", "revision": "", "current": current, "scan_suspected": False,
            "approved": False, "n_tables": 0, "chunks": chunks, "issues": [], "notes": [], "converter_warnings": [], **extra}

tmp = Path(tempfile.mkdtemp())
try:
    print("1. Saving uploads")
    up = tmp / "upload.pdf"; up.write_bytes(b"%PDF one")
    docs = tmp / "documents"
    dest, note = ad.save_upload(up, "Fee Policy 2026 (final).pdf", "School", docs)
    check("saved under documents/<group>/ with a safe name", dest == docs / "school" / "Fee_Policy_2026_final.pdf" and dest.read_bytes() == b"%PDF one", str(dest))
    dest2, note2 = ad.save_upload(up, "Fee Policy 2026 (final).pdf", "School", docs)
    check("the same file again: kept, nothing moved", dest2 == dest and "already" in note2)
    up2 = tmp / "upload2.pdf"; up2.write_bytes(b"%PDF two")
    dest3, note3 = ad.save_upload(up2, "Fee Policy 2026 (final).pdf", "School", docs)
    kept = list((docs / "_replaced").rglob("*.pdf"))
    check("a different file with the same name: the old one is moved, never deleted", dest3.read_bytes() == b"%PDF two" and len(kept) == 1 and kept[0].read_bytes() == b"%PDF one", note3)
    try:
        ad.save_upload(up, "virus.exe", "school", docs); ok = False
    except ValueError:
        ok = True
    check("unsupported file types are refused", ok)
    try:
        ad.save_upload(up, "a.pdf", "personal_tests", docs); ok = False
    except ValueError:
        ok = True
    check("the personal_tests folder can never be used", ok)
    check("staging file name follows convert_docs.py", ad.staging_file("documents/school/HIP-STD-101_RevC.pdf", tmp).name == "HIP_STD_101_RevC.json")

    print("2. Running the converter (a stand-in script, same calling convention)")
    fake = tmp / "fake_convert.py"
    fake.write_text("import sys\nprint('Converting', sys.argv[1], sys.argv[2:])\nprint('Loading weights: 100%')\nprint('done')\n")
    seen = []
    ok, out = ad.convert(dest, "school", superseded=True, on_line=seen.append, python=sys.executable, script=fake)
    check("converter runs, progress lines are passed on", ok and seen[0].startswith("Converting") and "done" in seen)
    check("group, --force and --superseded are passed", "'--group', 'school', '--force', '--superseded'" in out, out)
    check("noise lines (model loading) are hidden", not any("Loading weights" in l for l in seen))
    bad = tmp / "fail.py"; bad.write_text("import sys\nprint('boom'); sys.exit(1)\n")
    ok, out = ad.convert(dest, "school", python=sys.executable, script=bad)
    check("a failing conversion is reported, not raised", not ok and "boom" in out)
    ok, out = ad.convert(dest, "school", python=str(tmp / "no_python_here"), script=fake)
    check("a missing environment gives a plain message", not ok and "doc-convert" in out, out)

    print("3. Review in plain words")
    v, md = ad.review(pkg("Clean.docx"))
    check("clean digital document: ok", v == "ok" and "all checks passed" in md)
    v, md = ad.review(pkg("Mixed.pdf", ocr_pages=[4, 5], poor_ocr_pages=[]))
    check("pictures on some pages: check them", v == "check" and "Pages **4-5**" in md, md)
    v, md = ad.review(pkg("Bad.pdf", ocr_pages=[3, 4, 5], poor_ocr_pages=[4, 5]))
    check("poor scan: rescan advised", v == "poor" and "300 dpi" in md, md)
    v, md = ad.review(pkg("Scan.pdf", status="unverified", scan_suspected=True))
    check("scanned document: compare with paper, then Mark as checked", v == "check" and "Mark as checked" in md and "3 part(s)" in md, md)
    v, md = ad.review(pkg("T.pdf", issues=[{"severity": "error", "table": 1, "page": 2, "row": 3, "message": "Row 'X': values add up to 10 but 'Total' says 12."}]))
    check("a failed table check is listed", v == "check" and "add up to 10" in md)
    v, md = ad.review(pkg("Old.pdf", current="no"))
    check("an old revision is said so", "old revision" in md)

    print("4. Knowledge base: publish, list, approve, old revision, remove, backup")
    kb = tmp / "kb_test"; staging = tmp / "staging"; staging.mkdir()
    coll = chromadb.PersistentClient(path=str(kb)).get_or_create_collection("test_kb")
    embed = lambda texts: [[float(len(t)), 1.0, 0.5] for t in texts]
    for p in (pkg("Fee_Policy.docx"), pkg("Scan.pdf", status="unverified", scan_suspected=True), pkg("HIP-STD-101_RevB.pdf")):
        f = staging / (Path(p["source"]).stem.replace("-", "_") + ".json"); f.write_text(json.dumps(p))
        src, n = ad.publish(f, coll, embed)
    check("publish stores the parts", coll.count() == 9 and n == 3)
    ad.publish(staging / "Fee_Policy.json", coll, embed)
    check("publishing the same document again does not duplicate it", coll.count() == 9)
    rows = {r["document"]: r for r in ad.documents(coll)}
    check("document list: one row per document with unchecked counts",
          len(rows) == 3 and rows["Scan.pdf"]["unchecked"] == 3 and rows["Fee_Policy.docx"]["unchecked"] == 0, str(rows))
    n = ad.approve("Scan.pdf", coll, staging)
    rows = {r["document"]: r for r in ad.documents(coll)}
    check("mark as checked: all parts verified, and remembered in staging", n == 3 and rows["Scan.pdf"]["unchecked"] == 0
          and json.loads((staging / "Scan.json").read_text())["approved"] is True)
    ad.supersede("HIP-STD-101_RevB.pdf", coll, staging)
    rows = {r["document"]: r for r in ad.documents(coll)}
    check("mark as old revision", rows["HIP-STD-101_RevB.pdf"]["current"] == "no"
          and json.loads((staging / "HIP_STD_101_RevB.json").read_text())["current"] == "no")
    b = ad.backup(kb, tmp / "backups")
    check("backup copies the whole knowledge base", b is not None and (b / "chroma.sqlite3").exists())
    check("backup of a missing folder: nothing, no error", ad.backup(tmp / "nope", tmp / "backups") is None)
    n = ad.remove("Fee_Policy.docx", coll)
    check("remove takes the document out of the search", n == 3 and coll.count() == 6 and "Fee_Policy.docx" not in {r["document"] for r in ad.documents(coll)})
    check("...but its converted copy stays on disk (it can be added again)", (staging / "Fee_Policy.json").exists())

    print("5. Groups: new names and renaming")
    check("a typed group name becomes a safe folder name", ad.clean_group("  Year 7 Exams! ") == "year_7_exams")
    for bad in ("", "  ", "!!!", "Personal_Tests", "_replaced", "Everything", "all"):
        try:
            ad.clean_group(bad); ok = False
        except ValueError:
            ok = True
        check(f"group name {bad!r} is refused", ok)
    dest, _ = ad.save_upload(up, "Exam Rules.pdf", "Year 7 Exams", docs)
    check("an upload into a new group makes its folder", dest == docs / "year_7_exams" / "Exam_Rules.pdf")
    (docs / "school" / "Scan.pdf").write_bytes(b"%PDF scan")
    coll.update(ids=[f"HIP_STD_101_RevB-p1-x{i}" for i in range(3)],
                metadatas=[{**m, "group": "company"} for m in coll.get(ids=[f"HIP_STD_101_RevB-p1-x{i}" for i in range(3)])["metadatas"]])
    check("groups in the knowledge base", ad.groups_in(coll) == ["company", "school"], str(ad.groups_in(coll)))
    for old, new, why in (("company", "school", "an existing group"), ("nope", "x", "a missing group"),
                          ("school", "School", "the same name"), ("school", "personal_tests", "a reserved name")):
        try:
            ad.rename_group(old, new, coll, staging, docs); ok = False
        except ValueError:
            ok = True
        check(f"rename refused: {why}", ok)
    (docs / "busy").mkdir(); (docs / "busy" / "x.pdf").write_bytes(b"x")
    try:
        ad.rename_group("school", "busy", coll, staging, docs); ok = False
    except ValueError:
        ok = True
    check("rename refused: the new folder already holds files (nothing is overwritten)", ok and (docs / "school").is_dir())
    check("...and a refused rename changed nothing", ad.groups_in(coll) == ["company", "school"])
    (docs / "primary").mkdir()                  # an empty folder of that name is fine
    name, n, npk, note = ad.rename_group("school", "Primary", coll, staging, docs)
    check("rename: every part of the group is relabelled", name == "primary" and n == 3 and ad.groups_in(coll) == ["company", "primary"], str((n, ad.groups_in(coll))))
    sp = json.loads((staging / "Scan.json").read_text())
    check("rename: the converted copies follow", npk == 2 and sp["group"] == "primary" and all(c["meta"]["group"] == "primary" for c in sp["chunks"]), str(npk))
    check("rename: the folder is moved with its files, nothing lost",
          not (docs / "school").exists() and (docs / "primary" / "Scan.pdf").read_bytes() == b"%PDF scan"
          and (docs / "primary" / "Fee_Policy_2026_final.pdf").exists(), note)
    check("rename: other groups are untouched", json.loads((staging / "HIP_STD_101_RevB.json").read_text())["group"] == "school"
          and {m["group"] for m in coll.get(where={"source": "HIP-STD-101_RevB.pdf"})["metadatas"]} == {"company"})
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
