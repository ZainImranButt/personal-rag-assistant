"""Tests for convert_docs.py using fake Docling documents. Run in the doc-convert env:  python3 test_convert_docs.py"""
from types import SimpleNamespace as NS
import pandas as pd
import convert_docs as cd

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else: failed += 1; print(f"  FAIL  {name}  {detail}")

def text(label, t, page=1): return NS(label=NS(value=label), text=t, prov=[NS(page_no=page)])
def table(df, page=1, caption=""):
    return NS(prov=[NS(page_no=page)], export_to_dataframe=lambda doc=None: df, caption_text=lambda doc: caption)

import json
_b = json.load(open("ground_truth/budget_quarterly.json"))
_rows = [[str(c) for c in r] for r in _b["rows"]]
for _r in _rows:
    if _r[0] == "Administration":
        _r[4] = "86"                      # the real mild-scan misread (98 read as 86)
budget = pd.DataFrame(_rows, columns=_b["header"])

doc = NS(texts=[text("section_header", "1 Scope"), text("text", "This standard specifies bolts."), text("page_footer", "Page 1"),
                text("section_header", "2 Requirements", 2), text("text", "Bolts shall be steel. " * 80, 2)],
         tables=[table(budget, 2, "Table 1: Budget")])

print("1. Names")
check("revision C", cd.revision_of("HIP-STD-101_RevC.pdf") == "C")
check("revision B superseded", cd.revision_of("HIP-STD-101_RevB_SUPERSEDED.pdf") == "B")
check("no revision", cd.revision_of("Annual_Budget_2026.pdf") == "" and cd.revision_of("reviewed_doc.pdf") == "")

print("2. Text splitting")
parts = cd.split_text("Word " * 1000)
check("long text splits, each piece <= 800", len(parts) > 5 and all(len(p) <= 800 for p in parts), str([len(p) for p in parts][:5]))
check("short text stays whole", cd.split_text("Hello there.") == ["Hello there."])
check("text without spaces still terminates", len(cd.split_text("x" * 3000)) >= 3)

print("3. Package from a fake digital document")
pkg = cd.build_package(doc, "HIP-STD-101_RevC.pdf", "abc", "company", False, False)
types = [c["meta"]["type"] for c in pkg["chunks"]]
check("text, table_row and table chunks exist", {"text", "table_row", "table"} <= set(types), str(set(types)))
tx = [c for c in pkg["chunks"] if c["meta"]["type"] == "text"]
check("heading and page in text context", "[HIP-STD-101_RevC.pdf | page 1 | 1 Scope]" in tx[0]["text"], tx[0]["text"][:90])
check("page footer skipped", not any("Page 1" in c["text"] for c in tx))
check("long section cut into several chunks", len([c for c in tx if c["meta"]["page"] == 2]) >= 2)
check("ids unique", len({c["id"] for c in pkg["chunks"]}) == len(pkg["chunks"]))
check("metadata has source/type/page/group/status/flagged/current/revision",
      all({"source", "type", "page", "group", "status", "flagged", "current", "revision"} <= set(c["meta"]) for c in pkg["chunks"]))
check("table error found (Administration row 86)", any(i["severity"] == "error" and "Administration" in i["message"] for i in pkg["issues"]), str(pkg["issues"]))
rows = [c for c in pkg["chunks"] if c["meta"]["type"] == "table_row"]
admin = [c for c in rows if "Administration" in c["text"]][0]
clean_row = [c for c in rows if "Teaching Salaries" in c["text"]][0]
check("flagged row marked, clean row not", admin["meta"]["flagged"] == 1 and clean_row["meta"]["flagged"] == 0)
check("table with issues is unverified, text stays verified", admin["meta"]["status"] == "unverified" and tx[0]["meta"]["status"] == "verified")
check("current/revision set", pkg["current"] == "yes" and pkg["revision"] == "C")
check("same input -> same ids", [c["id"] for c in pkg["chunks"]] == [c["id"] for c in cd.build_package(doc, "HIP-STD-101_RevC.pdf", "abc", "company", False, False)["chunks"]])

print("4. Scans and superseded")
sc = cd.build_package(doc, "Scan.pdf", "abc", "school", False, True)
check("scan: every chunk unverified", all(c["meta"]["status"] == "unverified" for c in sc["chunks"]))
old = cd.build_package(doc, "HIP-STD-101_RevB_SUPERSEDED.pdf", "abc", "company", True, False)
check("superseded: every chunk current=no", all(c["meta"]["current"] == "no" for c in old["chunks"]))
clean_doc = NS(texts=[text("text", "Fees are due.")], tables=[table(pd.DataFrame([["A", "1", "2", "3"], ["B", "2", "3", "5"]], columns=["x", "p", "q", "Total"]))])
ok = cd.build_package(clean_doc, "ok.docx", "d", "school", False, False)
check("clean digital file: no issues, all verified", not ok["issues"] and all(c["meta"]["status"] == "verified" for c in ok["chunks"]), str(ok["issues"]))

print("5. Messy converter output gets cleaned before chunking")
messy = pd.DataFrame([["**Grade 1A**", "", "21", "12", "33"], ["**Grade 1B**", "", "11", "22", "33"], ["Grade 1", "C", "15", "14", "29"]],
                     columns=["Class", "Section", "Boys", "Girls", "Total"])
m = cd.build_package(NS(texts=[], tables=[table(messy)]), "m.pdf", "d", "school", False, False)
rowtxt = [c["text"] for c in m["chunks"] if c["meta"]["type"] == "table_row"]
check("merged label split and ** removed in the stored text", "Class: Grade 1; Section: A" in rowtxt[0], rowtxt[0])
check("cleanup is reported", any("Split merged" in n for n in m["notes"]), str(m["notes"]))


print("6. The two real problems: table split over pages, and a two-row header")
_e = json.load(open("ground_truth/budget_enrolment.json"))
_er = [[str(c) for c in r] for r in _e["rows"]]
part1 = pd.DataFrame(_er[:20], columns=_e["header"]); part2 = pd.DataFrame(_er[20:], columns=_e["header"])
leave = pd.DataFrame([["Staff Category", "Entitled", "Max Carry-over", "Full Pay", "Half Pay", "Days per Year"], ["Teaching staff", "30", "10", "12", "6", "8"],
                      ["Senior teaching staff", "35", "12", "15", "8", "8"], ["Administrative staff", "24", "6", "10", "5", "10"]],
                     columns=["Staff Category", "Annual Leave (days)", "Annual Leave (days)", "Sick Leave (days)", "Sick Leave (days)", "Casual Leave"])
sp = cd.build_package(NS(texts=[], tables=[table(leave, 1, "Leave"), table(part1, 2, "Enrolment"), table(part2, 3)]), "Budget.pdf", "d", "school", False, False)
check("3 raw tables become 2 (continuation joined)", sp["n_tables"] == 2, str(sp["n_tables"]))
check("no false issues on a correct digital document", not sp["issues"], str(sp["issues"]))
check("page range shown as 2-3 in the chunk text", any("page 2-3" in c["text"] for c in sp["chunks"]))
check("every table chunk verified", all(c["meta"]["status"] == "verified" for c in sp["chunks"]), str(set(c["meta"]["status"] for c in sp["chunks"])))
check("joins and header folding are reported", any("Joined the continuation" in n for n in sp["notes"]) and any("Second header row" in n for n in sp["notes"]), str(sp["notes"]))
check("all enrolment rows present", len([c for c in sp["chunks"] if c["meta"]["type"] == "table_row" and "Boys:" in c["text"]]) == len(_er))
check("ids still unique", len({c["id"] for c in sp["chunks"]}) == len(sp["chunks"]))

print("7. Contents tables and converter warnings")
LF = pd.DataFrame([["FIGURE 13.", "Standard mounting platform for testing equipment on the MWSM. ..............", "79"],
                   ["FIGURE 14.", "Section details of standard mounting platform. ..................", "82"]], columns=["FIGURE", "col2", "PAGE"])
cdoc = NS(texts=[text("section_header", "LIST OF FIGURES", 8)], tables=[table(LF, 8, ""), table(budget, 9, "Table 1: Budget")])
cp = cd.build_package(cdoc, "report.pdf", "x", "random", False, False, ["100 of 851 pdf cells were dropped from the table"])
lines = [c for c in cp["chunks"] if "| contents]" in c["text"]]
check("contents table becomes clean text lines", len(lines) == 2 and all(c["meta"]["type"] == "text" for c in lines), str([c["text"] for c in cp["chunks"]][:4]))
check("the page the figure is on is in the text", "(printed page number 79 in the document, not the PDF page counter)" in lines[0]["text"])
check("contents table raises no data warnings", not [i for i in cp["issues"] if i["page"] == "8"], str(cp["issues"]))
check("the real data table after it is still processed", any(c["meta"]["type"] == "table_row" for c in cp["chunks"]))
check("a note says what was done", any("contents or list" in n for n in cp["notes"]), str(cp["notes"]))
check("table count still counts it", cp["n_tables"] == 2)
check("converter warnings are stored", cp["converter_warnings"] == ["100 of 851 pdf cells were dropped from the table"])
check("default is no converter warnings", cd.build_package(doc, "a.pdf", "y", "g", False, False)["converter_warnings"] == [])
import io, contextlib, logging
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    cd.report(cp)
check("the report prints the converter warning", "CONVERTER WARNING" in buf.getvalue() and "dropped" in buf.getvalue())
col = cd.WarningCollector()
lg = logging.getLogger("docling.test"); lg.addHandler(col); lg.propagate = False
lg.warning("100 of 851 pdf cells matched neither a row nor a column band and were dropped from the table")
lg.warning("100 of 851 pdf cells matched neither a row nor a column band and were dropped from the table")
lg.warning("Skipping page separator extraction on page 125")
lg.warning("Discarding the 1x2 structure predicted for table 23")
check("collector keeps lost-content warnings once and ignores the rest", len(col.important()) == 2 and all("Skipping" not in m for m in col.important()), str(col.important()))

print("8. Big PDFs converted in parts")
import tempfile
from pathlib import Path
from docling_core.types.doc import DoclingDocument, DocItemLabel, ProvenanceItem, BoundingBox, Size

def real_doc(pages, skip_first=False):
    d = DoclingDocument(name="report2")
    for k in pages:
        if skip_first and k == pages[0]:
            continue
        d.add_page(page_no=k, size=Size(width=600, height=800))
        if k == 1:
            d.add_text(label=DocItemLabel.TITLE, text="MIL-STD-810H Test Method Standard",
                       prov=ProvenanceItem(page_no=k, bbox=BoundingBox(l=0, t=0, r=10, b=10), charspan=(0, 5)))
        d.add_text(label=DocItemLabel.TEXT, text=f"Sentence written on page {k}.",
                   prov=ProvenanceItem(page_no=k, bbox=BoundingBox(l=0, t=0, r=10, b=10), charspan=(0, 5)))
    return d

class FakeConverter:
    def __init__(self, broken_start=None):
        self.calls, self.broken_start = [], broken_start
    def convert(self, source, page_range=None):
        self.calls.append(page_range)
        s, e = page_range
        return NS(document=real_doc(list(range(s, e + 1)), skip_first=(s == self.broken_start)))

old_staging = cd.STAGING
with tempfile.TemporaryDirectory() as tmp:
    cd.STAGING = Path(tmp)
    f = Path("documents/random/report2.pdf")
    conv = FakeConverter()
    big = cd.convert_in_parts(conv, f, "abc123def4567890", 50, 120)
    check("120 pages -> parts 1-50, 51-100, 101-120", conv.calls == [(1, 50), (51, 100), (101, 120)], str(conv.calls))
    check("joined document keeps every real page number", sorted(big.pages) == list(range(1, 121)))
    check("text keeps its real page", [t.prov[0].page_no for t in big.texts if "page 101." in t.text] == [101])
    folder = cd.parts_folder(f, "abc123def4567890", 50)
    check("each part is saved as it finishes", sorted(p.name for p in folder.glob("*.json")) ==
          ["pages_00001-00050.json", "pages_00051-00100.json", "pages_00101-00120.json"])
    check("no half-written part files left", not list(folder.glob("*.partial")))
    pkg = cd.build_package(big, "report2.pdf", "abc", "random", False, False)
    pages = {c["meta"]["page"] for c in pkg["chunks"]}
    check("chunks carry pages from every part", {1, 50, 51, 120} <= pages, str(sorted(pages)[:10]))
    check("document title (page 1) reaches chunks from the last part",
          all("MIL-STD-810H" in c["text"] for c in pkg["chunks"] if c["meta"]["page"] == 120))

    (folder / "pages_00101-00120.json").unlink()      # as if the PC froze during the last part
    conv2 = FakeConverter()
    again = cd.convert_in_parts(conv2, f, "abc123def4567890", 50, 120)
    check("re-running converts only the missing part", conv2.calls == [(101, 120)], str(conv2.calls))
    check("and the result is the same", sorted(again.pages) == list(range(1, 121)))
    check("a changed file gets a fresh parts folder", cd.parts_folder(f, "ffff00000000aaaa", 50) != folder)

    try:
        cd.convert_in_parts(FakeConverter(broken_start=51), f, "0000brokenpart00", 50, 120)
        check("a part missing its first page is refused (page numbers would shift)", False)
    except RuntimeError as e:
        check("a part missing its first page is refused (page numbers would shift)", "page numbers" in str(e), str(e))
cd.STAGING = old_staging

print("9. OCR text inside a digital PDF is marked unverified, poor OCR is flagged")
check("page metadata '16-17' -> both pages", cd.pages_of("16-17") == [16, 17] and cd.pages_of(5) == [5] and cd.pages_of("x") == [])
check("page list shortened", cd.page_ranges([3, 4, 5, 9]) == "3-5, 9" and "more page(s)" in cd.page_ranges(list(range(1, 100, 2))))
check("numbers and ligatures compare equal", cd.words_of("Total 1,000 ﬁxings") == ["total", "1000", "fixings"])

def chunk(cid, text, page, status="verified"):
    return {"id": cid, "text": f"[report2.pdf | page {page} | Heading] {text}", "meta": {"type": "text", "page": page, "status": status, "flagged": 0}}

layer = {1: (set(cd.words_of("The bolt length tolerance is 0.43 mm for all M10 bolts in this standard.")), False),
         2: (set(), True),                                                    # scanned page
         3: (set(cd.words_of("Table 528.1-I Vibratory displacement")), False)}  # printed caption, table is a picture
chunks = [chunk("a", "The bolt length tolerance is 0.43 mm for all M10 bolts.", 1),
          chunk("b", "Anything at all on a scanned page.", 2),
          chunk("c", "Frcqucucy eauge (11z): 6 1o 25; Table siagle aimplitude (tch): C.020±0.004", 3),
          chunk("d", "Table 528.1-I Vibratory displacement", 3),
          {"id": "e", "text": "[report2.pdf | page 3 | contents] Scope (printed page number 79 in the document, not the PDF page counter)",
           "meta": {"type": "text", "page": 3, "status": "verified", "flagged": 0}}]
layer[3] = (layer[3][0] | {"scope"}, False)
hit = cd.mark_ocr_chunks(chunks, layer)
st = {c["id"]: c["meta"]["status"] for c in chunks}
check("printed text stays verified", st["a"] == "verified" and st["d"] == "verified", str(st))
check("chunk on a scanned page -> unverified", st["b"] == "unverified")
check("OCR'd table on a digital page -> unverified", st["c"] == "unverified")
check("words our own code adds do not count as OCR", st["e"] == "verified", str(st))
check("only the OCR'd chunks are returned", sorted(c["id"] for c in hit) == ["b", "c"])
check("header text is ignored (it repeats headings from other pages)",
      cd.mark_ocr_chunks([chunk("h", "The bolt length tolerance is 0.43 mm.", 1)], {1: (set(cd.words_of("the bolt length tolerance is 0.43 mm")), False)}) == [])

good = "The test item shall be secured to the vibration table and vibrated at frequencies from the lowest to the highest value in each direction for the required time " * 2
bad = "The testita allbe ileatad tiem Hz diseete hqune trval aapludes dou Tale paapls eeptan euc tasaal saeoslsecuienoeats moog sbow ths best notuacovered csplocatory vbroton Theetoue trequeazies wtei taese sespouse procain"
check("readable English scores high", cd.readability(good) > 0.9, str(cd.readability(good)))
check("garbled OCR scores low", cd.readability(bad) < cd.POOR_READABILITY, str(cd.readability(bad)))
check("too few words are not graded", cd.readability("Frcqucucy eauge 6 1o 25") is None)
ocr = [chunk("g", good, 7, "unverified"), chunk("x", bad, 8, "unverified"), chunk("y", "C.020±0.004", 8, "unverified")]
scores, poor = cd.grade_ocr(ocr)
check("poor page found", poor == [8], str(scores))
check("every chunk on the poor page is flagged, readable OCR is not",
      [c["meta"]["flagged"] for c in ocr] == [0, 1, 1], str([c["meta"]["flagged"] for c in ocr]))

def tiny_pdf(path):
    """3 pages: 1 printed text; 2 a full-page picture with an invisible OCR layer (what scanners make);
    3 printed text plus a small picture. Built by hand so the test needs no PDF library."""
    img = b"\xff" * 30                               # 10x1 RGB, white
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>"]
    res = "<< /Font << /F1 6 0 R >> /XObject << /Im1 7 0 R >> >>"
    for n in (8, 9, 10):
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources {res} /Contents {n} 0 R >>")
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    streams = {7: (b"<< /Type /XObject /Subtype /Image /Width 10 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 30 >>", img),
               8: (None, b"BT /F1 12 Tf 50 700 Td (The bolt length tolerance is 0.43 mm) Tj ET"),
               9: (None, b"q 600 0 0 800 0 0 cm /Im1 Do Q BT 3 Tr /F1 12 Tf 50 700 Td (Scanned policy text read by a scanner) Tj ET"),
               10: (None, b"BT /F1 12 Tf 50 700 Td (Table 1 Fees) Tj ET q 200 0 0 100 50 500 cm /Im1 Do Q")}
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, o in enumerate(objs, start=1):
        offsets.append(len(out)); out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    for n in (7, 8, 9, 10):
        head, data = streams[n]
        offsets.append(len(out))
        head = head or f"<< /Length {len(data)} >>".encode()
        out += f"{n} 0 obj\n".encode() + head + b"\nstream\n" + data + b"\nendstream\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(offsets) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(offsets) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    Path(path).write_bytes(bytes(out))

with tempfile.TemporaryDirectory() as tmp:
    pdf = Path(tmp) / "mixed.pdf"
    tiny_pdf(pdf)
    lay = cd.read_text_layer(pdf)
    check("real PDF: printed page has its words, not a scan", "tolerance" in lay[1][0] and lay[1][1] is False, str(lay[1]))
    check("real PDF: full-page picture with invisible text = scan", lay[2][1] is True, str(lay[2]))
    check("real PDF: small picture on a printed page is not a scan", lay[3][1] is False)
    pkg = {"chunks": [chunk("p1", "The bolt length tolerance is 0.43 mm", 1), chunk("p2", "Scanned policy text read by a scanner", 2),
                      chunk("p3", "Grade 6: 5800; Grade 7: 6250", 3)], "notes": [], "scan_suspected": False}
    cd.check_ocr(pkg, pdf)
    st = [c["meta"]["status"] for c in pkg["chunks"]]
    check("check_ocr: printed verified, scanner-OCR layer unverified, picture table unverified",
          st == ["verified", "unverified", "unverified"], str(st))
    check("check_ocr records the OCR pages", pkg["ocr_pages"] == [2, 3], str(pkg["ocr_pages"]))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cd.report({**pkg, "source": "mixed.pdf", "group": "g", "revision": "", "current": "yes", "n_tables": 0, "issues": []})
    check("report tells the admin which pages were OCR'd", "READ BY OCR" in buf.getvalue() and "2-3" in buf.getvalue(), buf.getvalue())

    broken = {"chunks": [chunk("z", "x", 1)], "notes": [], "scan_suspected": False}
    cd.check_ocr(broken, Path(tmp) / "missing.pdf")
    check("unreadable text layer -> everything unverified (safe side)", broken["chunks"][0]["meta"]["status"] == "unverified" and broken["notes"])
    docx = {"chunks": [chunk("w", "x", 1)], "notes": [], "scan_suspected": False}
    cd.check_ocr(docx, Path(tmp) / "a.docx")
    check("Word files are not checked (they have no OCR)", docx["chunks"][0]["meta"]["status"] == "verified")

print("10. Tables Docling left without a title get one (caption, 'Table ...' line, or section heading)")
from docling_core.types.doc import TableData, TableCell

def prov(page):
    return ProvenanceItem(page_no=page, bbox=BoundingBox(l=0, t=0, r=10, b=10), charspan=(0, 1))

def tdata(rows):
    cells = [TableCell(start_row_offset_idx=r, end_row_offset_idx=r + 1, start_col_offset_idx=c, end_col_offset_idx=c + 1,
                       text=v, column_header=(r == 0)) for r, row in enumerate(rows) for c, v in enumerate(row)]
    return TableData(num_rows=len(rows), num_cols=len(rows[0]), table_cells=cells)

TOL = [["Parameter", "Tolerance"], ["Test time duration", "± 5% of stated duration"], ["Frequency sweep rate", "± 10% of stated rate"]]
d = DoclingDocument(name="titles")
for p in (1, 2, 3, 4, 5):
    d.add_page(page_no=p, size=Size(width=600, height=800))
d.add_heading("4.2 Test tolerances", prov=prov(1))
d.add_text(label=DocItemLabel.CAPTION, text="Table 514.8-II. Random Vibration Test Tolerances.", prov=prov(1))   # caption NOT linked
d.add_text(label=DocItemLabel.TEXT, text="Specific tolerances for all random vibration tests.", prov=prov(1))
t_random = d.add_table(data=tdata(TOL), prov=prov(1))
d.add_heading("Table 514.8-III. Sinusoidal Vibration Test Tolerances.", prov=prov(2))                    # title labelled as heading
t_sine = d.add_table(data=tdata(TOL), prov=prov(2))
d.add_heading("3. Fee structure", prov=prov(3))
t_fees = d.add_table(data=tdata([["Grade", "Fee"], ["Grade 6", "5800"]]), prov=prov(3))                    # no title anywhere
t_below = d.add_table(data=tdata([["Item", "Qty"], ["Bolt", "4"]]), prov=prov(4))
d.add_text(label=DocItemLabel.CAPTION, text="Table 7. Parts list", prov=prov(4))                           # title printed BELOW
cap = d.add_text(label=DocItemLabel.CAPTION, text="Table 8. Linked by Docling", prov=prov(5))
t_linked = d.add_table(data=tdata([["A", "B"], ["1", "2"]]), prov=prov(5), caption=cap)
tt_ = cd.table_titles(d)
check("unlinked caption before the table is used", tt_[t_random.self_ref][0] == "Table 514.8-II. Random Vibration Test Tolerances.", tt_[t_random.self_ref][0])
check("'Table ...' line labelled as a heading is used", tt_[t_sine.self_ref][0].startswith("Table 514.8-III"), tt_[t_sine.self_ref][0])
check("no title: the section heading gives context", tt_[t_fees.self_ref][0] == "3. Fee structure", tt_[t_fees.self_ref][0])
check("title printed below the table is found", tt_[t_below.self_ref][0] == "Table 7. Parts list", tt_[t_below.self_ref][0])
check("caption and 'Table' lines are strong titles, a heading is not",
      tt_[t_random.self_ref][1] and tt_[t_sine.self_ref][1] and tt_[t_below.self_ref][1] and not tt_[t_fees.self_ref][1])
check("a caption is not reused for the next table", tt_[t_fees.self_ref][0] != tt_[t_random.self_ref][0])
pk = cd.build_package(d, "report2.pdf", "x", "random", False, False)
rows = [c["text"] for c in pk["chunks"] if c["meta"]["type"] == "table_row" and "Test time duration" in c["text"]]
check("the two identical rows now say which table they are from",
      len(rows) == 2 and "Random Vibration" in rows[0] and "Sinusoidal Vibration" in rows[1], str(rows))
check("a caption Docling DID link is kept as it is",
      any("Table 8. Linked by Docling" in c["text"] for c in pk["chunks"] if c["meta"]["type"] == "table"))
check("fake documents without reading order still work", cd.table_titles(NS(texts=[], tables=[])) == {})

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
