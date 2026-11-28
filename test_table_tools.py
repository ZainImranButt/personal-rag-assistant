"""Tests for table_tools.py. Run:  python3 test_table_tools.py ground_truth"""
import sys, json, glob, copy
import pandas as pd
import table_tools as tt

GT = sys.argv[1] if len(sys.argv) > 1 else "ground_truth"
tables = {}
for f in sorted(glob.glob(f"{GT}/*.json")):
    t = json.load(open(f))
    tables[t["table"]] = t
passed = failed = 0

def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1; print(f"  PASS  {name}")
    else:
        failed += 1; print(f"  FAIL  {name}  {detail}")

def frame(name, edit=None):
    t = copy.deepcopy(tables[name]); rows = t["rows"]
    if edit: edit(rows)
    return pd.DataFrame(rows, columns=t["header"])

print("1. Clean tables must produce NO issues and NO notes (no false alarms)")
for name in tables:
    df, notes, issues = tt.process_table(frame(name))
    check(name, not issues and not notes, f"notes={notes} issues={[i['message'] for i in issues]}")

print("2. Cell cleaning")
check("bold markers removed", tt.clean_cell("**169**") == "169")
check("space inside module code joined", tt.clean_cell("7COM1018- 0206") == "7COM1018-0206")
check("range with spaces untouched", tt.clean_cell("90 - 100") == "90 - 100")
check("date untouched", tt.clean_cell("2025-01-20") == "2025-01-20")
check("number parsing", tt.to_number("1,200") == 1200 and tt.to_number("(5)") == -5 and tt.to_number("IP68") is None)

print("3. Merged labels and typos (seen in real converter output)")
raw = pd.DataFrame([["Grade 1A", "", 21, 12, 33], ["Grade 1B", "", 11, 22, 33], ["Grade 1", "C", 15, 14, 29],
                    ["Grade 1D", "", 14, 13, 27]], columns=["Class", "Section", "Boys", "Girls", "Total"])
df, notes, issues = tt.process_table(raw)
check("Grade 1A split", list(df.iloc[0, :2]) == ["Grade 1", "A"] and list(df.iloc[3, :2]) == ["Grade 1", "D"], str(df))
check("already-split row left alone", list(df.iloc[2, :2]) == ["Grade 1", "C"])
trans = pd.DataFrame({"Sitting": ["1st"] * 6 + ["1sl"], "Module": list("abcdefg"), "Grade": [92, 92, 92, 74, 74, 74, 70]})
df, notes, _ = tt.process_table(trans)
check("'1sl' repaired to '1st' and reported", df["Sitting"].iloc[6] == "1st" and len(notes) == 1, str(notes))
g10 = pd.DataFrame({"Class": ["Grade 1"] * 3 + ["Grade 10"], "Boys": ["a", "b", "c", "d"]})
check("'Grade 10' not 'corrected' to 'Grade 1'", tt.process_table(g10)[0]["Class"].iloc[3] == "Grade 10")
check("numbers never auto-corrected", list(df["Grade"]) == ["92", "92", "92", "74", "74", "74", "70"])

print("4. Known real OCR errors must be FLAGGED")
def admin_q4(rows):  # mild scan misread: Q4 98 -> 86
    for r in rows:
        if r[0] == "Administration": r[4] = 86
df, _, iss = tt.process_table(frame("budget_quarterly", admin_q4))
check("budget row 'Administration' flagged", any("Administration" in i["message"] and i["severity"] == "error" for i in iss), str(iss))
def admin_q1(rows):  # rough scan misread: Q1 95 -> 56
    for r in rows:
        if r[0] == "Administration": r[1] = 56
df, _, iss = tt.process_table(frame("budget_quarterly", admin_q1))
check("budget Q1 misread also flagged", any("Administration" in i["message"] for i in iss))
def bad_total_row(rows): rows[-1][3] = 561 + 5
df, _, iss = tt.process_table(frame("budget_enrolment", bad_total_row))
check("enrolment Total row mismatch flagged", any("Total row" in i["message"] for i in iss), str(iss))
def bad_fee(rows): rows[2][1] = 4800    # Grade 3 tuition misread
df, _, iss = tt.process_table(frame("handbook_fees", bad_fee))
check("fees row that no longer adds up flagged", any("Grade 3" in i["message"] for i in iss), str(iss))
def merged(rows):  # '5 7' / '6 8' columns merged by OCR
    rows[-1][2], rows[-1][3] = "5 7", "6 8"
df, _, iss = tt.process_table(frame("std205_sampling", merged))
check("merged accept/reject cells flagged", len(iss) >= 1, str(iss))
def glued(rows): rows[0][4] = "100Continuous"
df, _, iss = tt.process_table(frame("ds310_specs", glued))
check("'100Continuous' flagged", any("100Continuous" in i["message"] for i in iss), str(iss))
def bad_re(rows): rows[7][3] = "5"      # reject number not accept+1
df, _, iss = tt.process_table(frame("std205_sampling", bad_re))
check("reject != accept+1 flagged", any("accept number" in i["message"] for i in iss), str(iss))
def ects(rows): pass
tr = pd.DataFrame({"Module": ["a", "b"], "Awarded Credits": [15, 30], "ECTS": [7.5, 16]})
check("ECTS rule flags 16 vs 30/2", any("ECTS" in i["message"] for i in tt.process_table(tr)[2]))

print("5. Known limits (documented, not hidden)")
def sign(rows): rows[0][2] = "40"       # '-40' read as '40'
_, _, iss = tt.process_table(frame("ds310_specs", sign))
print(f"  INFO  lost minus sign '-40' -> '40' flagged: {bool(iss)}  (expected False: needs human review of scans)")
def plausible(rows): rows[7][2], rows[7][3] = "3", "4"   # 5/6 misread as 3/4: still looks valid
_, _, iss = tt.process_table(frame("std205_sampling", plausible))
print(f"  INFO  plausible-looking wrong accept/reject (3,4 instead of 5,6) flagged: {bool(iss)}  (expected False)")

print("6. Chunks")
df, _, iss = tt.process_table(frame("handbook_fees"))
ch = tt.make_chunks(df, "Staff_Handbook.docx", 1, 1, group="school", title="Fees per term")
ids = [c[0] for c in ch]
check("one chunk per row + whole table", len(ch) == len(df) + 1, str(len(ch)))
row6 = [c for c in ch if c[0].endswith("-r5")][0]
check("row sentence has doc, page, header and value", all(s in row6[1] for s in ["Staff_Handbook.docx", "page 1", "Grade: Grade 6", "Total per Term: 5800"]), row6[1])
check("metadata complete", row6[2]["group"] == "school" and row6[2]["status"] == "unverified" and row6[2]["kind"] == "table_row")
check("ids stable across runs", ids == [c[0] for c in tt.make_chunks(df, "Staff_Handbook.docx", 1, 1, group="school")])
check("ids unique", len(set(ids)) == len(ids))


print("7. Two-row headers (seen in the real handbook output)")
leave = pd.DataFrame([["Staff Category", "Entitled", "Max Carry-over", "Full Pay", "Half Pay", "Days per Year"],
                      ["Teaching staff", 30, 10, 12, 6, 8], ["Senior teaching staff", 35, 12, 15, 8, 8],
                      ["Administrative staff", 24, 6, 10, 5, 10], ["Support staff", 21, 5, 8, 4, 10]],
                     columns=["Staff Category", "Annual Leave (days)", "Annual Leave (days)", "Sick Leave (days)", "Sick Leave (days)", "Casual Leave"])
df, notes, iss = tt.process_table(leave)
check("duplicate column names tolerated", len(df) == 4 and df.shape[1] == 6, str(df.shape))
check("header row folded into names", list(df.columns) == ["Staff Category", "Annual Leave (days) Entitled", "Annual Leave (days) Max Carry-over",
      "Sick Leave (days) Full Pay", "Sick Leave (days) Half Pay", "Casual Leave Days per Year"], str(list(df.columns)))
check("no false warnings after folding", not iss, str(iss))
check("folding is reported", any("Second header row" in n for n in notes))
check("data rows intact", list(df.iloc[3]) == ["Support staff", "21", "5", "8", "4", "10"])
plain = frame("handbook_fees")
check("normal table: first row is NOT mistaken for a header", len(tt.process_table(plain)[0]) == len(plain))
rep = pd.DataFrame([["Class", "Boys", "Girls"], ["Grade 1", 3, 4], ["Grade 2", 5, 6], ["Class", "Boys", "Girls"], ["Grade 3", 7, 8]], columns=["Class", "Boys", "Girls"])
check("repeated header row at a page break removed", len(tt.process_table(rep)[0]) == 3)

print("8. Table split over a page break (seen in the real budget output)")
enr = tables["budget_enrolment"]
rows = enr["rows"]
A = pd.DataFrame(rows[:20], columns=enr["header"]); B = pd.DataFrame(rows[20:], columns=enr["header"])
m = tt.merge_continued_tables([(2, A, "Enrolment"), (3, B, "")])
check("repeated-header continuation joined into one table", len(m) == 1 and m[0]["pages"] == [2, 3] and len(m[0]["df"]) == len(rows), str([len(x["df"]) for x in m]))
check("merged table passes all checks (Total row now matches)", not tt.process_table(m[0]["df"])[2], str(tt.process_table(m[0]["df"])[2]))
check("without merging, the same data is falsely flagged (why merging is needed)", bool(tt.process_table(B)[2]))
Bh = pd.DataFrame(rows[21:], columns=[str(x) for x in rows[20]])      # no header: first row became the column names
mh = tt.merge_continued_tables([(2, A, ""), (3, Bh, "")])
check("headerless continuation joined (first row recovered)", len(mh) == 1 and len(mh[0]["df"]) == len(rows) and not tt.process_table(mh[0]["df"])[2])
check("not adjacent pages -> not joined", len(tt.merge_continued_tables([(2, A, ""), (5, B, "")])) == 2)
check("previous table already ended with Total -> not joined", len(tt.merge_continued_tables([(2, pd.DataFrame(rows, columns=enr["header"]), ""), (3, B, "")])) == 2)
check("different column count -> not joined", len(tt.merge_continued_tables([(2, A, ""), (3, B.iloc[:, :3], "")])) == 2)
check("two different tables with different headers -> not joined", len(tt.merge_continued_tables([(2, A, ""), (3, pd.DataFrame(tables["handbook_fees"]["rows"], columns=tables["handbook_fees"]["header"][:5]), "")])) == 2)
# titles (4th item = the title names the table: a caption or a 'Table ...' line; a section heading is weak)
check("next page has its own 'Table' title -> a different table, not joined",
      len(tt.merge_continued_tables([(2, A, "Table 3. Enrolment 2025", True), (3, B, "Table 4. Enrolment 2026", True)])) == 2)
check("'Table 3 (continued)' -> still joined",
      len(tt.merge_continued_tables([(2, A, "Table 3. Enrolment", True), (3, B, "Table 3 (continued)", True)])) == 1)
check("weak title (a running page heading) never blocks a join",
      len(tt.merge_continued_tables([(2, A, "Table 3. Enrolment", True), (3, B, "MIL-STD-810H METHOD 514.8", False)])) == 1)
check("same caption repeated on the next page -> joined",
      len(tt.merge_continued_tables([(2, A, "Enrolment by class", True), (3, B, "Enrolment by class", True)])) == 1)
check("merged table keeps the first title", tt.merge_continued_tables([(2, A, "Table 3. Enrolment", True), (3, B, "Table 3 (continued)", True)])[0]["title"] == "Table 3. Enrolment")
check("table id read from titles", tt.table_id("Table 514.8-II. Random Vibration") == "514.8-ii" and tt.table_id("Fees") == "")
check("real table numbers recognised", [tt.table_id(t) for t in ["TABLE 504.3-I GENERAL", "Table A-1 Fees", "Table IV. Limits", "Tab. 2 x", "Table 12a. Bolts", "Table D: Amphibious vehicle"]] == ["504.3-i", "a-1", "iv", "2", "12a", "d"])
check("words that only start with 'Table' are not table numbers", not any(tt.table_id(t) for t in ["TABLES", "Tables and charts", "Table of contents", "Table Index", "Tablet sizes"]))

print("Repeated header names")
rh = tt.clean_df(pd.DataFrame([["a", "1", "2"]], columns=["Department.Department", "Annual Total.Annual Total", "Quarterly Budget (thousands).Q1"]))
check("'X.X' becomes 'X'", list(rh.columns)[:2] == ["Department", "Annual Total"], str(list(rh.columns)))
check("a real two-level name is kept", rh.columns[2] == "Quarterly Budget (thousands).Q1")
check("decimal-looking names are untouched", list(tt.clean_df(pd.DataFrame([["a"]], columns=["8.8"])).columns) == ["8.8"])

print("Contents and list-of-figures tables")
LF = pd.DataFrame([["FIGURE 13.", "Standard mounting platform for testing equipment on the MWSM. ..............", "79"],
                   ["FIGURE 14.", "Section details of standard mounting platform. ..................", "82"]], columns=["FIGURE", "col2", "PAGE"])
check("a table with dotted leaders is recognised", tt.is_leader_table(LF))
check("a normal data table is not", not tt.is_leader_table(pd.DataFrame(tables["handbook_fees"]["rows"], columns=tables["handbook_fees"]["header"])))
check("empty table is not", not tt.is_leader_table(pd.DataFrame()))
check("one entry per row: title and page", tt.parse_leader_row("FIGURE 13. Standard mounting platform ........ 79") == [("FIGURE 13. Standard mounting platform", "79")])
check("two entries in one row when pages follow the dots", tt.parse_leader_row("2.1 General ..... 4 2.2 Government documents ..... 5") == [("2.1 General", "4"), ("2.2 Government documents", "5")])
check("a row that cannot be split safely is kept whole", tt.parse_leader_row("2.1 General........ 2.2 Government documents. ........ 4 4") == [("2.1 General ... 2.2 Government documents. ... 4 4", None)])
check("no dots: the text is kept", tt.parse_leader_row("Annex A") == [("Annex A", None)])
lc = tt.leader_chunks(LF, "report.pdf", "8", "report", 2)
check("leader chunks: one per entry, with the page they point to", len(lc) == 2 and "FIGURE 13. Standard mounting platform for testing equipment on the MWSM (printed page number 79 in the document, not the PDF page counter)" in lc[0][1], str(lc))
check("leader chunks carry the document and a contents label", lc[0][1].startswith("[report.pdf | page 8 | contents]"))
check("leader chunks are plain text chunks with no flag", lc[0][2] == {"type": "text", "page": "8", "status": "verified", "flagged": 0})
check("leader chunk ids are unique", len({c[0] for c in lc}) == 2)
check("no dots left in leader chunk text", all("...." not in c[1] for c in lc))

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
