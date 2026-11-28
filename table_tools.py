"""
table_tools.py - clean, check and chunk tables that were extracted from documents.

Three jobs:
  1. CLEAN    : remove formatting junk (** markers), fix spaces inside codes, split merged labels
                like "Grade 1A", repair one-off typos in short word columns ("1sl" -> "1st").
  2. VALIDATE : find numbers that cannot be right (rows that do not add up to their total,
                words glued to numbers, rule violations). Returns a list of issues.
  3. CHUNK    : turn every row into one self-contained sentence so that a search finds
                the value together with its column name, document and page.

Every change or problem is reported; nothing is changed silently.
"""
import re
import pandas as pd

BLANKS = {"", "-", "n/a", "na", "nan", "none"}


# ---------------------------------------------------------------- 1. CLEAN
def clean_cell(x):
    s = "" if x is None else str(x)
    if s.strip().lower() in ("nan", "none"):
        return ""
    s = re.sub(r"\*+|__+", "", s)                      # markdown bold / italic markers
    s = s.replace("−", "-").replace("–", "-")  # unicode minus / en dash -> plain hyphen
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"(?<=\w)-\s+(?=\d)", "-", s)           # "7COM1018- 0206" -> "7COM1018-0206"
    return s


def to_number(x):
    """Returns a float, or None if the cell is not a plain number."""
    t = clean_cell(x)
    if not t:
        return None
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()").replace(",", "").replace("%", "")
    if re.fullmatch(r"-?\d+(\.\d+)?", t):
        v = float(t)
        return -v if neg else v
    return None


def clean_df(df):
    """Every cell becomes a clean string; header names are cleaned too."""
    out = df.copy()
    cols = [clean_cell(c if not isinstance(c, tuple) else " ".join(map(str, c))) for c in out.columns]
    cols = [re.sub(r"^(.*[A-Za-z].*)\.\1$", r"\1", c) for c in cols]     # a two-row header that repeats itself: 'Department.Department' -> 'Department'
    out.columns = [c if c else f"col{i+1}" for i, c in enumerate(cols)]
    out = out.apply(lambda col: col.map(clean_cell))
    return out.reset_index(drop=True)


def split_merged_labels(df, notes):
    """'Grade 1A' with an empty next column -> 'Grade 1' and 'A'."""
    pat = re.compile(r"^(.*\d)\s*([A-Z])$")
    for j in range(1, df.shape[1]):
        empty = df.iloc[:, j] == ""
        if empty.mean() < 0.5:
            continue
        cand = [i for i in df.index[empty] if pat.match(df.iat[i, 0])]
        if len(cand) >= 2 and len(cand) >= 0.5 * empty.sum():
            for i in cand:
                m = pat.match(df.iat[i, 0])
                df.iat[i, 0], df.iat[i, j] = m.group(1), m.group(2)
            notes.append(f"Split merged labels in {len(cand)} rows (first column + '{df.columns[j]}').")
    return df


def _lev1(a, b):
    """True if the two strings differ by exactly one edit."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, l = (a, b) if len(a) < len(b) else (b, a)
    return any(l[:i] + l[i+1:] == s for i in range(len(l)))


def fix_vocabulary(df, notes):
    """In short word columns, a value seen once that is one typo away from a common value is repaired."""
    for j in range(0, df.shape[1]):
        vals = [v for v in df.iloc[:, j] if v]
        if len(vals) < 4 or any(to_number(v) is not None for v in vals):
            continue                                   # numbers are never auto-corrected
        counts = pd.Series(vals).value_counts()
        if len(counts) > 8:
            continue
        for v, c in counts.items():
            if c == 1 and len(v) >= 3:
                for w, wc in counts.items():
                    if wc >= 2 and _lev1(v, w) and re.sub(r"\d", "", v) != re.sub(r"\d", "", w):
                        df.iloc[:, j] = df.iloc[:, j].replace(v, w)
                        notes.append(f"Column '{df.columns[j]}': '{v}' looks like a typo of '{w}' - corrected.")
                        break
    return df


def _numeric_share(df, j, start=1):
    cells = [df.iat[i, j] for i in range(start, len(df)) if df.iat[i, j].lower() not in BLANKS]
    return (sum(to_number(c) is not None for c in cells) / len(cells)) if cells else 0.0


def promote_header_rows(df, notes):
    """A second header row (from merged header cells) that arrived as a data row is folded into the
    column names: 'Annual Leave (days)' + 'Entitled' -> 'Annual Leave (days) Entitled'."""
    for _ in range(2):
        if len(df) < 3:
            break
        row = list(df.iloc[0])
        filled = [v for v in row if v and v.lower() not in BLANKS]
        looks_header = (len(filled) >= 2 and all(to_number(v) is None for v in filled)
                        and all(len(v) <= 40 for v in filled))
        numeric_cols = sum(_numeric_share(df, j) >= 0.8 for j in range(1, df.shape[1]))
        if not (looks_header and numeric_cols >= 2):
            break
        names = []
        for a, b in zip(df.columns, row):
            if not b or b.lower() in BLANKS or b.lower() == a.lower():
                names.append(a)
            elif re.fullmatch(r"col\d+", a):
                names.append(b)
            else:
                names.append(f"{a} {b}")
        notes.append(f"Second header row folded into column names: {row}")
        df = df.iloc[1:].reset_index(drop=True)
        df.columns = names
    return df


def drop_repeated_headers(df, notes):
    """Header rows repeated at a page break and read as data are removed."""
    head = [c.lower() for c in df.columns]
    keep = [i for i in df.index if [v.lower() for v in df.iloc[i]] != head]
    if len(keep) < len(df):
        notes.append(f"Removed {len(df) - len(keep)} repeated header row(s).")
        df = df.iloc[keep].reset_index(drop=True)
    return df


# ------------------------------------------------------------ 2. VALIDATE
def _issue(sev, row, msg):
    return {"severity": sev, "row": row, "message": msg}


def check_row_totals(df):
    """If a column named *total* equals the sum of the numbers to its left in most rows,
    every row where it does not is reported as an error."""
    issues = []
    for t in range(1, df.shape[1]):
        if "total" not in df.columns[t].lower():
            continue
        rows = []
        for i in df.index:
            if df.iat[i, 0].lower().startswith("total"):
                continue
            tv = to_number(df.iat[i, t])
            left = [to_number(df.iat[i, j]) for j in range(1, t)]
            left = [v for v in left if v is not None]
            if tv is not None and len(left) >= 2:
                rows.append((i, sum(left), tv))
        if len(rows) < 2:
            continue
        ok = [abs(s - tv) < 0.01 for _, s, tv in rows]
        if sum(ok) / len(rows) >= 0.6:                 # this really is a sum column
            for (i, s, tv), good in zip(rows, ok):
                if not good:
                    issues.append(_issue("error", i, f"Row '{df.iat[i,0]}': values add up to {s:g} but "
                                                      f"'{df.columns[t]}' says {tv:g}."))
    return issues


def check_column_totals(df):
    issues = []
    total_rows = [i for i in df.index if df.iat[i, 0].lower().startswith("total")]
    other = [i for i in df.index if i not in total_rows]
    for r in total_rows:
        for j in range(1, df.shape[1]):
            tv = to_number(df.iat[r, j])
            vals = [to_number(df.iat[i, j]) for i in other]
            vals = [v for v in vals if v is not None]
            if tv is None or len(vals) < 2:
                continue
            if abs(sum(vals) - tv) >= 0.01:
                issues.append(_issue("error", r, f"Column '{df.columns[j]}': rows add up to {sum(vals):g} "
                                                   f"but the Total row says {tv:g}."))
    return issues


def check_numeric_columns(df):
    """A column that is nearly all numbers but has odd cells ('5 7', '35 Inu puent')."""
    issues = []
    for j in range(1, df.shape[1]):
        cells = [(i, df.iat[i, j]) for i in df.index if df.iat[i, j].lower() not in BLANKS]
        nums = [c for c in cells if to_number(c[1]) is not None]
        if len(nums) >= 3 and len(nums) / len(cells) >= 0.8:
            for i, v in cells:
                if to_number(v) is None:
                    issues.append(_issue("warning", i, f"Column '{df.columns[j]}' is numeric but row "
                                                         f"'{df.iat[i,0]}' has '{v}'."))
    return issues


def check_glued(df):
    """A number stuck to a word, like '100Continuous' (two columns merged by OCR)."""
    issues = []
    pat = re.compile(r"^-?\d+(\.\d+)?[A-Za-z][A-Za-z ]{2,}$")
    for i in df.index:
        for j in range(df.shape[1]):
            v = df.iat[i, j]
            if pat.match(v) and not re.fullmatch(r"\d+(st|nd|rd|th)", v.lower()):
                issues.append(_issue("warning", i, f"Cell '{v}' in column '{df.columns[j]}' looks like two cells merged."))
    return issues


def _col(df, *keys):
    for j, c in enumerate(df.columns):
        if all(k in c.lower() for k in keys):
            return j
    return None


def rule_accept_reject(df):
    a, r = _col(df, "accept"), _col(df, "reject")
    if a is None or r is None:
        return []
    out = []
    for i in df.index:
        av, rv = to_number(df.iat[i, a]), to_number(df.iat[i, r])
        if av is not None and rv is not None and rv != av + 1:
            out.append(_issue("error", i, f"Row '{df.iat[i,0]}': reject number {rv:g} should be accept number {av:g} + 1."))
    return out


def _exact_col(df, *names):
    for j, c in enumerate(df.columns):
        if c.lower().strip() in names:
            return j
    return None


def rule_min_max(df):
    lo, hi = _exact_col(df, "min", "minimum"), _exact_col(df, "max", "maximum")
    if lo is None or hi is None or lo == hi:
        return []
    out = []
    for i in df.index:
        a, b = to_number(df.iat[i, lo]), to_number(df.iat[i, hi])
        if a is not None and b is not None and a > b:
            out.append(_issue("error", i, f"Row '{df.iat[i,0]}': min {a:g} is larger than max {b:g}."))
    return out


def rule_ects(df):
    """UK transcripts: ECTS credits = awarded credits / 2."""
    e, c = _col(df, "ects"), _col(df, "awarded")
    if e is None or c is None:
        return []
    out = []
    for i in df.index:
        ev, cv = to_number(df.iat[i, e]), to_number(df.iat[i, c])
        if ev is not None and cv is not None and abs(ev - cv / 2) > 0.01:
            out.append(_issue("error", i, f"Row '{df.iat[i,0]}': ECTS {ev:g} should be half of awarded credits {cv:g}."))
    return out


RULES = [check_row_totals, check_column_totals, check_numeric_columns, check_glued,
         rule_accept_reject, rule_min_max, rule_ects]


def validate(df):
    issues = []
    for rule in RULES:
        issues += rule(df)
    return sorted(issues, key=lambda x: (x["row"], x["message"]))


def process_table(raw_df):
    """Clean + validate. Returns (clean_df, notes, issues)."""
    notes = []
    df = clean_df(raw_df)
    df = promote_header_rows(df, notes)
    df = drop_repeated_headers(df, notes)
    df = split_merged_labels(df, notes)
    df = fix_vocabulary(df, notes)
    return df, notes, validate(df)


# 'Table 3', 'TABLE 514.8-II', 'Table A-1', 'Table IV', 'Table D', 'Tab. 2' - a number with a digit, a Roman numeral or one capital letter,
# so 'Tables and charts' or 'Table of contents' do not count as naming a table.
TABLE_REF = re.compile(r"^\s*(?i:table|tab\.)(?![A-Za-z])\s*((?:[A-Za-z]{0,3}[-.]?)?\d[\w.\-]*|[IVXLC]+(?:[-.][\w]+)?|[A-Z](?:[-.]\w+)?)(?![A-Za-z])")


def table_id(title):
    """'Table 514.8-II. Random ...' -> '514.8-ii'; '' when the title does not start with 'Table <number>'."""
    m = TABLE_REF.match(title or "")
    return m.group(1).rstrip(".").lower() if m else ""


def names_other_table(prev_title, title):
    """True when `title` clearly names a different table than `prev_title` ('Table 5 (continued)' names the same one)."""
    a, b = table_id(prev_title), table_id(title)
    if a and b:
        return a != b
    return re.sub(r"\W+", " ", prev_title or "").strip().lower() != re.sub(r"\W+", " ", title or "").strip().lower()


def merge_continued_tables(items):
    """items = [(page, raw_df, title), ...] or [(page, raw_df, title, title_is_strong), ...] in document order.
    A table that continues on the NEXT page (same number of columns, same header repeated or no header,
    and the previous part did not already end with a Total row) is joined to the previous one - unless the
    next part has a strong title of its own (a caption or 'Table ...' line) that names a different table.
    Returns a list of dicts: {pages, df, title, notes}."""
    out = []
    for item in items:
        page, raw, title = item[:3]
        strong = item[3] if len(item) > 3 else False
        c = clean_df(raw)
        if out and not (strong and title and names_other_table(out[-1]["title"], title)):
            prev = out[-1]
            same_cols = c.shape[1] == prev["df"].shape[1]
            ends_total = prev["df"].iat[len(prev["df"]) - 1, 0].lower().startswith("total") if len(prev["df"]) else False
            next_page = page == prev["pages"][-1] + 1
            same_header = same_cols and [x.lower() for x in c.columns] == [x.lower() for x in prev["df"].columns]
            headerless = same_cols and sum(to_number(x) is not None for x in c.columns) >= c.shape[1] / 2
            if same_cols and next_page and not ends_total and (same_header or headerless):
                if headerless:
                    c = pd.concat([pd.DataFrame([list(c.columns)], columns=prev["df"].columns), c.set_axis(prev["df"].columns, axis=1)],
                                  ignore_index=True)
                else:
                    c = c.set_axis(prev["df"].columns, axis=1)
                prev["df"] = pd.concat([prev["df"], c], ignore_index=True)
                prev["pages"].append(page)
                prev["notes"].append(f"Joined the continuation on page {page} ({len(c)} rows) to this table.")
                continue
        out.append({"pages": [page], "df": c, "title": title, "notes": []})
    return out


# --------------------------------------------------------------- 3. CHUNK
def table_to_markdown(df):
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def make_chunks(df, source, page, table_no, group="", title="", status="unverified", issue_rows=(), doc_title=""):
    """One chunk per row (sentence form) + one chunk for the whole table if it is small.
    Ids are stable: re-ingesting the same file overwrites instead of duplicating."""
    stem = re.sub(r"\W+", "_", source.rsplit(".", 1)[0])
    ctx = f"[{source} | page {page} | table {table_no}" + (f" | {title}" if title else "") + (f" | {doc_title}" if doc_title else "") + "]"
    chunks = []
    for i in df.index:
        parts = [f"{h}: {v}" for h, v in zip(df.columns, df.iloc[i]) if v]
        chunks.append((f"{stem}-p{page}-t{table_no}-r{i}", f"{ctx} " + "; ".join(parts),
                       {"source": source, "page": page, "table": table_no, "kind": "table_row",
                        "group": group, "status": status, "flagged": int(i in set(issue_rows))}))
    md = table_to_markdown(df)
    if len(md) <= 2500:
        chunks.append((f"{stem}-p{page}-t{table_no}-whole", f"{ctx}\n{md}",
                       {"source": source, "page": page, "table": table_no, "kind": "table",
                        "group": group, "status": status, "flagged": int(bool(issue_rows))}))
    return chunks


# ---------------------------------------------------------------- contents and list-of-figures tables
# Rows such as "FIGURE 13. Standard mounting platform ........ 79" are a table of contents, not data. Read as
# a table they come out as merged, half-empty rows. We turn each into one clean line instead, so that
# "where is figure 13" can be answered from it.
_LEADER = re.compile(r"\.{4,}")
_LEADER_SPLIT = re.compile(r"\s*\.{4,}\s*")
_PAGE_TOKEN = re.compile(r"[A-Za-z]?-?\d{1,4}")


def _row_text(row):
    cells = [clean_cell(c) for c in row]
    return " ".join(c for c in cells if c and c.lower() != "nan").strip()


def is_leader_table(df, share=0.3):
    """True when at least `share` of the rows contain a run of dots (a dotted leader)."""
    rows = df.values.tolist()
    if not rows:
        return False
    hits = sum(1 for r in rows if _LEADER.search(_row_text(r)))
    return hits / len(rows) >= share


def parse_leader_row(text):
    """[(title, page or None)] from one row. A row holding several entries is split when the page number
    follows each dotted leader directly; any row we cannot split safely is kept whole, dots removed."""
    pieces = _LEADER_SPLIT.split(text.strip())
    whole = [(re.sub(r"\s+", " ", _LEADER_SPLIT.sub(" ... ", text)).strip(" ."), None)]
    if len(pieces) == 1:
        return whole if pieces[0] else []
    out, title = [], pieces[0]
    for j, piece in enumerate(pieces[1:], start=1):
        m = re.match(r"^(\S+)\s*(.*)$", piece, re.S)
        if not m or not title.strip() or not _PAGE_TOKEN.fullmatch(m.group(1)):
            return whole
        out.append((re.sub(r"\s+", " ", title).strip(" ."), m.group(1)))
        title = m.group(2)
    if title.strip():
        out.append((re.sub(r"\s+", " ", title).strip(" ."), None))
    return out


def leader_chunks(df, source, page, stem, n, status="verified"):
    """(id, text, meta) for every entry of a contents-style table. meta has type/page/status/flagged only."""
    chunks = []
    for r in df.values.tolist():
        text = _row_text(r)
        if not text:
            continue
        for title, pg in parse_leader_row(text):
            if not title:
                continue
            body = f"{title} (printed page number {pg} in the document, not the PDF page counter)" if pg else title
            chunks.append((f"{stem}-c{n}-{len(chunks)}", f"[{source} | page {page} | contents] {body}",
                           {"type": "text", "page": page, "status": status, "flagged": 0}))
    return chunks
