"""
calc_route.py - whole-table calculations done by the program, not by the language model.

The 8B model is unreliable at adding up or comparing many rows (live examples: "largest budget = Administration",
"3 defects <= accept number 2"). For questions that clearly ask for a total, average, largest or smallest across a
table, this module finds the table among the search results, picks the column and the rows, and computes the result
exactly. It only answers when it is sure; otherwise it returns None and the normal answer path is used unchanged.

Used by school_app.generate_answer(), so evaluate.py measures exactly what the admin sees.
"""
import re

from table_tools import to_number

CALC_DONE = "Calculated by the program"
LOOKUP = "lookup"          # compute() result meaning: the question names ONE row of this table, so it is a lookup          # marks an answer that came from here (no 'unreliable' warning needed)

# Operation words, checked in this order. Two-value comparisons ("how much more is X than Y") are NOT routed here:
# the model answers those correctly; only whole-table operations are.
OPERATIONS = [
    ("mean", re.compile(r"\b(average|mean)\b", re.I)),
    ("min", re.compile(r"\b(fewest|least|lowest|smallest|minimum number)\b", re.I)),
    ("max", re.compile(r"\b(largest|biggest|highest|most(?! recent))\b", re.I)),
    ("sum", re.compile(r"\b(total number|in total(?=\s*[?.!,]|\s*$)|whole school|across all|altogether|combined|sum of|"
                       r"all sections|all grades|all departments|all classes)\b", re.I)),
]
# questions comparing two values ('difference in total fee between Grade 8 and Grade 1') stay with the model
COMPARISON = re.compile(r"\b(difference|between|more than|less than|fewer than|higher than|lower than|larger than|"
                        r"smaller than|ratio|minus|compared?)\b", re.I)
STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are", "what", "which", "who", "how", "many",
        "much", "does", "do", "has", "have", "with", "per", "by", "at", "all", "across", "number", "it", "its", "there",
        "this", "that", "be", "was", "were", "whole", "school", "enrolled", "round", "decimal", "decimals", "1", "one",
        "and", "than", "more", "less", "largest", "biggest", "highest", "most", "fewest", "least", "lowest", "smallest",
        "average", "mean", "sum", "altogether", "combined", "eight", "thousands", "s", "what's"}
TOTAL_ROW = re.compile(r"^\s*(grand\s+)?(sub\s*)?totals?\b|^\s*sum\b", re.I)


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if w not in STOP]


def operation(question):
    if COMPARISON.search(question):
        return None
    for name, pattern in OPERATIONS:
        if pattern.search(question):
            return name
    return None


def nice_column(name):
    """'Annual Total.Annual Total' -> 'Annual Total'; 'Quarterly Budget (thousands).Q2' -> 'Q2 (Quarterly Budget (thousands))'."""
    a, dot, b = name.rpartition(".")
    if not dot or not a or re.fullmatch(r"\d+", b):
        return name
    return a if a == b else f"{b} ({a})"


def parse_table(text):
    """A whole-table chunk ('[file | page | table N | title]\\n| h | h |\\n|---|\\n| v | v |') -> (header, rows, label)."""
    m = re.match(r"^\[([^\]]*)\]\s*", text)
    label = m.group(1) if m else ""
    lines = [l.strip() for l in text[m.end() if m else 0:].splitlines() if l.strip().startswith("|")]
    if len(lines) < 3:
        return None
    split = lambda l: [c.strip() for c in l.strip().strip("|").split("|")]
    header = split(lines[0])
    rows = [split(l) for l in lines[2:]]
    rows = [r + [""] * (len(header) - len(r)) if len(r) < len(header) else r[:len(header)] for r in rows]
    return header, rows, label


def _is_total(row):
    return bool(row) and bool(TOTAL_ROW.match(row[0] or ""))


def numeric_columns(header, rows):
    data = [r for r in rows if not _is_total(r)]
    out = []
    for j in range(1, len(header)):                # column 0 names the rows (Property Class 8.8, Size M12): never a value
        vals = [to_number(r[j]) for r in data if r[j] != ""]
        if len(data) >= 2 and vals and sum(v is not None for v in vals) >= 0.8 * len(data):
            out.append(j)
    return out


def column_score(name, qwords):
    """(how many question words the column name has, the share of the column name they cover)."""
    cw = set(words(name.replace(".", " ")))
    hit = cw & qwords
    return (len(hit), len(hit) / len(cw) if cw else 0.0)


def measure_words(question, op):
    """The words naming WHAT is measured. 'Which grade has the most students?' -> {students} (not 'grade');
    for totals and averages the whole question."""
    if op in ("max", "min"):
        pattern = dict(OPERATIONS)[op]
        m = pattern.search(question)
        tail = re.split(r"[?.!,;]|\band\b", question[m.end():], maxsplit=1)[0] if m else ""
        if words(tail):
            return set(words(tail))
    return set(words(question))


def pick_column(header, rows, question, op=None):
    """(column index, (matched words, share of the column name)) for the numeric column the question measures.
    Column None when two columns fit equally well (do not guess)."""
    qwords = measure_words(question, op or operation(question))
    cols = numeric_columns(header, rows)
    if not cols:
        return None, (0, 0.0)
    scored = sorted(((column_score(header[j], qwords), j) for j in cols), reverse=True)
    best, j = scored[0]
    if best[0] == 0:                               # nothing named: 'how many students' -> a column called just 'Total'
        totals = [k for k in cols if set(words(header[k].replace(".", " "))) == {"total"}]
        return (totals[0], (0, 0.0)) if len(totals) == 1 else (None, (0, 0.0))
    if len(scored) > 1 and scored[1][0] == best:
        return None, (0, 0.0)
    return j, best


def relevance(header, rows, label, question):
    """How much of the question the table talks about: its title, column names and row names."""
    table_words = set(words(label + " " + " ".join(header) + " " + " ".join(r[0] for r in rows)))
    return len(set(words(question)) & table_words)


def pick_filter(header, rows, question, column):
    """Rows the question narrows to: cells named in the question ('Grade 8'; 'Term 1 and Term 3'; 'class 10.9' in the
    first column). Returns (column index, [values]) or None."""
    found = {}
    for j in range(len(header)):
        if j == column:
            continue
        for v in {r[j] for r in rows if not _is_total(r)}:
            named_label = (j == 0 and len(v) >= 2) or (len(v) >= 3 and to_number(v) is None)
            if v and named_label and re.search(r"(?<![\w.])" + re.escape(v) + r"(?![\w.])", question, re.I):
                found.setdefault(j, set()).add(v)
    if not found:
        return None
    j = max(found, key=lambda k: (len(found[k]), max(len(v) for v in found[k])))
    vals = found[j]
    vals = {v for v in vals if not any(v != w and v.lower() in w.lower() for w in vals)}   # 'Grade 8 A' over 'Grade 8'
    return j, sorted(vals)


def group_column(header, rows, question, column):
    """For 'which X has the most ...': when the first column repeats (Grade 3 has five sections) and the question does
    not name another text column ('section'), the rows of each first-column value are added up before comparing."""
    data = [r for r in rows if not _is_total(r)]
    first = [r[0] for r in data]
    if len(set(first)) == len(first):
        return None
    for j in range(1, len(header)):
        if j != column and to_number(data[0][j]) is None:
            if set(words(header[j])) & set(words(question)):
                return None                        # 'which class SECTION has the fewest': compare single rows
    return 0


def fmt(x):
    if x is None:
        return "?"
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.2f}".rstrip("0").rstrip(".")


def row_label(header, row, column):
    """'Grade 2, Section D' / 'Teaching Salaries': the text cells that say what the row is."""
    parts = []
    for j, v in enumerate(row):
        if j == column or not v or to_number(v) is not None:
            continue
        parts.append(v if not parts else f"{nice_column(header[j])} {v}")
    return ", ".join(parts) or row[0]


def compute(header, rows, question):
    """The result for one table, or None. Returns a dict with op, column, value, rows used, labels, total-row check."""
    op = operation(question)
    if not op:
        return None
    # Does the question name ONE row of this table, measuring something this table has? Then it is a lookup here.
    qwords = measure_words(question, op) - {"total"}
    strength = max((len(set(words(header[j].replace(".", " "))) & qwords) for j in numeric_columns(header, rows)), default=0)
    named = pick_filter(header, rows, question, None)
    if named is not None and strength > 0:
        if len([r for r in rows if not _is_total(r) and r[named[0]] in named[1]]) == 1:
            return (LOOKUP, strength)
    col, score = pick_column(header, rows, question, op)
    if col is None:
        return None
    flt = pick_filter(header, rows, question, col)
    used = [r for r in rows if not _is_total(r) and (flt is None or r[flt[0]] in flt[1])]
    vals = [(to_number(r[col]), r) for r in used]
    vals = [(v, r) for v, r in vals if v is not None]
    if len(vals) < 2:
        return None
    nums = [v for v, _ in vals]
    res = {"op": op, "column": header[col], "col": col, "filter": flt, "n": len(vals), "rows": [r for _, r in vals],
           "score": score, "strength": len(set(words(header[col].replace(".", " "))) & qwords)}
    if op == "sum":
        res["value"] = sum(nums)
        total_rows = [r for r in rows if _is_total(r)]
        if flt is None and total_rows:
            doc_total = to_number(total_rows[-1][col])
            res["doc_total"] = doc_total
    elif op == "mean":
        res["value"] = sum(nums) / len(nums)
    else:
        grp = group_column(header, rows, question, col) if flt is None else None
        if grp is not None:                        # 'which grade has the most students': add up each grade first
            totals = {}
            for v, r in vals:
                totals[r[grp]] = totals.get(r[grp], 0) + v
            target = max(totals.values()) if op == "max" else min(totals.values())
            res["value"] = target
            res["winners"] = [k for k, t in totals.items() if t == target]
            res["grouped"] = nice_column(header[grp])
            res["n_groups"] = len(totals)
        else:
            target = max(nums) if op == "max" else min(nums)
            res["value"] = target
            res["winners"] = [row_label(header, r, col) for v, r in vals if v == target]
    return res


def candidate_tables(kb, hits):
    """Whole tables behind the search results: [(meta, text)], verified ones first, each table once."""
    seen, out = set(), []
    wholes = getattr(kb, "wholes", {}) or {}
    for h in hits:
        m = h["meta"]
        if m.get("type") not in ("table", "table_row"):
            continue
        key = (m.get("source"), m.get("table"))
        if key in seen:
            continue
        seen.add(key)
        if m.get("type") == "table":
            out.append((m, h["text"]))
        elif key in wholes:
            i = wholes[key]
            out.append((kb.metas[i], kb.docs[i]))
    out.sort(key=lambda t: (t[0].get("status") != "verified", t[0].get("current", "yes") != "yes"))
    return out


def answer(kb, hits, question):
    """(answer text, the whole-table chunk used) or None when the program cannot be sure."""
    if not operation(question):
        return None
    results = []
    for meta, text in candidate_tables(kb, hits):
        parsed = parse_table(text)
        if not parsed:
            continue
        header, rows, label = parsed
        res = compute(header, rows, question)
        if res is None:
            continue
        if isinstance(res, dict):
            res["score"] = (*res["score"], relevance(header, rows, label, question))
        results.append((meta, text, res))
    if not results:
        return None
    ok = lambda r: r[0].get("status") == "verified" and r[0].get("current", "yes") == "yes"
    pool = [r for r in results if ok(r)] or results          # unchecked scans never overrule checked tables
    lookups = [r[2][1] for r in pool if isinstance(r[2], tuple)]
    calcs = [r for r in pool if isinstance(r[2], dict)]
    if lookups and (not calcs or max(lookups) >= max(r[2]["strength"] for r in calcs)):
        return None                                # a table holds exactly the row the question names: not a calculation
    if not calcs:
        return None
    best = max(r[2]["score"][:2] for r in calcs)                 # how well the COLUMN fits
    top = [r for r in calcs if r[2]["score"][:2] == best]
    if len({(r[2]["op"], fmt(r[2]["value"]), tuple(r[2].get("winners", []))) for r in top}) > 1:
        return None      # tables in different documents fit the question equally well and disagree: do not guess
    meta, text, res = max(top, key=lambda r: r[2]["score"])
    return describe(meta, res), {"id": f"{meta.get('source')}-t{meta.get('table')}-whole", "text": text, "meta": meta}


def describe(meta, res):
    col = nice_column(res["column"])
    where = f"({meta.get('source')}, page {meta.get('page')})"
    scope = f" for {' and '.join(res['filter'][1])}" if res["filter"] else ""
    if res["op"] == "sum":
        text = f"Adding up \"{col}\"{scope} over {res['n']} rows gives **{fmt(res['value'])}** {where}."
    elif res["op"] == "mean":
        text = f"The average of \"{col}\"{scope} over {res['n']} rows is **{fmt(res['value'])}** (exactly {res['value']:.4f}) {where}."
    else:
        word = "largest" if res["op"] == "max" else "smallest"
        who = " and ".join(res["winners"])
        per = f" (adding up the rows of each {res['grouped']})" if res.get("grouped") else ""
        text = f"**{who}** has the {word} \"{col}\"{scope}{per}: **{fmt(res['value'])}** {where}."
    note = f"\n\n{CALC_DONE} from all {res['n']} rows of the table{scope} (column \"{col}\"), not by the language model."
    if "doc_total" in res:
        if res["doc_total"] is not None and abs(res["doc_total"] - res["value"]) < 1e-6:
            note += f" The document's own Total row says the same ({fmt(res['doc_total'])})."
        elif res["doc_total"] is not None:
            note += (f" ⚠ The document's own Total row says {fmt(res['doc_total'])}, which does NOT match: "
                     f"check the table on the original page.")
    if meta.get("status") != "verified":
        note += " ⚠ This table comes from a page nobody has checked yet: compare it with the original."
    return text + note
