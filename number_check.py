"""
number_check.py - are the numbers in an answer really on the pages it cites?

A model can misread a table or cite the wrong page (seen live: "2 hours ... (report2.pdf, page 373)" when the value
came from another document's table, and an invented "4000 psi"). This check costs nothing (no model call): every number
in the answer must appear on the cited pages; a number with a unit ("2 hours", "17 MPa") must appear WITH that unit.
Numbers the question itself contains, and page numbers in citations, are not checked. Calculated values (a difference,
a total) are not on the page either, so the warning says they may be calculated.
"""
import re

NUM = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\d])")
UNITS = {"hour", "hr", "minute", "min", "second", "sec", "day", "week", "month", "year", "mm", "cm", "m", "km", "in",
         "inch", "ft", "foot", "feet", "mil", "mpa", "gpa", "kpa", "pa", "psi", "hv", "hb", "hrc", "hz", "khz", "db",
         "g", "kg", "lb", "lbs", "n", "nm", "kn", "v", "kv", "a", "ma", "w", "kw", "c", "f", "k", "rpm", "percent",
         "um", "μm", "micrometre", "micrometer", "ips", "students", "student", "units", "unit", "samples", "sample"}
CITATION = re.compile(r"\([^()]*\.(?:pdf|docx?|pptx|xlsx)\b[^()]*\)|\b[\w.-]+\.(?:pdf|docx?|pptx|xlsx)\b,?\s*(?:page\s*\d+(?:-\d+)?)?",
                      re.I)


def norm_number(n):
    """'1,139' -> '1139'; '7.50' -> '7.5'; '7.0' -> '7'."""
    n = n.replace(",", "")
    if "." in n:
        n = n.rstrip("0").rstrip(".")
    return n


def norm_unit(w):
    w = w.lower().strip(".")
    if w.endswith("s") and w[:-1] in UNITS:
        w = w[:-1]
    return w if w in UNITS else ""


def numbers(text):
    """[(number, unit or '')] in reading order. '±0.43 mm' -> ('0.43', 'mm'); '17 MPa' -> ('17', 'mpa');
    '2500 psi' -> ('2500', 'psi'); '5800.' -> ('5800', '')."""
    out = []
    for m in NUM.finditer(text):
        after = text[m.end():m.end() + 16]
        w = re.match(r"\s*(?:%|[A-Za-zμ]+)", after)
        unit = "percent" if w and w.group(0).strip() == "%" else (norm_unit(w.group(0).strip()) if w else "")
        out.append((norm_number(m.group(1)), unit))
    return out


def unsupported(question, answer, source_text):
    """Numbers in the answer that the cited pages do not contain (as 'number unit' strings), in answer order."""
    body = CITATION.sub(" ", answer)
    body = re.sub(r"\bpages?\s+\d+(?:-\d+)?\b", " ", body, flags=re.I)
    body = re.sub(r"\b(?:table|figure|section|grade|class|revision|rev|source|lot of|m)\s*\d[\w.-]*", " ", body, flags=re.I)
    asked = set(numbers(question))
    asked_nums = {n for n, _ in asked}
    have = set(numbers(source_text))
    have_nums = {n for n, _ in have}
    missing = []
    for n, u in numbers(body):
        if (n, u) in asked or (not u and n in asked_nums):
            continue                                   # the question's own numbers ('lot of 600', 'Grade 6')
        if u and ((n, u) in have or (n in have_nums and not any(x == n and y for x, y in have))):
            continue                                   # with its unit, or the page has the number without any unit
        if not u and n in have_nums:
            continue
        label = f"{n} {u}" if u and u != "percent" else (f"{n}%" if u == "percent" else n)
        if label not in missing:
            missing.append(label)
    return missing


# ------------------------------------------------------------------ the model's arithmetic, checked
_EXPR = re.compile(r"((?:\d+(?:\.\d+)?\s*[-+*/x×÷−–]\s*)+\d+(?:\.\d+)?)\s*=\s*(\d+(?:\.\d+)?)")


def _plain(text):
    """'$6,250 - $4,650 = $1,600' -> '6250 - 4650 = 1600'; '380 HV - 320 HV' -> '380 - 320'."""
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.replace("$", ""))
    return re.sub(r"(?<=\d)\s*(?:%|[A-Za-zμ]+\b)(?=\s*[-+*/x×÷−–=])", "", t)


def _close(value, shown):
    """Is `value` what `shown` says, allowing for the rounding the answer used ('0.90' for 0.9038)?"""
    decimals = len(shown.split(".")[1]) if "." in shown else 0
    return abs(value - float(shown)) <= 0.5 * 10 ** -decimals + 1e-9


def calculations(answer):
    """[(expression, result shown, correct result, ok)] for every 'a + b = c' written in the answer."""
    out = []
    for m in _EXPR.finditer(_plain(answer)):
        expr = m.group(1).replace("×", "*").replace("x", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
        try:
            value = eval(expr, {"__builtins__": {}}, {})          # only digits, dots, spaces and + - * / reach here
        except (SyntaxError, ZeroDivisionError):
            continue
        out.append((m.group(1).strip(), m.group(2), value, _close(value, m.group(2))))
    return out


def derived(number, known):
    """Is `number` the difference, sum, product or ratio of two numbers the page supports (or their total)?"""
    vals = [float(k) for k in known]
    for i, a in enumerate(vals):
        for b in vals[i + 1:]:
            for v in (a - b, b - a, a + b, a * b, a / b if b else None, b / a if a else None):
                if v is not None and _close(v, number):
                    return True
    return len(vals) > 2 and _close(sum(vals), number)


def check(question, answer, source_text):
    """(numbers the cited pages do not support, wrong calculations as text). Calculated values whose arithmetic is
    right (written out, or a difference/sum/ratio of supported numbers) count as supported."""
    missing = unsupported(question, answer, source_text)
    calcs = calculations(answer)
    wrong = [f"{e} = {shown} (it is {v:g})" for e, shown, v, ok in calcs if not ok]
    right = {norm_number(shown) for e, shown, v, ok in calcs if ok}
    have = {n for n, _ in numbers(source_text)}
    known = [n for n, _ in numbers(CITATION.sub(" ", answer)) if n in have]
    keep = []
    for label in missing:
        n = label.split()[0].rstrip("%")
        if n in right or derived(n, known):
            continue
        keep.append(label)
    for e, shown, v, ok in calcs:                      # a wrong sum's result is reported once, as a wrong calculation
        if not ok and norm_number(shown) in [k.split()[0] for k in keep]:
            keep = [k for k in keep if k.split()[0] != norm_number(shown)]
    return keep, wrong
