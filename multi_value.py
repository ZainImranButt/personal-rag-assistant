"""Safety net for answers that give one value when the documents hold several.

Example: asked for the accuracy of the ResNet models, the model answered 90% (binary classification) and left out
79.78% (multiclass), which was on a page it had been given. This module looks through the retrieved pages for
sentences or table rows that are about what the question asks (they contain its key words) but hold a value
the answer does not give, and returns them word for word with their page. They are shown under the answer as
"Also found in the documents", written by the program, never by the model, so they cannot be made up.
"""
import re

import number_check

STOP = set("""a an the of for to in on at by with from and or is are was were be been being what which who whom whose
when where why how much many does do did has have had can could should would will shall may might must this that these
those it its as about into than then there their they them our your my we you i he she his her any all each per
give tell show list find please value values number amount result results get got
other others study studies previous existing related literature research work""".split())

# Results the document credits to other work ('studies [13 and 41]', 'Smith et al. (2019)'): not its own results.
OTHER_WORK = re.compile(r"\bet al\b|\[\s*\d+(?:\s*(?:,|and|-|–)\s*\d+)*\s*\]|\bstud(?:y|ies)\s+(?:by|from|of)\b|"
                        r"\b(?:previous|prior|earlier|existing|other)\s+(?:work|studies|research|papers?)\b", re.I)
# Words that name a condition. When the question names one, a sentence about another condition is not an
# alternative answer ('multiclass' asked -> the binary result is not shown).
CONDITIONS = re.compile(r"\b(binary|multi-?class|training|validation|test(?:ing)?|before|after|baseline|"
                        r"initial|final|minimum|maximum|min|max|nominal|typical|average|male|female|boys|girls|"
                        r"full[- ]time|part[- ]time|day|night|indoor|outdoor|wet|dry|new|old|current|previous)\b", re.I)
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])|\n+")
ROW = re.compile(r"^[^;:\n]{1,60}:\s*[^;\n]*;\s*[^;:\n]{1,60}:\s*")      # 'Grade: B; Range: 70 - 79; ...'
HEADER = re.compile(r"^\[[^\]]*\]\s*")


def stem(word):
    """Crude stem, enough to match 'accuracy' with 'accuracies' and 'ResNet' with 'ResNet50'."""
    w = word.lower()
    w = re.sub(r"\d+$", "", w) or w
    return w[:5] if len(w) > 5 else w


def key_words(question):
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]*", question)
    return {stem(w) for w in words if w.lower() not in STOP and len(w) > 2}


def sentences(text):
    body = HEADER.sub("", text)
    if re.search(r"^\s*\|", body, re.M):          # a whole markdown table: its rows are separate chunks anyway
        return []
    return [s.strip() for s in SENTENCE.split(body) if s.strip()]


def values(text):
    """The numbers that carry information: no citation numbers ('[13]'), no page or table numbers."""
    t = re.sub(r"\[[^\]]*\]", " ", text)
    t = re.sub(r"(?<![\d.])(?:19|20)\d\d(?![\d.%])", " ", t)          # years ('APTOS 2019') are names, not results
    t = re.sub(r"(?<=[A-Za-z])-?\d[\d.]*", " ", t)                      # model names ('ResNet-50', 'M12'), not results
    t = re.sub(r"\b\d+-[A-Za-z]+", " ", t)                                 # '1-DOF', '3-axis': names, not results
    t = re.sub(r"printed page number\s+\d+", " ", t, flags=re.I)           # page notes the converter adds
    t = re.sub(r"\b(?:page|pages|table|figure|fig\.?|chapter|section|clause|paragraph|para|step|class|grade)\s+\d[\d.\-]*",
               " ", t, flags=re.I)
    t = re.sub(r"(?<![\d.])\d+(?:\.\d+){2,}", " ", t)                    # section numbers ('5.1.2.4.7')
    return {n for n, _ in number_check.numbers(t)}


def also_found(question, answer, hits, limit=3):
    """[(sentence, meta)] from the retrieved pages: about the question, with a value the answer does not give."""
    keys = key_words(question)
    if len(keys) < 2:
        return []
    need = len(keys) - 1 if len(keys) >= 4 else len(keys)          # all key words, or all but one of many
    conditions = {c.lower().replace("-", "") for c in CONDITIONS.findall(question)} - {"final"}
    asked_other_work = bool(re.search(r"\b(other|previous|existing|related)\s+(studies|work|research|papers?)\b|"
                                      r"\bliterature\b|\bet al\b", question, re.I))
    given = {n for n, _ in number_check.numbers(number_check.CITATION.sub(" ", answer))}
    if not given:
        return []                                 # the answer gives no value (a definition, a yes/no): nothing to add
    asked = {n for n, _ in number_check.numbers(question)}
    out = []
    for h in hits:
        if h["meta"].get("type") in ("table", "table_row") or ROW.search(HEADER.sub("", h["text"])):
            continue                              # tables have their own check (look-alike rows, shown evidence)
        parts = sentences(h["text"])
        for i, s in enumerate(parts):
            if not asked_other_work and (OTHER_WORK.search(s) or (i and OTHER_WORK.search(parts[i - 1]))):
                continue                          # 'studies [13] used ResNet. They achieved 90%': not this document's
            if i and len(keys & {stem(w) for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]*", s)}) < need:
                s = parts[i - 1] + " " + s        # the subject is often named in the sentence before the figures
                if not asked_other_work and OTHER_WORK.search(s):
                    continue
            words = re.findall(r"[A-Za-z][A-Za-z0-9\-]*", s)
            have = {stem(w) for w in words}
            if len(keys & have) < need:
                continue
            if conditions and not conditions & {c.lower().replace("-", "") for c in CONDITIONS.findall(s)}:
                continue                          # about another condition than the one asked
            if len(number_check.numbers(s)) > max(6, len(words) // 2):
                continue                          # graph axis labels or a run of figures, not a statement
            new = values(s) - given - asked
            if not new:
                continue
            if given and not (values(s) & given or _same_measure(s, answer)):
                continue                          # numbers about something else (counts, years, sizes)
            if s[:1].islower():
                s = "…" + s                       # the page part starts mid-sentence
            out.append((frozenset(new), s, h["meta"]))
    # the same values said again (abstract, summary, conclusion, overlapping parts): keep the fullest one
    keep = []
    for vals, s, meta in sorted(out, key=lambda x: (-len(x[0]), x[1].startswith("…"))):
        if any(vals <= other for other, _, _ in keep):
            continue
        keep.append((vals, s, meta))
    order = {id(x[2]): i for i, x in enumerate(out)}
    return [(s, meta) for _, s, meta in sorted(keep, key=lambda x: order[id(x[2])])][:limit]


def _same_measure(sentence, answer):
    """Both talk in the same unit ('%', 'MPa', ...): a new value in the sentence is an alternative to the answer's."""
    units_s = {u for _, u in number_check.numbers(sentence) if u}
    units_a = {u for _, u in number_check.numbers(answer) if u}
    return bool(units_s & units_a)
