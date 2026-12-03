"""
school_app.py - question-and-answer screen for the school/company documents.

Run (rag-assistant env, from the project folder, after publish_docs.py):
    python3 school_app.py
then open the address it prints (add  ?__theme=dark  to the address for the dark theme).

Answers come only from the published documents, quote the page and revision, and carry a warning
when they rely on scanned data that nobody has checked yet. Old revisions are hidden unless asked for.
"""
import json
import os
import re
import time
from pathlib import Path

import chromadb

import calc_route
import number_check
import multi_value
from school_search import KnowledgeBase, QUESTION_FILLER, tokenize

KB_DIR = "./kb_chroma"
DOCS_DIR = Path(__file__).resolve().parent / "documents"   # the original files, opened when a source is clicked
COLLECTION_NAME = "school_company_kb"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = os.environ.get("RAG_MODEL", "qwen3.5:9b")    # the answering model (chosen over llama3.1:8b by test, Dec 2026); RAG_MODEL tries another one
N_RESULTS = 15       # with one place per table; 10 cut off the second answer of multi-answer questions
MAX_ANSWER_TOKENS = 600  # hard stop: a model stuck repeating itself must never hang the app
NUM_CTX = 8192          # Ollama's default window is much smaller; 10 sources + rules need room
MODEL_TIMEOUT = 120      # seconds to wait for Ollama before giving up on one request
# The prompt ends with 'ANSWER:'. A model sometimes keeps going and writes a second 'ANSWER:' block (seen live: a
# second, different value under the right one). Generation stops there, and anything after such a line is cut.
STOP_AT = ["\nANSWER:", "\nQUESTION:", "\nSOURCES:", "\nRules:"]
_PROMPT_ECHO = re.compile(r"\n\s*(?:ANSWER|QUESTION|SOURCES|STANDALONE QUESTION)\s*:", re.I)
KEEP_LOADED = os.environ.get("KEEP_MODEL_LOADED", "2h")       # Ollama unloads an idle model after 5 minutes by default; reloading made the next answer take ~60 s
MODEL_DOWN = ("The language model did not answer (it may be restarting or busy). "
              "Please wait a minute and ask again. If this keeps happening, tell the administrator.")
REFUSAL = "I don't have that information in the provided documents."
CLOSEST_ONLY = "**Closest match only (other documents say something different, see the list above):** "
EVERYTHING = "Everything"


def source_header(i, meta, note=None):
    parts = [f"SOURCE {i} - {meta.get('source')}, page {meta.get('page')}"]
    if meta.get("revision"):
        parts.append(f"revision {meta['revision']}")
    kind = {"table_row": "ROW", "table": "FULL TABLE"}.get(meta.get("type"))
    if kind:
        parts.append(kind)
    if note:
        parts.append(note)
    parts.append("CURRENT" if meta.get("current", "yes") == "yes" else "OLD REVISION - do not use unless asked")
    if meta.get("status") != "verified":
        parts.append("UNVERIFIED")
    if int(meta.get("flagged", 0)):
        parts.append("FLAGGED")
    return ", ".join(parts)


def build_prompt(question, hits):
    context = "\n\n---\n\n".join(f"{source_header(i, h['meta'], h.get('note'))}\n{h['text']}" for i, h in enumerate(hits, start=1))
    return f"""You answer questions for a school and a small company using ONLY the numbered sources below.

Rules:
1. Start with the answer in one or two sentences. Then give the source. Do not discuss sources you did not use.
2. If the answer is not in the sources, reply exactly: "{REFUSAL}" Never estimate, guess, infer a pattern, or use outside knowledge.
3. Quote numbers, units and limits EXACTLY as written in the sources. Never round, convert or rephrase them.
4. A source marked ROW is one row of a table, written as "Column: value; Column: value". When a ROW matches what the question names (for example Grade: B), take the answer from that row and from no other row. A source marked FULL TABLE is the whole table: use it to find which row a number falls in. For a table that lists ranges (such as "281-500"), find the row whose range contains the number; ranges include both ends. A header that says RANGE CHECK DONE BY THE PROGRAM is reliable: use that row. Never take a value from a neighbouring row.
5. Say which document and page each fact comes from, for example (HIP-STD-101_RevC.pdf, page 1).
6. If sources give different values for the same item because there are different revisions of a document, say so and use the value from the source marked CURRENT.
7. A source marked UNVERIFIED comes from a scan nobody has checked: you may use it, but say the value is unverified. A source marked FLAGGED failed an automatic check: say the value may be wrong. Do not call a source flagged or unverified unless its header says so.
8. If a calculation is needed, list the numbers you use and do the arithmetic step by step.
9. If the sources give more than one value for what is asked, because of different conditions (for example different methods, products, years, groups or test settings), give EVERY value with its condition and page. Do not pick only one.
10. Results that a document credits to other work (for example "studies [13]" or "Smith et al.") are not that document's own results. Use them only if the question asks about other studies.

SOURCES:
{context}

QUESTION: {question}

ANSWER:"""


def chunk_label(text):
    """'[Budget.pdf | page 1 | table 1 | Fees]' at the start of a chunk -> ('Budget.pdf · page 1 · table 1 · Fees', rest)."""
    m = re.match(r"^\[([^\]]*)\]\s*", text)
    if not m:
        return "", text
    return " · ".join(p.strip() for p in m.group(1).split("|") if p.strip()), text[m.end():]


def folded(summary, body):
    """A section staff can open when they want it (HTML <details>, rendered by the chat window)."""
    return f"\n\n<details><summary>{summary}</summary>\n\n{body}\n\n</details>"


def evidence_block(hits, max_tables=2, max_rows=3, used=None):
    """The actual table, rows or sentence from the documents, written by code, not by the model,
    so a person can check the answer even if the model got it wrong. When `used` (the chunks the
    answer cited) is given, only what those chunks belong to is shown: their tables, or, when the
    answer came from running text, that text itself (never an unrelated table)."""
    pool = hits
    if used:
        tabular = [h for h in used if h["meta"].get("type") in ("table", "table_row")]
        if not tabular:
            quotes = []
            for h in used[:2]:
                label, body = chunk_label(h["text"])
                quotes.append(f"*{label}*\n\n> " + re.sub(r"\s+", " ", body).strip())
            return folded("<b>Evidence:</b> the text this answer is based on", "\n\n".join(quotes))
        keys = {(h["meta"].get("source"), h["meta"].get("table")) for h in tabular}
        narrowed = [h for h in hits if (h["meta"].get("source"), h["meta"].get("table")) in keys]
        if narrowed:
            pool = narrowed
    tables = [h for h in pool if h["meta"].get("type") == "table"][:max_tables]
    items = tables or [h for h in pool if h["meta"].get("type") == "table_row"][:max_rows]
    if not items:
        return ""
    parts = []
    for h in items:
        label, body = chunk_label(h["text"])
        parts.append(f"*{label}*\n\n{body.strip()}")
    return folded("<b>Evidence from the documents</b> (check the answer against this)", "\n\n".join(parts))


# The model is told to cite 'SOURCE 3' and sees labels like CURRENT, ROW, FULL TABLE in its prompt. Those words
# mean nothing to staff, so they are removed from what is shown (cited_hits() reads the raw answer first).
_LABELS = re.compile(r"^(?:CURRENT|FULL TABLE|ROW|OLD REVISION.*|RANGE CHECK DONE BY THE PROGRAM.*)$")
_PLAIN = {"UNVERIFIED": "unverified", "FLAGGED": "may be wrong"}       # worth keeping, in plain words
_SOURCE_N = re.compile(r"\bSOURCES?\s+(\d+)", re.I)


def clean_answer(answer, hits=()):
    """The model's answer without prompt jargon:
    '(HIP-STD-101_RevC.pdf, page 1, revision C, CURRENT, SOURCE 8)' -> '(HIP-STD-101_RevC.pdf, page 1, revision C)';
    'According to SOURCE 2, ...' -> 'According to Budget.pdf, page 1, ...'. Labels are only removed inside brackets."""
    def where(n):
        n = int(n)
        if 0 < n <= len(hits):
            m = hits[n - 1]["meta"]
            return f"{m.get('source')}, page {m.get('page')}"
        return ""

    # lines that only repeat a source header or a chunk ('SOURCE: SOURCE 1 - x.pdf, page 1, CURRENT',
    # 'SOURCE 1 - x.pdf, page 1, ROW, CURRENT', '[x.pdf | page 1 | table 1] Grade: ...'): the sources and evidence show them
    out = re.sub(r"^\s*(?:SOURCES?\s*:\s*)?SOURCE\s+\d+\s*-\s*[^\n]*$", "", answer, flags=re.I | re.M)
    # a chunk header on its own line, then the chunk's text copied after it, up to the next blank line
    out = re.sub(r"^\s*\[[^\]\n]*\|\s*page[^\]\n]*\][^\n]*(?:\n(?!\s*\n)[^\n]*)*", "", out, flags=re.I | re.M)
    # a bracketed source on its own line: '[x.pdf, page 112, CURRENT]' -> '(x.pdf, page 112)'
    out = re.sub(r"^\s*\[([^\[\]\n|]+\.(?:pdf|docx?|pptx|xlsx)),\s*page\s*([\w\-]+)[^\]\n]*\]\s*$",
                 lambda m: f"({m.group(1).strip()}, page {m.group(2)})", out, flags=re.I | re.M)
    out = re.sub(r"^\s*SOURCES?\s*:\s*[^\n]*\.(?:pdf|docx?|pptx|xlsx)\b[^\n]*$", "", out, flags=re.I | re.M)

    def bracket(m):
        parts = [p.strip() for p in m.group(1).split(",")]
        named = any(re.search(r"\.(pdf|docx?|pptx|xlsx)\b", p, re.I) for p in parts)
        keep, refs = [], []
        for p in parts:
            src = _SOURCE_N.fullmatch(re.sub(r"\s*[-:]\s*$", "", p))
            if src:
                refs.append(src.group(1))
            elif p in _PLAIN:
                keep.append(_PLAIN[p])
            elif p and not _LABELS.match(p):
                keep.append(re.sub(r"^SOURCES?\s+\d+\s*[-:]\s*", "", p, flags=re.I))
        if not named:
            keep = [w for w in (where(r) for r in refs) if w] + keep
        # '(x.pdf, page 49, page 49)' -> '(x.pdf, page 49)': 'SOURCE 3' became 'x.pdf, page 49' and the model had
        # written 'page 49' as well, so the items are compared one by one
        keep = list(dict.fromkeys(item.strip() for k in keep for item in k.split(",") if item.strip()))
        return f"({', '.join(keep)})" if keep else ""

    # sentences about the prompt's labels ('This answer comes from the first source, which is marked CURRENT.')
    out = re.sub(r"[^.\n]*\b(?:marked|labell?ed)\s+(?:as\s+)?(?:CURRENT|ROW|FULL TABLE|OLD REVISION)\b[^.\n]*\.?", "", out)
    out = re.sub(r"^\s*Note:\s*$", "", out, flags=re.M)
    out = re.sub(r"\(([^()]*)\)", bracket, out)
    out = _SOURCE_N.sub(lambda m: where(m.group(1)) or "the documents", out)       # 'SOURCE 2' left in a sentence
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"[ \t]+([.,;])", r"\1", out)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


# Questions that need adding up or comparing many rows. The 8B model is unreliable at these (it has given a
# confident wrong "largest" and "fewest"), so the answer carries a warning and the table is shown underneath.
NEEDS_CALC = re.compile(r"\b(largest|biggest|highest|lowest|smallest|fewest|least|most(?! recent)|average|mean of|sum of|"
                        r"total number|in total|across all|whole school|combined|altogether|all sections|all grades|"
                        r"all departments)\b", re.I)
CALC_WARNING = ("This question needs adding up or comparing many rows, which this assistant is not reliable at. "
                "Check the answer against the table shown below.")





def short_name(source):
    """'HIP-STD-101_RevC.pdf' -> 'HIP-STD-101';  'Primary_Fees_Policy_2024.docx' -> 'Primary Fees Policy 2024'."""
    stem = Path(source).stem
    m = re.match(r"[A-Za-z]+(?:-[A-Za-z0-9]+)+", stem)
    return m.group(0) if m else stem.replace("_", " ")


def describe_lookalike(text, meta, query):
    """The part of a chunk that answers the question, short enough to compare across documents:
    for a table row its first cell (what the row is) plus the cells whose column names appear in the question;
    for a sentence the sentence itself."""
    body = text.split("] ", 1)[-1].strip()
    if meta.get("type") != "table_row":
        return re.sub(r"\s+", " ", body)[:160]
    wanted = {w for w in tokenize(query) if any(c.isalpha() for c in w)} - QUESTION_FILLER
    cells = [c.split(": ", 1) for c in body.split("; ")]
    cells = [c for c in cells if len(c) == 2]
    if not cells:
        return body[:160]
    # a column is named in the question when its words are; a word that several columns share ('head' in Head Height
    # and Head Width) counts for less than a word only one column has
    columns = [set(tokenize(k)) for k, _ in cells]
    share = {w: sum(w in c for c in columns) for c in columns for w in c}
    score = [sum(1 / share[w] for w in c & wanted) for c in columns]
    best = max(score[1:], default=0)
    keep = [cells[0]] + [cells[k] for k in range(1, len(cells)) if best and score[k] >= 0.6 * best]
    if len(keep) <= 1:                   # no column is named in the question: show the whole row
        keep = cells
    return "; ".join(f"{k}: {v}" for k, v in keep)


def distinct_values(kb, items, query):
    """How many different answers the look-alike documents give (the same value in two copies is one)."""
    return len({describe_lookalike(kb.docs[i], kb.metas[i], query) for _, i in items})


def lookalike_block(kb, items, query, max_groups=8, show_docs=4):
    """> warning lines: every different answer found, with the documents that give it, most common first."""
    groups = {}
    for src, i in items:
        groups.setdefault(describe_lookalike(kb.docs[i], kb.metas[i], query), []).append(short_name(src))
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    lines = [f"> ⚠ Several documents could answer this question ({len(items)} found). Here is what each one says; "
             f"look for the one you meant, or put its name or number in your question:"]
    for label, docs in ordered[:max_groups]:
        more = f" and {len(docs) - show_docs} more" if len(docs) > show_docs else ""
        lines.append(f"> - {label}  ({', '.join(docs[:show_docs])}{more})")
    if len(ordered) > max_groups:
        lines.append(f"> - ... and {len(ordered) - max_groups} more different values")
    return "\n".join(lines) + "\n"


def warnings_for(hits):
    notes = []
    if any(h["meta"].get("status") != "verified" for h in hits):
        notes.append("Part of this answer comes from data nobody has verified (a scanned page, or a table that failed an automatic check). Check the numbers on the original page.")
    if any(int(h["meta"].get("flagged", 0)) for h in hits):
        notes.append("Some values failed an automatic check (for example a row that does not add up). Treat them as possibly wrong.")
    if any(h["meta"].get("current", "yes") != "yes" for h in hits):
        notes.append("Some sources are OLD revisions.")
    return notes


def document_file(meta):
    """The original file a chunk came from: documents/<group>/<name>, or any group folder holding that name."""
    name = meta.get("source")
    if not name:
        return None
    first = DOCS_DIR / str(meta.get("group", "")) / name
    if first.is_file():
        return first
    for path in sorted(DOCS_DIR.glob(f"*/{glob_escape(name)}")):
        if path.parent.name not in ("personal_tests",):
            return path
    return None


def glob_escape(name):
    return re.sub(r"([*?\[])", r"[\1]", name)


def page_link(meta, text):
    """Markdown link that opens the original document at that page in a new browser tab (PDFs open at the page;
    Word files open at the start). Plain text if the file is no longer in documents/."""
    path = document_file(meta)
    if path is None:
        return text
    from urllib.parse import quote
    url = "/gradio_api/file=" + quote(path.resolve().as_posix(), safe="/:")
    first = re.match(r"\s*(\d+)", str(meta.get("page", "")))       # '2-3' (a table over two pages) opens at 2
    if path.suffix.lower() == ".pdf" and first:
        url += f"#page={first.group(1)}"
    return f"[{text}]({url})"


def sources_block(hits):
    """One line per document page. The tags cover EVERY retrieved chunk of that page: if any of them is
    unverified, flagged or old, the page is marked so."""
    pages = {}
    for h in hits:
        m = h["meta"]
        p = pages.setdefault((m.get("source"), m.get("page")), {"rev": m.get("revision"), "unv": False, "flag": False, "old": False})
        p["unv"] |= m.get("status") != "verified"
        p["flag"] |= bool(int(m.get("flagged", 0)))
        p["old"] |= m.get("current", "yes") != "yes"
    lines = []
    metas = {(h["meta"].get("source"), h["meta"].get("page")): h["meta"] for h in hits}
    for (source, page), p in pages.items():
        tags = [f"rev {p['rev']}"] if p["rev"] else []
        tags.append("UNVERIFIED" if p["unv"] else "verified")
        if p["old"]:
            tags.append("OLD REVISION")
        if p["flag"]:
            tags.append("FLAGGED")
        lines.append(f"- {page_link(metas[(source, page)], f'{source}, page {page}')} ({', '.join(tags)})")
    return "\n".join(lines)


def best_evidence(used, answer):
    """Of the chunks an answer cites, the ones that actually contain it. Citing 'x.docx, page 1' matches every chunk of
    that page (a sentence and a table); the evidence should be the one holding the answer's numbers and words."""
    if len(used) <= 1:
        return used
    want = set(tokenize(answer))
    nums = {w for w in want if any(c.isdigit() for c in w)}

    def score(h):
        have = set(tokenize(h["text"].split("] ", 1)[-1]))
        return 3 * len(nums & have) + len((want - nums) & have)

    best = max(score(h) for h in used)
    return [h for h in used if score(h) == best] if best else used


def cited_hits(hits, answer):
    """The retrieved chunks the answer names: by 'SOURCE 3', or by document name together with 'page 12'."""
    numbers = {int(n) for n in re.findall(r"SOURCE\s+(\d+)", answer, re.I)}
    pages = set(re.findall(r"pages?\s+(\d+(?:-\d+)?)", answer, re.I))
    out = []
    for i, h in enumerate(hits, start=1):
        m = h["meta"]
        if i in numbers or (str(m.get("source")) in answer and str(m.get("page")) in pages):
            out.append(h)
    return out


def sources_for_answer(hits, answer):
    """The source section shown under an answer: what the answer used, then (folded away) what else was looked at."""
    used = cited_hits(hits, answer)
    if not used:
        return "**Closest sources (the answer did not name one)** <sub>(click one to open that page)</sub>**:**\n" + sources_block(hits[:3])
    rest = [h for h in hits if h not in used]
    text = "**Sources used in this answer** <sub>(click one to open that page)</sub>**:**\n" + sources_block(used)
    seen = {(h["meta"].get("source"), h["meta"].get("page")) for h in used}
    others = []
    for h in rest:
        key = (h["meta"].get("source"), h["meta"].get("page"))
        if key not in seen:
            seen.add(key)
            others.append(page_link(h["meta"], f"{key[0]} p.{key[1]}"))
    return text + (folded("Also searched (not used in the answer)", ", ".join(others)) if others else "")


class ModelUnavailable(Exception):
    """Ollama did not answer (connection dropped, timed out, restarting)."""


def make_client(ollama):
    """An Ollama client that gives up after MODEL_TIMEOUT seconds instead of waiting forever."""
    return ollama.Client(timeout=MODEL_TIMEOUT) if hasattr(ollama, "Client") else ollama


_THINKS = {}


def thinks(ollama, model):
    """Whether the model writes out its reasoning before answering ('thinking' models such as Qwen3). Asked once
    per model from Ollama's own list of what the model can do; if Ollama cannot say, the model is left as it is."""
    if model not in _THINKS:
        try:
            _THINKS[model] = "thinking" in (getattr(ollama.show(model), "capabilities", None) or [])
        except Exception:                            # noqa: BLE001 - an older Ollama or a missing model
            _THINKS[model] = False
    return _THINKS[model]


def ask_model(ollama, retries=1, wait=5, **kwargs):
    """ollama.generate with one retry after a short pause. Raises ModelUnavailable if it still fails,
    so a dropped connection becomes a clear message and never a crash. A thinking model is asked to answer
    directly: its reasoning is slow and can use up the answer's token limit before the answer starts."""
    if kwargs.get("model") and "think" not in kwargs and thinks(ollama, kwargs["model"]):
        kwargs["think"] = False
    last = None
    for attempt in range(retries + 1):
        try:
            return ollama.generate(**kwargs)
        except Exception as e:                       # noqa: BLE001 - any connection or timeout problem
            last = e
            if attempt < retries:
                time.sleep(wait)
    raise ModelUnavailable(f"{type(last).__name__}: {last}") from last


def trim_answer(text):
    """The model's answer without a leading 'ANSWER:' and without anything after a second 'ANSWER:' / 'QUESTION:' block."""
    text = re.sub(r"<think>.*?(?:</think>|$)", "", text.strip(), flags=re.S | re.I)   # reasoning, if a model still shows it
    text = re.sub(r"^\s*ANSWER\s*:\s*", "", text.strip(), flags=re.I)
    return _PROMPT_ECHO.split(text, 1)[0].strip()


def first_question_line(text):
    """A rewritten follow-up is one line. Skip a 'Here is the question:' preamble and a 'STANDALONE QUESTION:' prefix."""
    for line in text.strip().splitlines():
        line = re.sub(r"^\s*(?:STANDALONE QUESTION|QUESTION)\s*:\s*", "", line.strip(), flags=re.I).strip().strip('"')
        if line and not line.endswith(":"):
            return line
    return ""


def warm_up(ollama, model=OLLAMA_MODEL):
    """Load the model into the GPU when the app starts, so the first staff question is not the slow one."""
    t = time.time()
    try:
        ask_model(ollama, retries=0, model=model, prompt="Reply with OK.", keep_alive=KEEP_LOADED,
                  options={"num_ctx": NUM_CTX, "num_predict": 1})
        print(f"Model {model} loaded in {time.time() - t:.0f} s and kept ready for {KEEP_LOADED}.", flush=True)
    except ModelUnavailable as e:
        print(f"WARNING: could not load {model} yet ({e}). The first question will be slow or fail; is Ollama running?", flush=True)


# Words that make a question depend on the earlier ones ('what about Grade 3?', 'is it the same for them?').
# A question without them is used exactly as typed: the model rewrote 'What was the final accuracy of the
# resnet models?' into a narrower question about ResNet-50 on one dataset, and dropped 'final'.
POINTS_BACK = re.compile(r"\b(it|its|it's|they|them|their|theirs|this|these|those|that one|that table|that model|"
                         r"that document|that page|the same|same|above|previous|previously|earlier|former|latter|"
                         r"he|she|his|her|him|ones?|else|too|also|instead|again)\b|^\s*(and|or|but|so|what about|"
                         r"how about|and for|why|how come|which one)\b|\b(different|differ|similar|compare|compared)\s*\??\s*$", re.I)


def needs_rewrite(message):
    """True for follow-ups that only make sense with the conversation; also very short questions ('Grade 3?')."""
    return bool(POINTS_BACK.search(message)) or len(re.findall(r"\w+", message)) <= 3


FOLLOWUP_PROMPT = "both"      # which question the model answers after a rewrite: "typed", "rewritten" or "both"


def prompt_question(message, query):
    """The question put in the model's prompt. The search always uses the rewritten query. 'both': the rewritten
    question, plus what was typed, so the model has the full question and can still see the user's own words."""
    if query == message or FOLLOWUP_PROMPT == "typed":
        return message
    if FOLLOWUP_PROMPT == "rewritten":
        return query
    return f'{query} (a follow-up question; the user typed: "{message}")'


def rewrite_query(message, history, ollama):
    """Make a follow-up question stand on its own. Questions that already do are left exactly as typed."""
    if not history or not needs_rewrite(message):
        return message
    transcript = "".join(f"{t.get('role', 'unknown').capitalize()}: {t.get('content', '')}\n\n" for t in history[-8:])
    prompt = f"""Given this conversation history and a new message, rewrite the new message as a standalone question that makes sense without the history. Resolve vague references ("it", "that table", "the same for Grade 3") into specific terms. Only name what the references point to: do NOT put values, numbers or answers from the conversation into the question. If it is already standalone, return it unchanged. Return ONLY the rewritten question.

HISTORY:
{transcript}
NEW MESSAGE: {message}

STANDALONE QUESTION:"""
    out = ask_model(ollama, model=OLLAMA_MODEL, prompt=prompt, keep_alive=KEEP_LOADED,
                    options={"temperature": 0, "num_ctx": NUM_CTX, "num_predict": 120, "stop": STOP_AT})
    return first_question_line(out["response"]) or message


EXAMPLES = ["What is the total fee per term for Grade 6?",
            "What is the minimum yield strength for property class 8.8?",
            "For a lot of 300 units, what sample size is required?"]


def load_examples(path=Path(__file__).with_name("examples.txt")):
    """The example questions on the welcome screen: one per line in examples.txt (next to this file), so the
    school can show questions about its own documents. Without the file, the built-in examples are used."""
    try:
        lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        return lines[:4] or EXAMPLES
    except OSError:
        return EXAMPLES
THINKING = "*Searching the documents... (this usually takes a few seconds)*"
NO_DOCUMENTS = ("No documents have been added yet, so there is nothing to search. Add documents in the "
                "**Manage documents** tab (at the top of the page), then ask again.")
WELCOME = """### Ask a question about the documents

Type your question in the box below and press **Enter** (or click **Ask**).
Or click one of these examples to try it:"""
WARNING = ("⚠ **The assistant can make mistakes.** Before you use an answer, open the document and page listed under "
           "**Sources** and check it there.")
REMINDER = "\n\n<sub>⚠ Check this answer on the source pages listed above before relying on it.</sub>"
HELP = """**How to use**
1. Type a question in the box at the bottom, for example *What is the late fee for school fees?*
2. Press **Enter** or click **Ask**. The answer appears in a few seconds.
3. Under each answer you see the **Sources**: the document and page it came from. Click a source to open that page of the original document in a new tab. Click **Evidence** to see the table or text itself.
4. A **⚠** note means: be careful, check that number on the original page.
5. For a follow-up you can just ask, for example *And for Grade 7?* To start a new topic, click **New conversation**.

**Tips**
- Name the document or product if you know it, for example *HIP-STD-101* or *Staff Handbook*.
- Ask one thing at a time.
- If the answer says it does not have the information, try other words or name the document."""
CSS = """
.gradio-container {max-width: 1280px !important; margin: 0 auto !important;}
#chat table td:first-child, #chat table th:first-child {white-space: nowrap;}
#chat details {margin-top: 0.6em;}
#chat summary {cursor: pointer;}
#chat button.example {border: 1px solid var(--border-color-primary); border-radius: var(--radius-lg);
                      background: var(--background-fill-secondary); padding: 0.8em 1em;}
#chat button.example:hover {border-color: var(--color-accent);}
#chat button[aria-label="Clear"] {display: none;}
#question textarea {border: 2px solid var(--color-accent) !important; font-size: 1.05em; min-height: 3em;}
#warning {border-left: 4px solid var(--color-accent); padding-left: 0.8em;}
"""
FOCUS_QUESTION = "() => { const t = document.querySelector('#question textarea'); if (t) { t.focus(); } }"


def message_text(content):
    """Chat history content as plain text (Gradio may hand back a string or a list of parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return " ".join(message_text(c) for c in content)
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or "")
    return str(content or "")


def scope_label(group):
    return "All documents" if group == EVERYTHING else group.replace("_", " ").capitalize()


def scope_choices(groups):
    """The 'Search in' options: everything, then each group."""
    return [(scope_label(g), g) for g in [EVERYTHING] + [g for g in groups if g != EVERYTHING]]


def build_demo(respond_fn, groups, examples=None, admin=None):
    """The screen. respond_fn(message, history, scope, include_old, verified_only) -> reply text.
    admin (an AdminActions) adds the 'Manage documents' tab; without it only the question page is shown."""
    import gradio as gr
    examples = examples or load_examples()

    def add_question(message, history):
        message = (message or "").strip()
        if not message:
            return gr.update(), history
        history = list(history or []) + [{"role": "user", "content": message},
                                         {"role": "assistant", "content": THINKING}]
        return "", history

    def answer(history, scope, include_old, verified_only):
        history = list(history or [])
        if len(history) < 2 or message_text(history[-1].get("content")) != THINKING:
            return history                                    # nothing new was asked
        question = message_text(history[-2]["content"])
        earlier = [{"role": t["role"], "content": message_text(t["content"])} for t in history[:-2]
                   if message_text(t.get("content")) != THINKING]
        try:
            reply = respond_fn(question, earlier, scope, include_old, verified_only)
        except Exception as e:                                # never leave staff with a frozen 'Searching...'
            print(f"[error] {type(e).__name__}: {e}", flush=True)
            reply = "Something went wrong while answering. Please ask again; if it keeps happening, tell the administrator."
        history[-1] = {"role": "assistant", "content": reply}
        return history

    def example_clicked(history, evt: gr.SelectData):
        return add_question(message_text(evt.value.get("text") if isinstance(evt.value, dict) else evt.value), history)

    choices = scope_choices(groups)
    with gr.Blocks(title="Document Assistant", fill_height=True, analytics_enabled=False) as demo:  # offline PC: no usage reports
        gr.Markdown("# Document Assistant\nQuestions about the school and company documents.")
        with gr.Tabs():
            with gr.Tab("Ask a question"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=360):
                        # the chat fits the window, so the question box below it never drops off the screen
                        chat = gr.Chatbot(elem_id="chat", show_label=False, height="calc(100vh - 400px)", min_height=200,
                                          layout="panel", placeholder=WELCOME, examples=[{"text": q} for q in examples],
                                          buttons=["copy"], feedback_options=None)
                        gr.Markdown(WARNING, elem_id="warning")
                        with gr.Row(equal_height=True):
                            box = gr.Textbox(label="Type your question here",
                                             placeholder="For example: What is the total fee per term for Grade 6?",
                                             elem_id="question", scale=8, autofocus=True, lines=1, max_lines=4)  # lines=1: Enter sends
                            ask = gr.Button("Ask", variant="primary", scale=1, min_width=100, size="lg")
                    with gr.Column(scale=1, min_width=260):
                        gr.Markdown("### Search options")
                        scope = gr.Radio(choices, value=EVERYTHING, label="Search in",
                                         info="Click to choose which documents are searched.")
                        include_old = gr.Checkbox(False, label="Include old revisions",
                                                  info="Tick to also search superseded versions of documents.")
                        verified_only = gr.Checkbox(False, label="Only checked documents",
                                                    info="Tick to skip scanned pages nobody has checked yet.")
                        new_chat = gr.Button("New conversation", variant="secondary")
                        with gr.Accordion("How to use", open=False):
                            gr.Markdown(HELP)
            if admin is not None:
                with gr.Tab("Manage documents"):
                    build_admin_tab(gr, admin, scope=scope, demo=demo)

        settings = [scope, include_old, verified_only]
        for trigger in (box.submit, ask.click):
            (trigger(add_question, [box, chat], [box, chat], queue=False)
             .then(answer, [chat] + settings, chat)
             .then(None, None, None, js=FOCUS_QUESTION))
        (chat.example_select(example_clicked, [chat], [box, chat], queue=False)
         .then(answer, [chat] + settings, chat)
         .then(None, None, None, js=FOCUS_QUESTION))
        new_chat.click(lambda: ([], ""), None, [chat, box], queue=False).then(None, None, None, js=FOCUS_QUESTION)
    return demo


ADMIN_HELP = """**Adding a document takes four steps:** choose the file, choose its group (or type a new group name),
click **Read the document** and look at the review, then click **Add to the assistant**.
A backup of the assistant's memory is made automatically before every change."""
DOC_COLUMNS = ["Document", "Group", "Revision", "Current?", "Parts", "Unchecked parts"]


class AdminActions:
    """What the Manage documents tab does, on the running app's knowledge base (uses admin_docs.py)."""

    def __init__(self, kb, collection, kb_dir, model_client=None):
        import admin_docs
        self.ad, self.kb, self.collection, self.kb_dir = admin_docs, kb, collection, kb_dir
        self.client = model_client               # the Ollama client: paused while a document is read

    def pause_model(self):
        """Take the language model out of memory (Ollama keep_alive=0). The next question loads it again."""
        if self.client is None:
            return False
        try:
            self.client.generate(model=OLLAMA_MODEL, prompt="", keep_alive=0)
            print("[admin] language model paused to free memory", flush=True)
            return True
        except Exception as e:                   # noqa: BLE001 - never stop the upload because of this
            print(f"[admin] could not pause the model ({e})", flush=True)
            return False

    def resume_model(self):
        """Load the model again in the background, so the next question is fast and the screen doesn't wait."""
        if self.client is not None:
            import threading
            threading.Thread(target=warm_up, args=(self.client,), daemon=True).start()

    def groups(self):
        """Groups offered for a new document: those in the assistant (school and company on a new installation)."""
        return self.kb.groups() or ["school", "company"]

    def rename_group(self, old, new):
        b = self.backup()
        try:
            name, n, packages, note = self.ad.rename_group(old, new, self.collection)
        finally:
            self.changed()                      # also after a refusal: the screen shows what is really there
        return name, n, note, b

    def rows(self):
        return [[d["document"], d["group"], d["revision"] or "-", "yes" if d["current"] == "yes" else "OLD",
                 d["parts"], d["unchecked"]] for d in self.ad.documents(self.collection)]

    def names(self):
        return [d["document"] for d in self.ad.documents(self.collection)]

    def changed(self):
        self.kb.reload()                        # questions use the change at once

    def backup(self):
        return self.ad.backup(self.kb_dir)


def group_choices(groups):
    return [(scope_label(g), g) for g in groups]


def build_admin_tab(gr, admin, scope=None, demo=None):
    pending = gr.State(None)                    # the converted file waiting for 'Add to the assistant'
    gr.Markdown("### Add a document\n" + ADMIN_HELP)
    with gr.Row(equal_height=False):
        upload = gr.File(label="1. Choose a file (PDF, Word, PowerPoint or Excel)", file_types=[".pdf", ".docx", ".pptx", ".xlsx"],
                         type="filepath")
        with gr.Column():
            group = gr.Radio(group_choices(admin.groups()), value=admin.groups()[0],
                             label="2. Which documents does it belong to?")
            new_group = gr.Textbox(label="...or a new group", placeholder="for example: exams",
                                   info="Type a name only to start a new group; leave it empty to use the choice above.")
            is_old = gr.Checkbox(False, label="This is an OLD revision",
                                 info="Tick only if a newer version of this document is already in the assistant.")
            read_btn = gr.Button("3. Read the document", variant="primary")
    progress = gr.Textbox(label="Progress", lines=5, max_lines=10, interactive=False, autoscroll=True)
    review_md = gr.Markdown()
    add_btn = gr.Button("4. Add to the assistant", variant="primary", interactive=False)
    add_msg = gr.Markdown()

    gr.Markdown("### Documents in the assistant")
    table = gr.Dataframe(value=admin.rows(), headers=DOC_COLUMNS, interactive=False, wrap=True)
    with gr.Row(equal_height=True):
        pick = gr.Dropdown(admin.names(), label="Choose a document", scale=3)
        approve_btn = gr.Button("Mark as checked", scale=1)
        old_btn = gr.Button("Mark as old revision", scale=1)
        remove_btn = gr.Button("Remove from the assistant", variant="stop", scale=1)
    confirm = gr.Checkbox(False, label="Yes, remove this document from the assistant (its file is kept and can be added again)")
    manage_msg = gr.Markdown()
    gr.Markdown("### Rename a group\nChanges the group's name everywhere (search options, list above, documents folder). "
                "Nothing is read again; a backup is made first.")
    with gr.Row(equal_height=True):
        old_group = gr.Dropdown(admin.kb.groups(), label="Group", scale=2)
        renamed = gr.Textbox(label="New name", placeholder="for example: primary_school", scale=2)
        rename_btn = gr.Button("Rename group", scale=1)
    rename_sure = gr.Checkbox(False, label="Yes, rename this group")
    rename_msg = gr.Markdown()
    with gr.Row():
        backup_btn = gr.Button("Make a backup now", scale=1)
        backup_msg = gr.Markdown()
    gr.Markdown("### Free the computer's memory")
    with gr.Row():
        off_btn = gr.Button("Turn the answering model off", scale=1)
        off_msg = gr.Markdown("It turns itself off after " + KEEP_LOADED.replace("h", " hour(s)") + " without questions, "
                              "and back on with the next question (the first answer then takes a little longer).")

    def read(path, grp, typed, old):
        if not path:
            yield "", "⚠ First choose a file (step 1).", gr.update(interactive=False), None
            return
        try:
            if (typed or "").strip():
                grp = admin.ad.clean_group(typed)
            saved, note = admin.ad.save_upload(path, os.path.basename(path), grp)
        except (ValueError, OSError) as e:
            yield "", f"⚠ {e}", gr.update(interactive=False), None
            return
        log = [f"Saved as {saved.parent.name}/{saved.name}. {note}".strip()]
        if admin.pause_model():
            log.append("The answering model is paused while the document is read (this frees memory). "
                       "Please don't ask questions until it has finished: a question would load the model again.")
        log.append("Reading the document (large files are read 50 pages at a time and take several minutes)...")
        yield "\n".join(log), "", gr.update(interactive=False), None
        ok = False
        try:
            for item in admin.ad.convert_stream(saved, grp, superseded=old):
                if isinstance(item, tuple):
                    ok = item[1]
                else:
                    log.append(item)
                    yield "\n".join(log[-40:]), "", gr.update(interactive=False), None
        finally:
            admin.resume_model()                 # also when reading fails or the page is closed
        staged = admin.ad.staging_file(saved)
        if not ok or not staged.exists():
            yield "\n".join(log[-40:]), "⛔ The document could not be read. See the progress box; tell the person who installed the assistant.", gr.update(interactive=False), None
            return
        verdict, md = admin.ad.review(json.loads(staged.read_text(encoding="utf-8")))
        label = "4. Add to the assistant" if verdict != "poor" else "4. Add to the assistant anyway"
        yield "\n".join(log[-40:]) + "\nDone.", md, gr.update(interactive=True, value=label), str(staged)

    def refreshed_groups(scope_value=None):
        """New choices for every list of groups on the screen, after a document was added or a group renamed."""
        groups = admin.groups()
        out = [gr.update(choices=group_choices(groups), value=groups[0]), gr.update(choices=admin.kb.groups(), value=None)]
        if scope is not None:
            out.append(gr.update(choices=scope_choices(admin.kb.groups()), **({"value": scope_value} if scope_value else {})))
        return out

    def add(staged):
        if not staged:
            return ["⚠ Read a document first (step 3).", gr.update(), gr.update(), gr.update(interactive=False), None,
                    gr.update()] + [gr.update()] * len(group_outputs)
        b = admin.backup()
        source, n = admin.ad.publish(staged, admin.collection, admin.kb.embed)
        admin.changed()
        msg = f"✅ **{source}** was added ({n} parts). You can ask questions about it now." + (f" Backup made: {b.name}." if b else "")
        return [msg, admin.rows(), gr.update(choices=admin.names()), gr.update(interactive=False), None, ""] + refreshed_groups()

    def rename(old, new, sure):
        if not old:
            return ["⚠ First choose the group to rename.", gr.update(), False] + [gr.update()] * len(group_outputs)
        if not (new or "").strip():
            return ["⚠ Type the new name.", gr.update(), False] + [gr.update()] * len(group_outputs)
        if not sure:
            return ["⚠ Tick the box 'Yes, rename this group' first.", gr.update(), False] + [gr.update()] * len(group_outputs)
        try:
            name, n, note, b = admin.rename_group(old, new)
        except ValueError as e:
            return [f"⚠ {e}", gr.update(), False] + [gr.update()] * len(group_outputs)
        msg = (f"✅ Group **{old}** is now **{name}** ({n} parts). {note}" + (f" Backup made first: {b.name}." if b else "")
               + " In 'Search in' the choice is now called " + scope_label(name) + ".")
        return [msg, admin.rows(), False] + refreshed_groups(scope_value=EVERYTHING)

    def act(kind, source, sure):
        if not source:
            return "⚠ First choose a document in the list.", gr.update(), gr.update(), False
        if kind == "remove" and not sure:
            return "⚠ Tick the box 'Yes, remove this document' first.", gr.update(), gr.update(), False
        b = admin.backup()
        try:
            if kind == "approve":
                n = admin.ad.approve(source, admin.collection)
                msg = f"✅ **{source}** is marked as checked ({n} parts)."
            elif kind == "old":
                n = admin.ad.supersede(source, admin.collection)
                msg = f"✅ **{source}** is marked as an old revision. Answers now prefer the current version."
            else:
                n = admin.ad.remove(source, admin.collection)
                msg = f"✅ **{source}** was removed from the assistant ({n} parts). Its file is kept."
        except SystemExit as e:                  # find_package() stops with a message when the converted copy is missing
            msg = f"⛔ {e}"
        admin.changed()
        if b:
            msg += f" Backup made first: {b.name}."
        return msg, admin.rows(), gr.update(choices=admin.names(), value=None if kind == "remove" else source), False

    def make_backup():
        b = admin.backup()
        return f"✅ Backup made: {b}" if b else "⚠ Nothing to back up yet."

    def turn_off():
        if admin.pause_model():
            return "✅ The answering model is off. It turns on again by itself with the next question."
        return "⚠ Could not reach the model server; it may already be off."

    off_btn.click(turn_off, None, off_msg)
    group_outputs = [group, old_group] + ([scope] if scope is not None else [])
    read_btn.click(read, [upload, group, new_group, is_old], [progress, review_md, add_btn, pending])
    add_btn.click(add, [pending], [add_msg, table, pick, add_btn, pending, new_group] + group_outputs)
    rename_btn.click(rename, [old_group, renamed, rename_sure], [rename_msg, table, rename_sure] + group_outputs)

    def on_page_load():
        """The screen is built once when the app starts: show what is in the assistant now, after adds and renames."""
        return [admin.rows(), gr.update(choices=admin.names())] + refreshed_groups()
    if demo is not None:
        demo.load(on_page_load, None, [table, pick] + group_outputs, queue=False)
    approve_btn.click(lambda s, c: act("approve", s, c), [pick, confirm], [manage_msg, table, pick, confirm])
    old_btn.click(lambda s, c: act("old", s, c), [pick, confirm], [manage_msg, table, pick, confirm])
    remove_btn.click(lambda s, c: act("remove", s, c), [pick, confirm], [manage_msg, table, pick, confirm])
    backup_btn.click(make_backup, None, backup_msg)


def launch(demo, **kwargs):
    """Theme, styling and footer are launch() settings in Gradio 6."""
    import gradio as gr
    # system fonts only: the school PC runs offline, so nothing may be fetched from the internet
    F = gr.themes.Font
    theme = gr.themes.Soft(font=[F("Segoe UI"), F("Ubuntu"), F("Cantarell"), F("DejaVu Sans"), F("system-ui"),
                                 F("Arial"), F("sans-serif")],          # Windows, then Ubuntu's own fonts
                           font_mono=[F("Consolas"), F("Ubuntu Mono"), F("DejaVu Sans Mono"), F("ui-monospace"),
                                      F("monospace")])
    kwargs.setdefault("allowed_paths", [str(DOCS_DIR)])     # only the documents folder can be opened from a link
    demo.launch(theme=theme, css=CSS, footer_links=[], **kwargs)


def load_kb(kb_dir=KB_DIR):
    """Open the published knowledge base. Shared by the app and evaluate.py."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    embed = lambda texts: model.encode(texts, show_progress_bar=False).tolist()
    # created empty on a new installation: the admin adds the first documents in the "Manage documents" tab
    collection = chromadb.PersistentClient(path=kb_dir).get_or_create_collection(COLLECTION_NAME)
    kb = KnowledgeBase(collection, embed)
    kb.db_file = f"{kb_dir}/chroma.sqlite3"
    kb.reload()
    return kb, collection


def generate_answer(kb, ollama, query, question, scope=EVERYTHING, include_old=False,
                    verified_only=False, model=OLLAMA_MODEL):
    """Search + ask the model. Returns (answer, hits). The app and evaluate.py both use this,
    so what is tested is exactly what the staff see."""
    hits = kb.search(query, N_RESULTS, None if scope == EVERYTHING else scope, include_old, verified_only)
    if not hits:
        return REFUSAL, []
    calc = calc_route.answer(kb, hits, query)          # totals/averages/largest across a table: computed, not guessed
    if calc:
        text, table = calc
        return text, [table] + [h for h in hits if h.get("id") != table["id"]]
    out = ask_model(ollama, model=model, prompt=build_prompt(question, hits), keep_alive=KEEP_LOADED,
                    options={"temperature": 0, "num_ctx": NUM_CTX, "num_predict": MAX_ANSWER_TOKENS, "stop": STOP_AT})
    answer = trim_answer(out["response"])
    if answer.startswith(REFUSAL) and len(answer) < len(REFUSAL) + 40:
        return REFUSAL, hits
    return answer, hits


def pretty_number(label):
    """'40000' -> '40,000'; '240 MPa' stays as it is."""
    head, _, rest = label.partition(" ")
    try:
        if "." not in head and len(head) > 4:
            head = f"{int(head):,}"
    except ValueError:
        pass
    return (head + " " + rest).strip()


def doc_label(kb, src):
    """How a person knows the document: 'MIL-STD-167-1A (report3.pdf)' when the file name does not say what it is,
    else the short file name ('HIP-STD-205')."""
    codes = [c for c in getattr(kb, "doc_codes", {}).get(src, ()) if c.lower() not in src.lower()]
    return f"{codes[0]} ({src})" if codes else short_name(src)


def document_mismatch(kb, question, answer, hits):
    """The question names a document but the answer cites only other documents: an answer about the wrong
    document. Seen in testing: asked who approved Revision B of HIP-STD-205 (there is none), the model gave the
    approver of Revision B of HIP-STD-101."""
    find = getattr(kb, "named_sources", None)
    named = set(find(question)) if find else set()
    cited = {h["meta"].get("source") for h in cited_hits(hits, answer)}
    if not named or not cited:
        return []
    names = ", ".join(sorted({doc_label(kb, n) for n in named}))
    other = ", ".join(sorted({doc_label(kb, c) for c in cited - named}))
    if not named & cited:
        return [f"Your question names **{names}**, but this answer comes from **{other}**. It may be about the wrong "
                f"document; check whether {names} says this at all."]
    if cited - named:   # seen in use: a MIL-STD-167-1A question answered partly from MIL-STD-810H, which copies its text
        return [f"Part of this answer comes from **{other}**, not from **{names}** that your question names. "
                f"Check those parts in {names} itself."]
    return []


def number_warnings(question, answer, used):
    """Warnings for numbers the cited pages don't contain and for sums the model got wrong."""
    if calc_route.CALC_DONE in answer:
        return []                                  # the program did the arithmetic itself
    missing, wrong = number_check.check(question, answer, " ".join(h["text"] for h in used))
    out = [f"The calculation {w} is wrong. Work it out again from the original document." for w in wrong]
    if missing:
        shown = ", ".join(f'"{pretty_number(m)}"' for m in missing[:4])
        out.append(f"The number{'s' if len(missing) > 1 else ''} {shown} could not be found on the cited "
                   f"page{'s' if len(used) > 1 else ''}. Check the original document before using "
                   f"{'them' if len(missing) > 1 else 'it'}.")
    return out


def also_found_block(found):
    """Other values for the same question, quoted from the documents by the program (multi_value.py)."""
    if not found:
        return ""
    lines = []
    for sentence, meta in found:
        where = page_link(meta, f"{meta.get('source')}, page {meta.get('page')}")
        lines.append(f'> "{sentence}" ({where})')
    return ("\n\n**Also found in the documents** <sub>(the answer may have left this out, or it may be about a "
            "different setting; quoted word for word)</sub>:\n\n" + "\n>\n".join(lines))


def build_reply(kb, ollama, message, history, scope, include_old, verified_only):
    """Everything staff see for one question. Never raises because the model server is down."""
    t0 = time.time()
    stamp = getattr(kb, "_stamp", None)
    kb.refresh_if_changed()          # picks up newly published / approved documents
    if not kb.docs:
        return NO_DOCUMENTS
    t1 = time.time()
    try:
        query = rewrite_query(message, history, ollama)
        t2 = time.time()
        answer, hits = generate_answer(kb, ollama, query, prompt_question(message, query), scope, include_old, verified_only)
    except ModelUnavailable:
        return MODEL_DOWN
    t3 = time.time()
    if answer == REFUSAL:
        return REFUSAL                  # a refusal needs no warnings or source list
    text = ""
    used = cited_hits(hits, answer) or hits      # warn about what the answer used; if it names nothing, about everything
    warn = warnings_for(used)
    if NEEDS_CALC.search(message) and calc_route.CALC_DONE not in answer:
        warn = [CALC_WARNING] + warn               # the model did the sums: warn (when the program did them, no need)
    warn = number_warnings(message, answer, used) + warn
    warn = document_mismatch(kb, query, answer, hits) + warn
    similar = [] if calc_route.CALC_DONE in answer else kb.lookalikes(query, hits, used[0]["meta"].get("source"), include_old)
    if similar and distinct_values(kb, similar, query) < 2:
        similar = []                     # every candidate document says the same thing: nothing to warn about
    if similar:                          # no document named, and several hold the same kind of fact: show every value
        text += lookalike_block(kb, similar, query) + "\n"
    if warn:
        text += "".join(f"> ⚠ {w}\n" for w in warn) + "\n"
    shown = clean_answer(answer, hits)
    if similar:                          # the answer is one document's value, not the only one: say so
        text += CLOSEST_ONLY + shown
    else:
        text += shown
    if calc_route.CALC_DONE not in answer:
        text += also_found_block(multi_value.also_found(message, answer, hits))
    if query != message:
        text += f"\n\n<sub>Understood as: \"{query}\"</sub>"
    out = text + evidence_block(hits, used=best_evidence(cited_hits(hits, answer), answer)) + f"\n\n{sources_for_answer(hits, answer)}" + REMINDER
    print(f"[question] answered in {time.time() - t0:.1f}s (follow-up rewrite {t2 - t1:.1f}s, search and model {t3 - t2:.1f}s)"
          f"{' after reloading new documents' if getattr(kb, '_stamp', None) != stamp else ''}", flush=True)
    return out


def main():
    import argparse
    # The school PC is offline: never try the internet for the embedding model or Gradio usage reports.
    # (The model must already be downloaded; the install script does that.)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

    ap = argparse.ArgumentParser(description="School and company assistant")
    ap.add_argument("--kb-dir", default=KB_DIR, help=f"which knowledge base to open (default {KB_DIR})")
    args = ap.parse_args()
    import ollama
    print("Loading embedding model...")
    kb, collection = load_kb(args.kb_dir)
    client = make_client(ollama)
    print("Loading the language model...")
    warm_up(client)
    print(f"Ready. {collection.count()} chunks, groups: {', '.join(kb.groups())}")

    def respond(message, history, scope, include_old, verified_only):
        return build_reply(kb, client, message, history, scope, include_old, verified_only)

    demo = build_demo(respond, kb.groups(), admin=AdminActions(kb, collection, args.kb_dir, model_client=client))
    launch(demo)


if __name__ == "__main__":
    main()
