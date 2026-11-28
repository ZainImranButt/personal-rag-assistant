"""
school_search.py - search over the school/company knowledge base (./kb_chroma).

Same idea as your personal app (dense search + BM25 keyword search, combined by reciprocal rank
fusion), plus filters: current revisions only, one group only, verified documents only.
No Gradio or Ollama in here, so it can be tested on its own.
"""
import os
import re

import numpy as np

POOL = 30      # candidates taken from each of the two searches
DISTINCT_TABLES = True   # one place per table in the results (see KnowledgeBase.distinct)
NEAR_COPY = 1.0          # off: near-identical pages (spring tables for configurations 1, 2, 3) often hold the DIFFERENT values a question needs
RRF_K = 60     # same constant as rag_app.py
UNVERIFIED_FACTOR = 0.92   # score multiplier for scans nobody has checked
FLAGGED_FACTOR = 0.90      # extra multiplier for chunks that failed an automatic check
RANGE_SCORE = 0.05         # above any normal fused score (max about 0.033): a matching range row leads the list
RANGE_MAX = 4              # at most this many range rows are forced in
DOC_WEIGHT = 3             # a question that names a document gets that document's best chunks, weighted like 3 extra searches
DOC_TOP = 8                # best chunks taken from each named document
DOC_MAX = 3                # at most this many documents named in one question
_REV_TOKEN = re.compile(r"rev[a-z0-9]{0,2}|v\d+|superseded|obsolete|old|draft|copy")
AMBIG_LOOK_AT = 10          # the best hits that are inspected ...
AMBIG_MIN_DOCS = 2         # ... and the number of different documents among them that makes a question ambiguous
AMBIG_SHOW = 5             # how many of those documents the reply lists
AMBIG_POOL = 60            # best keyword matches in the whole database that are also checked for look-alikes
GENERIC_KEY_WORDS = {"size", "range", "number", "total", "value", "no", "of", "the"}

QUESTION_FILLER = {"what", "is", "the", "of", "a", "an", "for", "in", "to", "and", "how", "many", "much", "does", "do", "are",
                   "apply", "applies", "which", "when", "at", "after", "under", "per", "be", "required", "can", "i", "it",
                   "was", "were", "on", "or", "with", "from", "by", "there", "this", "that", "have", "has", "me", "my"}
_WHOLE_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.]*\d)")
_RANGE_CELL = re.compile(r"^\s*(\d[\d,]*(?:\.\d+)?)\s*(?:-|\u2013|to)\s*(\d[\d,]*(?:\.\d+)?)\s*$")
_QUERY_TOKEN = re.compile(r"[a-z]+|\d[\d,]*(?:\.\d+)?")


def _num(text):
    return float(text.replace(",", ""))


def parse_ranges(text):
    """From a row sentence like '[doc | page 1 | table 2] Lot Size: 501-1200; Sample Size: 80'
    return [(key_words, low, high)] for every cell whose value is a range such as 501-1200."""
    body = text.split("] ", 1)[-1]
    found = []
    for cell in body.split("; "):
        key, sep, value = cell.partition(": ")
        m = _RANGE_CELL.match(value) if sep else None
        if m:
            words = {w.rstrip("s") for w in tokenize(key)} - GENERIC_KEY_WORDS
            if words and float(_num(m.group(1))) <= _num(m.group(2)):
                found.append((words, _num(m.group(1)), _num(m.group(2))))
    return found


def query_numbers_near_words(query):
    """[(word, number)] for numbers written within 3 words after a word, e.g. 'lot of 600' -> ('lot', 600).
    Plurals are cut to the singular. A number that belongs to something else ('20 bolts ... a lot of 100')
    is not paired with 'lot'."""
    toks = _QUERY_TOKEN.findall(query.lower())
    pairs = []
    for i, t in enumerate(toks):
        if t[0].isdigit():
            continue
        for j in range(i + 1, min(i + 4, len(toks))):
            if toks[j][0].isdigit():
                pairs.append((t.rstrip("s"), _num(toks[j])))
    return pairs


_MIXED = re.compile(r"[a-z]+|\d+")
_NOT_PLURAL = {"series", "species", "does", "goes", "news", "always", "perhaps", "whereas", "this", "plus", "minus",
               "bias", "atlas", "canvas", "lens", "chaos", "thus"}
_KEEP_S = re.compile(r"(?:ss|us|is|ous|ics|ess)$")


def plural_to_singular(tok):
    """'accuracies' -> 'accuracy', 'rates' -> 'rate', 'blocks' -> 'block'; 'class', 'status', 'analysis' stay.
    Only plain plurals: the search must not merge words that mean different things."""
    if len(tok) <= 3 or not tok.isalpha() or _KEEP_S.search(tok) or tok in _NOT_PLURAL:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith(("ches", "shes", "xes", "sses")):
        return tok[:-2]
    if tok.endswith("s"):
        return tok[:-1]
    return tok


def tokenize(text):
    """Words and numbers. Underscores split words too, so the question 'HIP-STD-101' matches the stored file
    name 'HIP-STD-101_RevC.pdf' (with \\w+ it was indexed as the single word '101_revc' and never matched).
    A word that mixes letters and digits also counts as its parts, so 'ResNet50' matches 'ResNet-50' and
    'M20' matches 'M-20' (a report wrote both and the search missed the sentence with the other spelling)."""
    out = []
    for tok in re.findall(r"[^\W_]+", text.lower()):
        out.append(plural_to_singular(tok))
        if not tok.isalpha() and not tok.isdigit():
            out.extend(p for p in _MIXED.findall(tok) if len(p) > 1 or p.isdigit())
    return out


class FastBM25:
    """Okapi BM25 with the same numbers as rank_bm25.BM25Okapi (k1=1.5, b=0.75, epsilon=0.25), but it keeps a
    list of the chunks that contain each word and only looks at those. rank_bm25 walks through EVERY chunk for
    every word of the question, which cost over half of each search once the database held ~15,000 chunks."""

    def __init__(self, corpus, k1=1.5, b=0.75, epsilon=0.25):
        self.k1, self.b = k1, b
        self.n = len(corpus)
        lengths = np.array([len(d) for d in corpus], dtype=float)
        self.avgdl = float(lengths.mean()) if self.n else 0.0
        postings = {}
        for i, doc in enumerate(corpus):
            counts = {}
            for w in doc:
                counts[w] = counts.get(w, 0) + 1
            for w, c in counts.items():
                postings.setdefault(w, ([], []))
                postings[w][0].append(i)
                postings[w][1].append(c)
        idf, negative = {}, []
        for w, (idx, _) in postings.items():
            val = np.log(self.n - len(idx) + 0.5) - np.log(len(idx) + 0.5)
            idf[w] = val
            if val < 0:
                negative.append(w)
        floor = epsilon * (sum(idf.values()) / len(idf)) if idf else 0.0
        for w in negative:
            idf[w] = floor
        norm = k1 * (1 - b + b * lengths / self.avgdl) if self.n else lengths
        self.idf = idf
        # per word: (chunk positions, score contribution of that word in each of those chunks)
        self.post = {w: (np.array(idx), idf[w] * (np.array(tf, dtype=float) * (k1 + 1)) / (np.array(tf, dtype=float) + norm[np.array(idx)]))
                     for w, (idx, tf) in postings.items()}

    def get_scores(self, query):
        scores = np.zeros(self.n)
        for w in query:                     # repeated words count repeatedly, as in rank_bm25
            p = self.post.get(w)
            if p is not None:
                scores[p[0]] += p[1]
        return scores


def chunk_shape(hit):
    """What kind of content a chunk is, ignoring the numbers and the document it sits in. A table row and the
    whole table it belongs to have the same shape when they have the same columns, so a row of one document
    can be a look-alike of another document's whole table. Two table rows that differ only in their numbers
    ('Size: M8; Head Height: 8.4' and 'Size: M12; Head Height: 7.5') are look-alikes; so are two policy
    sentences that differ only in a number."""
    kind, body = hit["meta"].get("type"), hit["text"].split("] ", 1)[-1]
    clean = lambda t: re.sub(r"\s+", " ", re.sub(r"\d+", "", t.lower())).strip()
    if kind == "table_row":
        return ("table", tuple(clean(part.split(": ", 1)[0]) for part in body.split("; ")))
    if kind == "table":
        header = next((ln for ln in body.strip().splitlines() if ln.startswith("|")), "")
        return ("table", tuple(clean(cell) for cell in header.strip("| ").split(" | ")))
    return (kind, clean(body))


def doc_name_tokens(source):
    """Words that identify a document in a question. A file name often carries a description after the
    document number, and staff type only the number: 'HIP-STD-101_Hex_Bolt_RevC.pdf' -> ('hip','std','101').
    So the name ends at its first number. Names without a number keep all their words
    ('Staff_Handbook.docx' -> ('staff','handbook')). The revision tag and extension are not part of it.
    One-word names are too vague to trust and give ()."""
    stem = re.sub(r"\.[A-Za-z0-9]{2,5}$", "", source)
    toks = tokenize(stem)
    while toks and _REV_TOKEN.fullmatch(toks[-1]):
        toks.pop()
    for k, t in enumerate(toks):
        if any(c.isdigit() for c in t):
            toks = toks[:k + 1]
            break
    return tuple(toks) if len(toks) >= 2 else ()


# A document code: capital letters, then a part with a digit. Written with dashes (MIL-STD-167-1A, MIL-DTL-901E,
# HIP-STD-205) or with a space before the number (ISO 9001, ASTM A325, IEC 60068-2-6, MIL-STD 810H), optionally after
# a national body (BS EN 1090-2, DIN EN ISO 9001 is read as EN ISO 9001 / ISO 9001).
_DOC_CODE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z]{2,})*-\d[0-9A-Z]*(?:[-.][0-9A-Z]+)*\b")
_SPACED_CODE = re.compile(r"\b(?:(?:BS|DIN|NF|SS|AS|CSA|UNE|UNI|SANS|NZS|IS|EN) )?([A-Z]{2,6}(?:-[A-Z]{2,6})*) "
                          r"[A-Z]{0,2}\d[0-9A-Z]*(?:[-.:][0-9A-Z]+)*\b")
# capitalised words that are followed by a number in ordinary text and are not standards ('TABLE 3', 'METHOD 528')
_NOT_A_CODE = set("""TABLE TABLES FIGURE FIGURES FIG PAGE PAGES NOTE NOTES METHOD SECTION CLAUSE STEP STEPS CLASS GRADE
TYPE ANNEX APPENDIX PART CHAPTER ITEM NO NR REV REVISION VOL VOLUME PHASE LEVEL ZONE TERM PROCEDURE ROOM BLOCK AREA
UNIT SHEET CASE ISSUE EDITION AMENDMENT CHANGE NOTICE DWG DRAWING PC QTY PARA PARAGRAPH ARTICLE RULE ROW COLUMN LINE
GROUP CYCLE CATEGORY TEST TESTS DAY WEEK MONTH YEAR TOTAL SIZE SET LOT SAMPLE CHART MODE AXIS POINT SERIES PLATE
DETAIL VIEW SCALE ZONES BOX BIN FORM REF REFS ID STAGE LANE SUITE FLOOR GATE BAY SLOT OPTION""".split())
_SUPERSEDED_CODE = re.compile(r"\b(?:SUPERSEDING|SUPERSEDES|REPLACES|REPLACING)\b[^|\]]*", re.I)


def find_codes(text):
    """Every document code in a text, in one spelling (spaces and dashes as written)."""
    text = _SUPERSEDED_CODE.sub(" ", text)
    found = set(_DOC_CODE.findall(text))
    for m in _SPACED_CODE.finditer(text):
        if m.group(1).split("-")[-1] not in _NOT_A_CODE:
            code = m.group(0)
            if not any(code in f or f in code for f in found):       # 'MIL-STD-167-1A' is not found again
                found.add(code)
    return found


def joined_runs(text, longest=8):
    """Every run of up to `longest` neighbouring words of the question glued together, so a code typed with
    its spaces in odd places ('mil std 132 5A', 'MIL-DTL-901 E') still meets the code's run-together name
    ('milstd1325a'). Only whole runs count: 'std 13' never matches part of 'milstd1325a'."""
    parts = re.findall(r"[0-9a-z]+", text.lower())
    return {"".join(parts[i:j]) for i in range(len(parts)) for j in range(i + 2, min(i + longest, len(parts)) + 1)}


_BODY_PREFIX = re.compile(r"^(?:(?:BS|DIN|NF|SS|AS|CSA|UNE|UNI|SANS|NZS|IS|EN) )+")


def code_names(code):
    """The word sequences that name a code in a question: as written, without its year ('ISO 9001:2015' is
    named by 'iso 9001'), without the national body in front ('BS EN 1090-2' by 'en 1090-2', 'EN ISO 14001' by
    'iso 14001'), and each run together ('milstd1671a') for people who type it that way."""
    forms = {code, re.sub(r"[:/]\d{4}$", "", code)}
    forms |= {_BODY_PREFIX.sub("", f) for f in forms}
    names = []
    for f in sorted(forms):
        words = tuple(tokenize(f))
        if len(words) >= 2 and words not in names:
            names.append(words)
            joined = re.sub(r"[^0-9a-z]", "", f.lower())
            if (joined,) not in names:
                names.append((joined,))
    return names


def document_codes(docs, metas):
    """The codes a document is known by, besides its file name ('report3.pdf' IS MIL-STD-167-1A): codes in its
    title (not the ones it supersedes), and the code that dominates its pages (the running header, which the
    converter mostly drops: MIL-STD-810H is on 46% of report2's pages, the next code on 4%). Codes the document
    only refers to ('see MIL-STD-167-2') are neither, so they do not count."""
    title = ""
    if docs:
        parts = [p.strip() for p in docs[0].split("]", 1)[0].lstrip("[").split("|")]
        title = _SUPERSEDED_CODE.sub(" ", parts[-1]) if len(parts) >= 4 else ""
    codes = find_codes(title)
    pages_with, pages = {}, set()
    for d, m in zip(docs, metas):
        page = str(m.get("page"))
        pages.add(page)
        for code in find_codes(d):
            pages_with.setdefault(code, set()).add(page)
    ranked = sorted(pages_with.items(), key=lambda kv: -len(kv[1]))
    if len(pages) >= 3 and ranked:
        top, n = ranked[0][0], len(ranked[0][1])
        runner_up = len(ranked[1][1]) if len(ranked) > 1 else 0
        if n >= 0.25 * len(pages) and n >= 3 * runner_up:     # clearly the document's own code, not one it cites
            codes.add(top)
    return tuple(sorted(codes))


def name_in_words(name, words, max_gap=2):
    """True if the name's words appear in the question in the same order, at most `max_gap` other words
    between neighbours. 'hip std 121 ... lot of 120' does NOT name HIP-STD-120 (the 120 is a lot size);
    'Evening School Attendance Policy 2024' does name Evening_Attendance_Policy_2024."""
    def from_pos(k, start):
        if k == len(name):
            return True
        last = min(len(words), start + max_gap + 1) if k else len(words)
        return any(words[p] == name[k] and from_pos(k + 1, p + 1) for p in range(start, last))
    return from_pos(0, 0)


def fetch_all(collection, include, where=None, page=5000):
    """Read a whole collection in pages. One big get() fails past ~30,000 chunks ('too many SQL variables')."""
    out = {"ids": []}
    for key in include:
        out[key] = []
    offset = 0
    while True:
        got = collection.get(include=include, where=where, limit=page, offset=offset)
        if not got["ids"]:
            return out
        out["ids"] += got["ids"]
        for key in include:
            out[key].extend(list(got[key]))     # embeddings come back as a numpy array
        offset += len(got["ids"])


class KnowledgeBase:
    def __init__(self, collection, embed):
        """collection = Chroma collection; embed = function(list of texts) -> list of vectors."""
        self.collection = collection
        self.embed = embed
        self.reload()

    # ---- (re)load everything from the database
    def reload(self):
        data = fetch_all(self.collection, ["documents", "metadatas", "embeddings"])
        self.ids, self.docs, self.metas = data["ids"], data["documents"], data["metadatas"]
        self.vecs = np.asarray(data["embeddings"], dtype=np.float32) if self.ids else np.zeros((0, 1), dtype=np.float32)
        self.vsq = (self.vecs ** 2).sum(axis=1)
        self.bm25 = FastBM25([tokenize(d) for d in self.docs]) if self.docs else None
        self.index = {cid: i for i, cid in enumerate(self.ids)}
        self.wholes = {(m.get("source"), m.get("table")): i for i, m in enumerate(self.metas) if m.get("type") == "table"}
        self._masks = {}
        self.by_source = {}
        for i, m in enumerate(self.metas):
            self.by_source.setdefault(m.get("source", ""), []).append(i)
        self.doc_names = {src: doc_name_tokens(src) for src in self.by_source}
        self.doc_codes = {src: document_codes([self.docs[i] for i in idx], [self.metas[i] for i in idx])
                          for src, idx in self.by_source.items()}
        self.ranges = [(i, r) for i, (d, m) in enumerate(zip(self.docs, self.metas))
                       if m.get("type") == "table_row" for r in parse_ranges(d)]
        self.shape_index = {}                  # kind of content -> chunks of that kind (rows and sentences, not whole tables)
        for i, (d, m) in enumerate(zip(self.docs, self.metas)):
            if m.get("type") != "table":
                self.shape_index.setdefault(chunk_shape({"text": d, "meta": m}), []).append(i)
        self._tokens, self._numbers, self._bodies = {}, {}, {}
        self._stamp = self._db_stamp()

    def _db_stamp(self):
        """The database file changes whenever documents are published, approved or removed."""
        path = getattr(self, "db_file", None)
        return os.path.getmtime(path) if path and os.path.exists(path) else None

    def refresh_if_changed(self):
        if self._db_stamp() != self._stamp:
            self.reload()

    def groups(self):
        return sorted({m.get("group", "") for m in self.metas if m.get("group")})

    # ---- search
    def _allowed(self, meta, group, include_old, verified_only):
        return ((include_old or meta.get("current", "yes") == "yes")
                and (not group or meta.get("group") == group)
                and (not verified_only or meta.get("status") == "verified"))

    def distances(self, qvec):
        """Squared distance from the question to every chunk (smaller = closer; the same ordering Chroma's
        default 'l2' search uses, but exact)."""
        q = np.asarray(qvec[0], dtype=np.float32)
        return self.vsq - 2.0 * (self.vecs @ q)

    def _mask(self, group, include_old, verified_only):
        """Which chunks the filters allow. Cached: it only changes when the database is reloaded."""
        key = (group, include_old, verified_only)
        if key not in self._masks:
            self._masks[key] = np.array([self._allowed(m, group, include_old, verified_only) for m in self.metas])
        return self._masks[key]

    def search(self, query, n_results=10, group=None, include_old=False, verified_only=False, expand_tables=True):
        if not self.docs:
            return []
        mask = self._mask(group, include_old, verified_only)
        if not mask.any():
            return []

        dist = self.distances(self.embed([query]))      # meaning search: exact, in memory (no database round trip)
        k = min(POOL, int(mask.sum()))
        masked = np.where(mask, dist, np.inf)
        near = np.argpartition(masked, k - 1)[:k] if k < len(masked) else np.arange(len(masked))
        dense_ids = [self.ids[i] for i in near[np.argsort(masked[near], kind="stable")]]

        scores = np.array(self.bm25.get_scores(tokenize(query)), dtype=float)
        scores[~mask] = -1.0
        order = np.argsort(-scores)[:POOL]
        sparse_ids = [self.ids[i] for i in order if scores[i] > 0]

        fused = {}
        for ranking in (dense_ids, sparse_ids):
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank + 1)
        for ranking in self.named_document_rankings(query, mask, scores, dist):   # "HIP-STD-120 ... class 4.6": look inside HIP-STD-120
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0) + DOC_WEIGHT / (RRF_K + rank + 1)
        notes = {}
        for i, word, n, lo, hi in self.range_matches(query, mask, scores, self.named_indices(query)):  # "lot of 600" must find the 501-1200 row
            fused[self.ids[i]] = fused.get(self.ids[i], 0) + RANGE_SCORE
            notes[self.ids[i]] = f"RANGE CHECK DONE BY THE PROGRAM: {n:g} is inside this row's range {lo:g}-{hi:g}"
        index = self.index
        for cid in fused:                      # verified text outranks near-identical unchecked text
            m = self.metas[index[cid]]
            if m.get("status") != "verified":
                fused[cid] *= UNVERIFIED_FACTOR
            if int(m.get("flagged", 0)):
                fused[cid] *= FLAGGED_FACTOR
        best = self.distinct(sorted(fused, key=fused.get, reverse=True), n_results, keep=notes) if DISTINCT_TABLES \
            else sorted(fused, key=fused.get, reverse=True)[:n_results]
        hits = [{"id": cid, "text": self.docs[index[cid]], "meta": self.metas[index[cid]],
                 **({"note": notes[cid]} if cid in notes else {})} for cid in best]
        return self.add_whole_tables(hits, index) if expand_tables else hits

    def named_sources(self, query):
        """Documents whose whole name appears in the question (any order), e.g. 'HIP-STD-120' or
        'Evening Attendance Policy 2024'."""
        words = tokenize(query)
        joined = joined_runs(query)
        return [src for src, name in self.doc_names.items()
                if (name and name_in_words(name, words))
                or any(name_in_words(name, words) or (len(name) == 1 and name[0] in joined)
                       for code in self.doc_codes.get(src, ()) for name in code_names(code))]


    def _tokset(self, i):
        if i not in self._tokens:
            self._tokens[i] = set(tokenize(self.docs[i]))
        return self._tokens[i]

    def _bodyset(self, i):
        """Words of a chunk's own content, without its header (file name, page, table caption, document title)."""
        if i not in self._bodies:
            self._bodies[i] = set(tokenize(self.docs[i].split("] ", 1)[-1]))
        return self._bodies[i]

    def _numset(self, i):
        """The numbers in a chunk, whole ('8.8' stays '8.8'; it is not the two numbers 8 and 8)."""
        if i not in self._numbers:
            self._numbers[i] = set(_WHOLE_NUMBER.findall(self.docs[i].split("] ", 1)[-1]))
        return self._numbers[i]

    def _row_of(self, i, words, nums):
        """A whole table is useless as an anchor (it holds every row): take the row of that table that fits the question best."""
        m = self.metas[i]
        if m.get("type") != "table":
            return i
        rows = [j for j in self.by_source.get(m.get("source"), []) if self.metas[j].get("type") == "table_row" and self.metas[j].get("table") == m.get("table")]
        return max(rows, key=lambda j: (len(nums & self._numset(j)), len(words & self._tokset(j))), default=i)

    def lookalikes(self, query, hits, anchor_source=None, include_old=False, look_at=AMBIG_LOOK_AT,
                   min_docs=AMBIG_MIN_DOCS, pool=AMBIG_POOL):
        """When the question names no document: [(file name, chunk position)], one per document, for every document
        that holds the same kind of table row or sentence as the chunk the answer comes from (the 'anchor') and
        fits the question as well: the same words, the same numbers, a range that contains the question's number.
        [] when fewer than `min_docs` documents do, i.e. the question is specific enough.
        The anchor is the best hit of `anchor_source` (the document the answer cited); without one, any of the top 3
        hits or top 3 keyword matches. A current and an old revision of one document count as one document."""
        if self.named_sources(query) or not hits:
            return []
        mask = self._mask(None, include_old, False)
        qtoks = [w for w in tokenize(query) if w not in QUESTION_FILLER]    # 'what is the ...' says nothing about which document
        words = {w for w in qtoks if any(c.isalpha() for c in w)}      # numbers are the values asked for, not what identifies a document
        nums = set(_WHOLE_NUMBER.findall(query))
        scores = np.where(mask, self.bm25.get_scores(qtoks), -1.0)
        wide = [int(i) for i in np.argsort(-scores)[:pool] if scores[i] > 0]
        top = [self.index[h["id"]] for h in hits[:look_at] if h.get("id") in self.index]
        if anchor_source:
            anchors = [i for i in top + wide if self.metas[i].get("source") == anchor_source][:1]
        else:
            anchors = top[:3] + wide[:3]
        in_range = None
        tried, biggest = set(), []
        for a in anchors or top[:1]:
            a = self._row_of(a, words, nums)
            shape = chunk_shape({"text": self.docs[a], "meta": self.metas[a]})
            if shape in tried:                  # only the kind of content matters, not which row was the anchor
                continue
            tried.add(shape)
            if any(i == a for i, _ in self.ranges):     # a row with a range column ('Lot Size: 501-1200'): only the rows whose range holds the question's number
                if in_range is None:
                    in_range = {m[0] for m in self.range_matches(query, mask, cap=None)}
                allowed = in_range or None
            else:
                allowed = None
            cands = [i for i in self.shape_index.get(shape, []) if mask[i] and (allowed is None or i in allowed)]
            if not cands:
                continue
            # how well each row's own content (not its title or caption) fits the question: the numbers it contains, then the words
            fit = {i: (len(nums & self._numset(i)), len(words & self._bodyset(i))) for i in cands}
            top_fit = max(fit.values())
            group = [i for i in cands if fit[i] == top_fit]
            best = {}
            for i in group:
                src = self.metas[i].get("source")
                key = self.doc_names.get(src) or (src,)          # revisions of one document share a name
                best.setdefault(key, (src, i))
            if len(best) < min_docs:
                continue
            # one document that fits the question better through its title or caption (the product the question names) is the answer
            fuller = {k: len(words & self._tokset(i)) for k, (src, i) in best.items()}
            if len(set(fuller.values())) > 1 and list(fuller.values()).count(max(fuller.values())) == 1:
                continue
            if len(best) > len(biggest):
                first = self.doc_names.get(self.metas[a].get("source")) or (self.metas[a].get("source"),)
                ordered = sorted(best.items(), key=lambda kv: (kv[0] != first, kv[1][0]))
                biggest = [v for _, v in ordered]
        return biggest

    def ambiguous_documents(self, query, hits, anchor_source=None, include_old=False, **kw):
        """File names of the documents that could each answer the question (best first), or [] if it is specific."""
        return [src for src, _ in self.lookalikes(query, hits, anchor_source, include_old, **kw)]

    def named_indices(self, query):
        """Positions of all chunks of the documents the question names."""
        return {i for src in self.named_sources(query) for i in self.by_source[src]}

    def named_document_rankings(self, query, mask, scores, dist):
        """For each document the question names: its best chunks, as one ranking. Keyword score and meaning
        (embedding) search are both run INSIDE that document and combined. Without this, rows of OTHER
        documents that merely share a number outrank the named one.
        A current and an old revision share one name; they are looked into together (the filters decide
        which of them may be shown)."""
        by_name = {}
        for src in self.named_sources(query):
            by_name.setdefault(self.doc_names[src] or (src,), []).append(src)
        rankings = []
        for name, srcs in sorted(by_name.items(), key=lambda kv: -len(kv[0]))[:DOC_MAX]:
            local = {}
            keyword = sorted((i for src in srcs for i in self.by_source[src] if mask[i] and scores[i] > 0), key=lambda i: -scores[i])
            for rank, i in enumerate(keyword[:DOC_TOP]):
                local[self.ids[i]] = local.get(self.ids[i], 0) + 1 / (RRF_K + rank + 1)
            meaning = sorted((i for src in srcs for i in self.by_source[src] if mask[i]), key=lambda i: dist[i])
            for rank, i in enumerate(meaning[:DOC_TOP]):
                local[self.ids[i]] = local.get(self.ids[i], 0) + 1 / (RRF_K + rank + 1)
            if local:
                rankings.append(sorted(local, key=local.get, reverse=True)[:DOC_TOP])
        return rankings

    def range_matches(self, query, mask, scores=None, prefer=(), cap=RANGE_MAX):
        """[(row index, word, number, low, high)] for table rows whose range cell contains a number the
        question gives for that column, e.g. 'lot of 600' and a row 'Lot Size: 501-1200'. Words and
        similarity cannot find these, because 600 never appears in the row."""
        pairs = query_numbers_near_words(query)
        if not pairs:
            return []
        out, seen = [], set()
        for i, (words, lo, hi) in self.ranges:
            for w, n in pairs:
                if mask[i] and w in words and lo <= n <= hi and i not in seen:
                    seen.add(i)
                    out.append((i, w, n, lo, hi))
        if scores is not None:      # many documents share the same ranges: first the rows of a document the question names, then the best keyword match
            out.sort(key=lambda m: (m[0] not in prefer, -scores[m[0]]))
        return out if cap is None else out[:cap]

    def range_rows(self, query, mask):
        return [m[0] for m in self.range_matches(query, mask)]

    def distinct(self, ranked, n, keep=()):
        """The best n chunks, without spending places on copies: once a table, or a row of a table that is stored
        whole, is in the list, more rows of that same table add nothing (the whole table is shown anyway).
        The freed places go to other pages, which a question with several answers needs."""
        out, covered, kept = [], set(), []
        for cid in ranked:
            i = self.index[cid]
            m = self.metas[i]
            key = (m.get("source"), m.get("table"))
            if cid in keep:
                pass                              # a row with the program's range check is always kept
            elif m.get("type") in ("table", "table_row") and key in self.wholes:
                if key in covered:
                    continue
                covered.add(key)
            elif NEAR_COPY < 1:
                # the same paragraph repeated in the same document (abstract, summary, a later chapter): one is enough.
                # Only within one document: another revision of a document is NOT a copy, it may differ in a value.
                words = self._bodyset(i)
                if any(src == m.get("source") and len(words & w) > NEAR_COPY * len(words | w) for src, w in kept):
                    continue
                kept.append((m.get("source"), words))
            out.append(cid)
            if len(out) == n:
                break
        return out

    def add_whole_tables(self, hits, index=None, max_tables=3):
        """For the best table-row hits, also include the whole table (when one was stored), so a number
        that falls inside a range (e.g. 300 inside 281-500) can be found by reading the full table."""
        wholes = self.wholes
        present = {h["id"] for h in hits}
        extra, seen = [], set()
        for h in hits:
            m = h["meta"]
            key = (m.get("source"), m.get("table"))
            if m.get("type") != "table_row" or key in seen or key not in wholes:
                continue
            seen.add(key)
            i = wholes[key]
            if self.ids[i] not in present and len(extra) < max_tables:
                extra.append({"id": self.ids[i], "text": self.docs[i], "meta": self.metas[i]})
        return hits + extra
