"""
convert_docs.py - STEP 1 of 2. Run inside the doc-convert conda env.

Converts documents with Docling, cleans and checks every table (table_tools.py), cuts the
text into chunks, and writes ONE readable file per document to staging/<name>.json.
Nothing is stored in the database in this step - you can read the report first.

Examples (from the project folder):
    python3 convert_docs.py documents/school
    python3 convert_docs.py documents/company/HIP-STD-101_RevC.pdf --group company
    python3 convert_docs.py documents --force

Group = the --group value, or the name of the folder the file sits in
(documents/school/x.pdf -> "school"), or "general".
A file whose name contains SUPERSEDED (or the --superseded flag) is marked as an old revision.
"""
import argparse, datetime, gc, hashlib, json, logging, re, time, unicodedata
from pathlib import Path

import table_tools as tt

STAGING = Path("staging")
PAGES_PER_PART = 50     # big PDFs are converted this many pages at a time (WSL ran out of memory on 1,089 pages in one go)
TEXT_CHUNK = 800
OVERLAP = 100
SKIP_LABELS = {"page_header", "page_footer"}
SUFFIXES = {".pdf", ".docx", ".pptx", ".xlsx"}


# ------------------------------------------------------------ small helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def label_of(item):
    return str(getattr(item.label, "value", item.label))


def page_of(item):
    prov = getattr(item, "prov", None) or []
    return prov[0].page_no if prov else 1


def revision_of(name):
    """'HIP-STD-101_RevC.pdf' -> 'C'. Returns '' when the name has no revision."""
    m = re.search(r"(?:^|[_\s-])rev(?:ision)?[_\s-]?([A-Za-z0-9]{1,3})(?=$|[_\s.-])", name, re.I)
    return m.group(1).upper() if m else ""


def split_text(text, size=TEXT_CHUNK, overlap=OVERLAP):
    """Cuts long text at sentence ends (or spaces) into pieces of at most `size` characters,
    each piece starting `overlap` characters before the previous one ended."""
    text = re.sub(r"\s+", " ", text).strip()
    out = []
    while len(text) > size:
        cut = max(text.rfind(". ", 0, size), text.rfind("; ", 0, size))
        if cut < size // 2:
            cut = text.rfind(" ", 0, size)
        if cut < size // 2:
            cut = size - 1
        out.append(text[:cut + 1].strip())
        text = text[cut + 1 - overlap:].lstrip()
    if text:
        out.append(text)
    return out


def looks_scanned(path):
    """A PDF with (almost) no text layer is a scan. If we cannot tell, assume scan (the safe side)."""
    if path.suffix.lower() != ".pdf":
        return False
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(str(path))
        chars = sum(len(pdf[i].get_textpage().get_text_range()) for i in range(len(pdf)))
        return chars / max(len(pdf), 1) < 50
    except Exception:
        return True


class WarningCollector(logging.Handler):
    """Remembers Docling's own warnings while one file converts. Only the ones that mean lost content matter."""
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())

    def important(self):
        keep = [m for m in self.messages if re.search(r"dropped|discard", m, re.I)]
        return list(dict.fromkeys(keep))          # same message once


# ------------------------------------------------- the part that builds chunks
def document_title(doc, limit=90):
    """The document's own title (first 'title' item, else the first heading), put in every chunk's header so a
    table row on page 14 still says which document it belongs to. Without it, a question that names the product
    ('class 4.6 zinc plated hex bolt') cannot find a table whose caption never repeats the product name."""
    for wanted in ("title", "section_header"):
        for item in doc.texts:
            text = (item.text or "").strip()
            if label_of(item) == wanted and text and page_of(item) <= 3:
                return re.sub(r"\s+", " ", text)[:limit].strip()
    return ""




def table_titles(doc, max_len=200):
    """{table ref: (title, strong)} for tables Docling did not link to a caption. strong = the title names the
    table (rules 1-3); a section heading (rule 4) is only context and never stops a cross-page join. Docling often finds the title line but
    labels it 'caption' without linking it, or labels it a section heading. Without a title, two tables with the
    same rows ('Test time duration: +/- 5%' in both the random and the sinusoidal tolerance table) cannot be told
    apart. In reading order, the first match wins:
      1. a caption just before the table (same page or the page before)
      2. a line starting 'Table ...' just before it
      3. a caption or 'Table ...' line just after it, on the same page (titles printed below the table)
      4. the current section heading."""
    if not hasattr(doc, "iterate_items"):
        return {}
    items = []
    for item, _ in doc.iterate_items():
        items.append((label_of(item), (getattr(item, "text", "") or "").strip(), page_of(item), getattr(item, "self_ref", None)))
    titles, heading, since = {}, "", []
    for k, (label, text, page, ref) in enumerate(items):
        if label not in ("table", "document_index"):      # document_index = a table of contents
            if label == "section_header" and text:
                heading = text
            since.append((label, text, page))
            continue
        near = [(lab, t) for lab, t, p in since if t and len(t) <= max_len and p in (page, page - 1)]
        title = next((t for lab, t in reversed(near) if lab == "caption"), "") or \
                next((t for lab, t in reversed(near) if tt.table_id(t)), "")
        if not title:
            for lab, t, p, _ in items[k + 1:]:
                if lab in ("table", "document_index") or p != page:
                    break
                if t and len(t) <= max_len and (lab == "caption" or tt.table_id(t)):
                    title = t
                    break
        titles[ref] = (re.sub(r"\s+", " ", title or heading), bool(title))
        since = []
    return titles


def build_package(doc, filename, digest, group, superseded, scan_suspected, converter_warnings=()):
    """`doc` is a Docling document (anything with .texts and .tables works)."""
    stem = re.sub(r"\W+", "_", Path(filename).stem)
    revision = revision_of(filename)
    current = "no" if superseded else "yes"
    text_status = "unverified" if scan_suspected else "verified"
    base = {"source": filename, "group": group, "revision": revision, "current": current}
    chunks, issues, notes = [], [], []

    doc_title = document_title(doc)
    # ---- running text, with the latest section heading as context
    state = {"heading": "", "buf": [], "page": 1, "idx": 0}

    def flush():
        if not state["buf"]:
            return
        for piece in split_text(" ".join(state["buf"])):
            ctx = f"[{filename} | page {state['page']}" + (f" | {state['heading']}" if state["heading"] else "") + (f" | {doc_title}" if doc_title and doc_title != state["heading"] else "") + "]"
            chunks.append({"id": f"{stem}-p{state['page']}-x{state['idx']}", "text": f"{ctx} {piece}",
                           "meta": {**base, "type": "text", "page": state["page"],
                                    "status": text_status, "flagged": 0}})
            state["idx"] += 1
        state["buf"] = []

    for item in doc.texts:
        label = label_of(item)
        text = (item.text or "").strip()
        if label in SKIP_LABELS or not text:
            continue
        page = page_of(item)
        if label == "section_header" or (state["buf"] and page != state["page"]):
            flush()
        if label == "section_header":
            state["heading"], state["page"] = text, page
            continue
        if not state["buf"]:
            state["page"] = page
        state["buf"].append(text)
        if sum(map(len, state["buf"])) > TEXT_CHUNK:
            flush()
    flush()

    # ---- tables (a table that runs over a page break is joined back together first)
    items = []
    fallback_titles = table_titles(doc)
    for t in doc.tables:
        try:
            raw = t.export_to_dataframe(doc)
        except TypeError:
            raw = t.export_to_dataframe()
        try:
            title = t.caption_text(doc) or ""
        except Exception:
            title = ""
        strong = bool(title)
        if not title:
            title, strong = fallback_titles.get(getattr(t, "self_ref", None), ("", False))
        items.append((page_of(t), raw, title, strong))
    merged = tt.merge_continued_tables(items)

    for n, m in enumerate(merged, start=1):
        page = m["pages"][0] if len(m["pages"]) == 1 else f"{m['pages'][0]}-{m['pages'][-1]}"
        if tt.is_leader_table(m["df"]):          # contents / list of figures: keep as clean lines, not as data
            entries = tt.leader_chunks(m["df"], filename, page, stem, n, "unverified" if scan_suspected else "verified")
            for cid, text, meta in entries:
                chunks.append({"id": cid, "text": text, "meta": {**base, **meta}})
            notes += [f"table {n} (page {page}): contents or list with dotted lines; kept as {len(entries)} text lines."] + \
                     [f"table {n} (page {page}): {x}" for x in m["notes"]]
            continue
        clean, tnotes, tissues = tt.process_table(m["df"])
        status = "verified" if (not scan_suspected and not tissues) else "unverified"
        for cid, text, meta in tt.make_chunks(clean, filename, page, n, group=group, title=m["title"],
                                              status=status, issue_rows=[i["row"] for i in tissues], doc_title=doc_title):
            meta = {**base, **meta, "type": meta["kind"]}
            meta.pop("kind", None)
            chunks.append({"id": cid, "text": text, "meta": meta})
        notes += [f"table {n} (page {page}): {x}" for x in m["notes"] + tnotes]
        issues += [{"table": n, "page": page, **i} for i in tissues]

    return {"source": filename, "sha256": digest, "group": group, "revision": revision, "current": current,
            "scan_suspected": scan_suspected, "approved": False,
            "converted_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "n_tables": len(merged), "chunks": chunks, "issues": issues, "notes": notes,
            "converter_warnings": list(converter_warnings)}


def report(pkg):
    errors = [i for i in pkg["issues"] if i["severity"] == "error"]
    print(f"\n=== {pkg['source']} ===")
    print(f"  group={pkg['group']}  revision={pkg['revision'] or '-'}  current={pkg['current']}  "
          f"scan={'YES' if pkg['scan_suspected'] else 'no'}  tables={pkg['n_tables']}  chunks={len(pkg['chunks'])}")
    for n in pkg["notes"]:
        print(f"  fixed: {n}")
    for i in pkg["issues"]:
        print(f"  {i['severity'].upper():7} table {i['table']} page {i['page']}: {i['message']}")
    for w in pkg.get("converter_warnings", []):
        print(f"  CONVERTER WARNING (some table text may be missing; compare with the original): {w}")
    if pkg["scan_suspected"]:
        print("  -> SCANNED: everything is marked UNVERIFIED until you approve it (publish_docs.py --approve).")
    ocr, poor = pkg.get("ocr_pages", []), pkg.get("poor_ocr_pages", [])
    if ocr:
        n = sum(1 for c in pkg["chunks"] if c["meta"].get("status") == "unverified")
        print(f"  -> READ BY OCR (pictures, not printed text) on {len(ocr)} page(s): {page_ranges(ocr)}")
        print(f"     {n} chunk(s) marked UNVERIFIED: answers using them tell staff to check the original page.")
    if poor:
        print(f"  -> POOR SCAN QUALITY on {len(poor)} page(s): {page_ranges(poor)}")
        print("     The OCR text there is probably wrong (garbled words, possibly wrong digits). These chunks are also")
        print("     FLAGGED. Best fix: rescan those pages at 300 dpi, or type the table into a Word file, and convert again.")
        print("     Approving the document (publish_docs.py --approve) marks EVERYTHING as checked, so only approve after")
        print("     comparing those pages with the original.")
    if errors:
        print(f"  -> {len(errors)} table error(s): check these rows against the original page before approving.")
    if not pkg["scan_suspected"] and not pkg["issues"] and not pkg.get("converter_warnings") and not ocr:
        print("  -> digital file, all checks passed.")


# ------------------------- was this text printed in the PDF, or read from a picture by OCR?
# A PDF can have a proper text layer on most pages and still contain scanned pages or pictures of tables.
# Docling reads those with OCR, which can silently change digits ('16 to 25' -> '6 1o 25'). Deciding
# "verified" for the whole document hides that, so every chunk is checked against its own page instead.
OCR_MIN_SUPPORT = 0.6        # at least this share of a chunk's words must be in the page's own text layer
SCAN_IMAGE_SHARE = 0.5       # a picture covering this much of a page, with no visible text, = a scanned page
_ADDED_BY_US = re.compile(r"\(printed page number \S+ in the document, not the PDF page counter\)|\bcol\d+\b")


def words_of(text):
    """Lower-case words and numbers, comparable between Docling's text and the PDF text layer."""
    text = unicodedata.normalize("NFKC", text).lower()          # ligatures: 'ﬁ' -> 'fi'
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)             # '1,000' -> '1000'
    return [w for w in re.findall(r"[a-z0-9]+", text) if len(w) > 1 or w.isdigit()]


def read_text_layer(path):
    """{page number: (set of words in the PDF's own text layer, page is a scan)}. A page counts as a scan when a
    picture covers most of it and no visible text is printed on it - also when a scanner added an invisible
    OCR text layer, because that layer is OCR too."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw
    pdf = pdfium.PdfDocument(str(path))
    layer = {}
    for i in range(len(pdf)):
        page = pdf[i]
        words = set(words_of(page.get_textpage().get_text_range()))
        width, height = page.get_size()
        big_picture = visible_text = False
        for obj in page.get_objects(filter=(raw.FPDF_PAGEOBJ_IMAGE, raw.FPDF_PAGEOBJ_TEXT)):
            if obj.type == raw.FPDF_PAGEOBJ_IMAGE:
                left, bottom, right, top = obj.get_bounds()
                if (right - left) * (top - bottom) >= SCAN_IMAGE_SHARE * width * height:
                    big_picture = True
            elif raw.FPDFTextObj_GetTextRenderMode(obj.raw) != raw.FPDF_TEXTRENDERMODE_INVISIBLE:
                visible_text = True
        layer[i + 1] = (words, big_picture and not visible_text)
    return layer


def pages_of(value):
    """Chunk page metadata (12 or '16-17') -> [12] or [16, 17]."""
    a, _, b = str(value).partition("-")
    try:
        return list(range(int(a), int(b or a) + 1))
    except ValueError:
        return []


def chunk_body(c):
    return _ADDED_BY_US.sub(" ", re.sub(r"^\[[^\]]*\]\s*", "", c["text"]))   # without our [file | page] header


def mark_ocr_chunks(chunks, layer):
    """Marks as unverified every chunk that sits on a scanned page or whose words are mostly NOT in its page's
    text layer (= read by OCR). Returns the OCR'd chunks."""
    hit = []
    for c in chunks:
        pages = pages_of(c["meta"].get("page"))
        words = words_of(chunk_body(c))
        known = set().union(*(layer.get(p, (set(), False))[0] for p in pages)) if pages else set()
        scanned = any(layer.get(p, (set(), False))[1] for p in pages)
        support = sum(w in known for w in words) / len(words) if words else 1.0
        if scanned or support < OCR_MIN_SUPPORT:
            c["meta"]["status"] = "unverified"
            hit.append(c)
    return hit


# How readable is OCR'd text? Share of its words (3+ letters) that are common English words. Measured on the real
# reports: normal printed pages never scored below 0.82 (median 0.98); garbage OCR from 50-ppi page images had a
# median of 0.30. Pages with too few words are not graded.
POOR_READABILITY = 0.6
MIN_WORDS_TO_GRADE = 15
_ENGLISH = None


def english_words():
    global _ENGLISH
    if _ENGLISH is None:
        path = Path(__file__).with_name("wordlist_en.txt")
        _ENGLISH = {w.strip() for w in path.read_text(encoding="utf-8").splitlines()
                    if w.strip() and not w.startswith("#")} if path.exists() else set()
    return _ENGLISH


def readability(text):
    """Share of 3+ letter words that are common English words, or None if there are too few words or no word list."""
    vocab = english_words()
    words = [w for w in words_of(text) if w.isalpha() and len(w) >= 3]
    if not vocab or len(words) < MIN_WORDS_TO_GRADE:
        return None
    return sum(w in vocab for w in words) / len(words)


def grade_ocr(ocr_chunks):
    """{page: readability} for pages with OCR'd text. Chunks on pages below POOR_READABILITY are also flagged, so
    the app warns 'possibly wrong' and ranks them last. Returns (scores, poor pages)."""
    by_page = {}
    for c in ocr_chunks:
        for p in pages_of(c["meta"].get("page"))[:1]:
            by_page.setdefault(p, []).append(chunk_body(c))
    scores = {p: readability(" ".join(b)) for p, b in by_page.items()}
    poor = sorted(p for p, s in scores.items() if s is not None and s < POOR_READABILITY)
    for c in ocr_chunks:
        if pages_of(c["meta"].get("page"))[:1] and pages_of(c["meta"]["page"])[0] in poor:
            c["meta"]["flagged"] = 1
    return scores, poor


def check_ocr(pkg, path):
    """Per-chunk OCR check for a digital PDF (scans are already all unverified). Adds ocr_pages / poor_ocr_pages to
    the package. If the PDF's text layer cannot be read, every chunk is marked unverified (the safe side)."""
    pkg["ocr_pages"], pkg["poor_ocr_pages"], pkg["ocr_scores"] = [], [], {}
    if Path(path).suffix.lower() != ".pdf" or pkg.get("scan_suspected"):
        return
    try:
        layer = read_text_layer(path)
    except Exception as e:
        for c in pkg["chunks"]:
            c["meta"]["status"] = "unverified"
        pkg["notes"].append(f"Could not read the PDF text layer ({type(e).__name__}); every chunk marked unverified.")
        return
    hit = mark_ocr_chunks(pkg["chunks"], layer)
    scores, poor = grade_ocr(hit)
    pkg["ocr_pages"] = sorted({p for c in hit for p in pages_of(c["meta"]["page"])})
    pkg["poor_ocr_pages"] = poor
    pkg["ocr_scores"] = {str(p): round(s, 2) for p, s in sorted(scores.items()) if s is not None}


def page_ranges(pages, limit=12):
    """[3, 4, 5, 9] -> '3-5, 9'. Long lists are cut after `limit` ranges: '... and 240 more pages'."""
    out, start = [], None
    for i, p in enumerate(pages):
        if start is None:
            start = p
        if i + 1 == len(pages) or pages[i + 1] != p + 1:
            out.append((str(start) if start == p else f"{start}-{p}", p - start + 1))
            start = None
    shown = out[:limit]
    rest = sum(n for _, n in out[limit:])
    return ", ".join(r for r, _ in shown) + (f" ... and {rest} more page(s)" if rest else "")


# ----------------------------------------------------- big PDFs, in parts
def pdf_page_count(path):
    import pypdfium2 as pdfium
    return len(pdfium.PdfDocument(str(path)))


def parts_folder(f, digest, per_part):
    """One folder per file version and part size, so a changed file or a different part size starts fresh."""
    stem = re.sub(r"\W+", "_", f.stem)
    return STAGING / "parts" / f"{stem}_{digest[:12]}_{per_part}"


def convert_in_parts(converter, f, digest, per_part, n_pages):
    """Convert a big PDF `per_part` pages at a time. Each finished part is saved to staging/parts/... at once,
    so memory stays low and a crash or a frozen PC only loses the part in progress: running the same
    command again reuses the finished parts. At the end the parts are joined into one Docling document
    (page numbers stay the real PDF page numbers; this is checked)."""
    from docling_core.types.doc import DoclingDocument, ImageRefMode
    folder = parts_folder(f, digest, per_part)
    folder.mkdir(parents=True, exist_ok=True)
    ranges = [(s, min(s + per_part - 1, n_pages)) for s in range(1, n_pages + 1, per_part)]
    print(f"  {n_pages} pages: converting in {len(ranges)} parts of up to {per_part} pages (saved in {folder})")
    paths = []
    for k, (start, end) in enumerate(ranges, start=1):
        path = folder / f"pages_{start:05d}-{end:05d}.json"
        paths.append(path)
        if path.exists():
            print(f"  part {k}/{len(ranges)} (pages {start}-{end}): already done, reused")
            continue
        t0 = time.time()
        result = converter.convert(str(f), page_range=(start, end))
        tmp = path.with_name(path.stem + ".partial")
        result.document.save_as_json(tmp, image_mode=ImageRefMode.PLACEHOLDER)
        tmp.replace(path)                    # only a completely written part counts as done
        del result
        gc.collect()
        print(f"  part {k}/{len(ranges)} (pages {start}-{end}): done in {time.time() - t0:.0f} s", flush=True)

    docs = [DoclingDocument.load_from_json(p) for p in paths]
    expected = set()
    for (start, end), d, p in zip(ranges, docs, paths):
        outside = sorted(k for k in d.pages if not start <= k <= end)
        if outside:
            raise RuntimeError(f"{p.name} holds pages {outside[:5]} outside {start}-{end}; delete that part file and run again")
        expected |= set(d.pages)
    doc = DoclingDocument.concatenate(docs)
    if set(doc.pages) != expected:           # joining shifts page numbers if a part is missing its first page
        moved = sorted(set(doc.pages) ^ expected)[:5]
        raise RuntimeError(f"joining the parts changed page numbers (e.g. {moved}); nothing was saved")
    return doc


# --------------------------------------------------------------------- main
def find_files(paths):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUFFIXES)
        elif p.suffix.lower() in SUFFIXES:
            files.append(p)
        else:
            print(f"Skipping {p} (not a supported file)")
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--group", default="")
    ap.add_argument("--superseded", action="store_true")
    ap.add_argument("--force", action="store_true", help="convert again even if the file is unchanged")
    ap.add_argument("--pages-per-part", type=int, default=PAGES_PER_PART,
                    help=f"PDFs longer than this are converted in parts of this many pages (default {PAGES_PER_PART}; 0 = never split)")
    args = ap.parse_args()

    files = find_files(args.paths)
    if not files:
        raise SystemExit("No supported files found (pdf, docx, pptx, xlsx).")
    STAGING.mkdir(exist_ok=True)

    from docling.document_converter import DocumentConverter
    converter = DocumentConverter()

    for f in files:
        digest = sha256(f)
        group = args.group or (f.parent.name if f.parent.name.lower() not in ("documents", ".", "") else "general")
        superseded = args.superseded or "superseded" in f.name.lower()
        out = STAGING / (re.sub(r"\W+", "_", f.stem) + ".json")
        if out.exists() and not args.force:
            old = json.loads(out.read_text(encoding="utf-8"))
            if old.get("sha256") == digest and old.get("group") == group and old.get("current") == ("no" if superseded else "yes"):
                print(f"\n=== {f.name} === unchanged, skipped (use --force to redo)")
                continue
        print(f"\nConverting {f.name} ...")
        collector = WarningCollector()
        logging.getLogger().addHandler(collector)
        try:
            n_pages = 0
            if f.suffix.lower() == ".pdf" and args.pages_per_part > 0:
                try:
                    n_pages = pdf_page_count(f)
                except Exception:
                    n_pages = 0              # cannot count pages: convert it in one go as before
            if n_pages > args.pages_per_part > 0:
                doc = convert_in_parts(converter, f, digest, args.pages_per_part, n_pages)
            else:
                doc = converter.convert(str(f)).document
        finally:
            logging.getLogger().removeHandler(collector)
        pkg = build_package(doc, f.name, digest, group, superseded, looks_scanned(f), collector.important())
        check_ocr(pkg, f)
        out.write_text(json.dumps(pkg, indent=1, ensure_ascii=False), encoding="utf-8")
        report(pkg)
    print("\nDone. Next: python3 publish_docs.py   (run in the rag-assistant env)")


if __name__ == "__main__":
    main()
