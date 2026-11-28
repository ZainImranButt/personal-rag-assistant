"""
admin_docs.py - what the admin's "Manage documents" tab does, as plain functions (tested in test_admin_docs.py).

Adding a document = save the file -> convert it (convert_docs.py, in the doc-convert env) -> show a plain-words review
-> publish (backup first). Also: list documents, mark as checked (approve), mark as old revision, remove, backup.
Nothing here deletes a file: replaced uploads are moved to documents/_replaced/, removed documents stay in staging/,
and every change to the knowledge base is preceded by a backup in backups/.
"""
import json, os, re, shutil, subprocess, sys, time
from datetime import datetime
from pathlib import Path

import publish_docs
from school_search import fetch_all

ROOT = Path(__file__).resolve().parent
SUFFIXES = {".pdf", ".docx", ".pptx", ".xlsx"}


# ----------------------------------------------------------------------------------------- files and folders
def safe_name(name):
    """A file name that is safe on disk: letters, digits, dot, dash, underscore; keeps the extension."""
    p = Path(name)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", p.stem).strip("._") or "document"
    return stem[:120] + p.suffix.lower()


RESERVED_GROUPS = {"personal_tests", "personal-tests", "replaced", "everything", "all"}


def clean_group(name):
    """A group name that is safe as a folder name: lower-case letters, digits, '-' and '_' ('Year 7 Exams' ->
    'year_7_exams'). Raises ValueError for an empty or reserved name."""
    group = re.sub(r"[^a-z0-9_-]+", "_", str(name or "").strip().lower()).strip("_-")[:40]
    if not group:
        raise ValueError("Type a group name (letters and digits).")
    if group in RESERVED_GROUPS:
        raise ValueError(f"'{group}' is reserved; choose another group name.")
    return group


def save_upload(tmp_path, original_name, group, documents_dir=None):
    """Copy an uploaded file into documents/<group>/. Returns (saved path, note). A different file with the same
    name is moved to documents/_replaced/<time>/ first (never deleted)."""
    documents_dir = Path(documents_dir) if documents_dir else ROOT / "documents"
    name = safe_name(original_name)
    if Path(name).suffix not in SUFFIXES:
        raise ValueError(f"'{original_name}' is not a PDF, Word, PowerPoint or Excel file.")
    group = clean_group(group or "general")
    folder = Path(documents_dir) / group
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / name
    note = ""
    if dest.exists():
        if Path(tmp_path).read_bytes() == dest.read_bytes():
            return dest, "This exact file was already there; it will be read again."
        old = Path(documents_dir) / "_replaced" / datetime.now().strftime("%Y%m%d_%H%M%S")
        old.mkdir(parents=True, exist_ok=True)
        shutil.move(str(dest), str(old / name))
        note = f"The older file with the same name was kept in {old}."
    shutil.copyfile(tmp_path, dest)
    return dest, note


def staging_file(doc_path, staging=None):
    """Where convert_docs.py writes the result for this document (same rule as convert_docs.py)."""
    return Path(staging or ROOT / "staging") / (re.sub(r"\W+", "_", Path(doc_path).stem) + ".json")


def converter_python():
    """The doc-convert env's python: DOC_CONVERT_PYTHON if set, else the env next to this one (miniforge3/envs/...)."""
    env = os.environ.get("DOC_CONVERT_PYTHON")
    if env:
        return env
    return str(Path(sys.prefix).parent / "doc-convert" / "bin" / "python")


NOISE = ("Loading weights", "CUDAExecutionProvider", "text detection result is empty")


def convert_stream(doc_path, group, superseded=False, python=None, timeout=4 * 3600, script=None):
    """Run convert_docs.py on one file in the doc-convert env, yielding its output lines as they come (progress).
    The last item yielded is the tuple ('done', ok)."""
    cmd = [python or converter_python(), str(script or ROOT / "convert_docs.py"), str(doc_path), "--group", group, "--force"]
    if superseded:
        cmd.append("--superseded")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)                       # ROS 2 sets this; the conda envs must not see it
    env["PYTHONUNBUFFERED"] = "1"
    try:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except OSError as e:
        yield f"Could not start the document reader ({e}). Is the doc-convert environment installed?"
        yield ("done", False)
        return
    start = time.time()
    for line in proc.stdout:
        line = line.rstrip()
        if not line or any(n in line for n in NOISE):
            continue
        yield line
        if time.time() - start > timeout:
            proc.kill()
            yield "Stopped: the document took too long to read."
            yield ("done", False)
            return
    proc.wait()
    yield ("done", proc.returncode == 0)


def convert(doc_path, group, superseded=False, on_line=None, python=None, timeout=4 * 3600, script=None):
    """convert_stream() collected: returns (ok, all output). on_line(text) gets every line as it comes."""
    lines, ok = [], False
    for item in convert_stream(doc_path, group, superseded, python, timeout, script):
        if isinstance(item, tuple):
            ok = item[1]
        else:
            lines.append(item)
            if on_line:
                on_line(item)
    return ok, "\n".join(lines)


# ----------------------------------------------------------------------------------------- review in plain words
def _ranges(pages):
    try:
        from convert_docs import page_ranges
        return page_ranges(pages)
    except Exception:
        return ", ".join(map(str, pages))


def review(pkg):
    """(verdict, markdown) for a converted document. verdict: 'ok', 'check' (add, but compare some pages) or 'poor'."""
    chunks = pkg.get("chunks", [])
    pages = sorted({str(c["meta"].get("page")) for c in chunks})
    unverified = sum(c["meta"].get("status") != "verified" for c in chunks)
    errors = [i for i in pkg.get("issues", []) if i.get("severity") == "error"]
    warnings = [i for i in pkg.get("issues", []) if i.get("severity") != "error"]
    ocr, poor = pkg.get("ocr_pages", []), pkg.get("poor_ocr_pages", [])
    lines = [f"**{pkg.get('source')}** - read {len(pages)} page(s), {pkg.get('n_tables', 0)} table(s), "
             f"{len(chunks)} searchable parts."]
    if pkg.get("current") == "no":
        lines.append("- Marked as an **old revision**: it is kept, but answers prefer the current version.")
    if pkg.get("scan_suspected"):
        lines.append("- ⚠ This is a **scanned** document. Everything in it is marked *unchecked* until you compare it "
                     "with the paper copy and click **Mark as checked**.")
    elif ocr:
        lines.append(f"- ⚠ Pages **{_ranges(ocr)}** contain pictures (scans or images of tables). Their text was read "
                     f"by OCR and is marked *unchecked*.")
    if poor:
        lines.append(f"- ⛔ Pages **{_ranges(poor)}** are **poor quality**: the text there is probably wrong. Best: scan "
                     f"those pages again at 300 dpi (or type the table into Word) and add the document again.")
    if errors:
        lines.append(f"- ⚠ {len(errors)} table row(s) failed an automatic check (for example a total that does not add "
                     f"up). Compare them with the original:")
        lines += [f"    - table {i['table']}, page {i['page']}: {i['message']}" for i in errors[:5]]
    if warnings:
        lines.append(f"- {len(warnings)} smaller table warning(s) (unusual cells); worth a quick look.")
    if pkg.get("converter_warnings"):
        lines.append("- ⚠ Some table text may be missing; compare the tables with the original pages.")
    if poor:
        verdict = "poor"
    elif pkg.get("scan_suspected") or ocr or errors or pkg.get("converter_warnings"):
        verdict = "check"
    else:
        verdict = "ok"
        lines.append("- ✅ Digital document, all checks passed.")
    if verdict != "ok":
        lines.append(f"\n{unverified} part(s) are marked *unchecked*: answers that use them tell the reader to check "
                     f"the original page.")
    return verdict, "\n".join(lines)


# ----------------------------------------------------------------------------------------- the knowledge base
def backup(kb_dir, backups=None):
    """Copy the knowledge base folder to backups/<name>_<time>. Returns the new folder (or None if nothing to copy)."""
    kb_dir = Path(kb_dir)
    if not kb_dir.exists():
        return None
    dest = Path(backups or ROOT / "backups") / f"{kb_dir.name}_{datetime.now():%Y%m%d_%H%M%S}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(kb_dir, dest)
    return dest


def documents(collection):
    """One row per document in the knowledge base: name, group, revision, current, parts, unchecked parts."""
    got = fetch_all(collection, ["metadatas"])
    docs = {}
    for m in got["metadatas"]:
        d = docs.setdefault(m.get("source", "?"), {"group": m.get("group", ""), "revision": m.get("revision", ""),
                                                   "current": m.get("current", "yes"), "parts": 0, "unchecked": 0})
        d["parts"] += 1
        d["unchecked"] += m.get("status") != "verified"
    return [{"document": k, **v} for k, v in sorted(docs.items(), key=lambda kv: (kv[1]["group"], kv[0].lower()))]


def publish(staging_path, collection, embed):
    """Add (or replace) one converted document in the knowledge base. Returns the number of parts stored."""
    pkg = json.loads(Path(staging_path).read_text(encoding="utf-8"))
    return pkg["source"], publish_docs.publish(pkg, collection, embed)


def _package_for(source, staging=None):
    return publish_docs.find_package(source, staging or ROOT / "staging")


def approve(source, collection, staging=None):
    """'Mark as checked': the admin compared the document with the original. Same as publish_docs.py --approve."""
    path, pkg = _package_for(source, staging)
    pkg["approved"] = True
    path.write_text(json.dumps(pkg, indent=1, ensure_ascii=False), encoding="utf-8")
    return publish_docs._update_source(collection, pkg["source"], status="verified", flagged=0)


def supersede(source, collection, staging=None):
    """'Mark as old revision': kept and searchable only when 'Include old revisions' is ticked."""
    path, pkg = _package_for(source, staging)
    pkg["current"] = "no"
    for c in pkg["chunks"]:
        c["meta"]["current"] = "no"
    path.write_text(json.dumps(pkg, indent=1, ensure_ascii=False), encoding="utf-8")
    return publish_docs._update_source(collection, pkg["source"], current="no")


def groups_in(collection):
    """The groups that have at least one document in the knowledge base."""
    return sorted({m.get("group", "") for m in fetch_all(collection, ["metadatas"])["metadatas"]} - {""})


def rename_group(old, new, collection, staging=None, documents_dir=None):
    """Rename a group everywhere: the knowledge base, the converted copies in staging/ and the folder
    documents/<old>/ (moved, never overwritten). Only labels change: nothing is read or embedded again.
    Returns (new name, parts changed, converted copies changed, note about the folder)."""
    new = clean_group(new)
    staging = Path(staging or ROOT / "staging")
    documents_dir = Path(documents_dir or ROOT / "documents")
    have = groups_in(collection)
    if old not in have:
        raise ValueError(f"There is no group called '{old}'.")
    if new == old:
        raise ValueError("The new name is the same as the old one.")
    if new in have:
        raise ValueError(f"A group called '{new}' already exists. Choose another name.")
    target = documents_dir / new
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"The folder documents/{new} already exists and is not empty. Choose another name.")
    # 1. the knowledge base (what the search uses)
    got = fetch_all(collection, ["metadatas"], where={"group": old})
    for i in range(0, len(got["ids"]), 2000):
        collection.update(ids=got["ids"][i:i + 2000],
                          metadatas=[{**m, "group": new} for m in got["metadatas"][i:i + 2000]])
    # 2. the converted copies (used by 'Mark as checked' / 'Mark as old revision' and when re-publishing)
    sources = {m.get("source") for m in got["metadatas"]}
    in_kb = {m.get("source") for m in fetch_all(collection, ["metadatas"])["metadatas"]}
    packages = 0
    for path in sorted(staging.glob("*.json")):
        pkg = json.loads(path.read_text(encoding="utf-8"))
        removed_here = pkg.get("group") == old and pkg.get("source") not in in_kb   # removed earlier, may be added again
        if pkg.get("source") not in sources and not removed_here:
            continue
        pkg["group"] = new
        for c in pkg.get("chunks", []):
            c.setdefault("meta", {})["group"] = new
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(pkg, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)                   # all or nothing: a half-written copy is never left behind
        packages += 1
    # 3. the folder with the original files (clicked sources open from here)
    source = documents_dir / old
    if not source.is_dir():
        note = f"There was no folder documents/{old} to move."
    else:
        if target.exists():
            target.rmdir()                      # empty (checked above)
        shutil.move(str(source), str(target))
        note = f"The folder documents/{old} is now documents/{new}."
    return new, len(got["ids"]), packages, note


def remove(source, collection):
    """Take a document out of the knowledge base. Its file and converted copy stay on disk (it can be added again)."""
    n = len(fetch_all(collection, [], where={"source": source})["ids"])
    collection.delete(where={"source": source})
    return n
