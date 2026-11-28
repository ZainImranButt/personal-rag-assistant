"""
publish_docs.py - STEP 2 of 2. Run inside the rag-assistant conda env.

Takes the files that convert_docs.py wrote to staging/ and stores them in the search
database (./kb_chroma, collection "school_company_kb" - separate from your personal one).

    python3 publish_docs.py                          publish everything in staging/
    python3 publish_docs.py --only HIP-STD-101_RevC  publish one document
    python3 publish_docs.py --list                   show what is in the database
    python3 publish_docs.py --approve Annual_Budget_2026_scan_mild   mark a document as checked by a person
    python3 publish_docs.py --supersede HIP-STD-101_RevB_SUPERSEDED  mark an old revision (kept, but not "current")
    python3 publish_docs.py --remove Annual_Budget_2026_scan_mild    take a document out of the database
    python3 publish_docs.py --staging scale_staging --kb-dir kb_scale   publish a different folder into a different database

Publishing the same file again is safe: its old chunks are deleted first, so nothing is duplicated
and nothing stale is left behind.
"""
import argparse, json
from pathlib import Path

import chromadb

KB_DIR = "./kb_chroma"
COLLECTION_NAME = "school_company_kb"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
STAGING = Path("staging")
BATCH = 200


def get_collection(kb_dir=KB_DIR):
    return chromadb.PersistentClient(path=kb_dir).get_or_create_collection(COLLECTION_NAME)


def default_embedder():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL)
    return lambda texts: model.encode(texts, show_progress_bar=False).tolist()


def find_package(name, staging=STAGING):
    """Finds a staged document by file name, name without extension, or staging file name."""
    for path in sorted(Path(staging).glob("*.json")):
        pkg = json.loads(path.read_text(encoding="utf-8"))
        if name in (pkg["source"], Path(pkg["source"]).stem, path.stem):
            return path, pkg
    have = ", ".join(p.stem for p in sorted(Path(staging).glob("*.json"))) or "(none)"
    raise SystemExit(f"No staged document called '{name}'. Staged: {have}")


def publish(pkg, collection, embed):
    chunks = pkg["chunks"]
    approved = pkg.get("approved", False)
    collection.delete(where={"source": pkg["source"]})          # remove old version of this document
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        metas = []
        for c in batch:
            m = dict(c["meta"])
            if approved:
                m["status"], m["flagged"] = "verified", 0
            m["current"] = pkg["current"]
            metas.append(m)
        collection.upsert(ids=[c["id"] for c in batch], embeddings=embed([c["text"] for c in batch]),
                          documents=[c["text"] for c in batch], metadatas=metas)
    return len(chunks)


def _update_source(collection, source, **changes):
    from school_search import fetch_all
    got = fetch_all(collection, ["metadatas"], where={"source": source})
    for i in range(0, len(got["ids"]), 2000):
        collection.update(ids=got["ids"][i:i + 2000],
                          metadatas=[{**m, **changes} for m in got["metadatas"][i:i + 2000]])
    return len(got["ids"])


def list_documents(collection):
    from school_search import fetch_all
    got = fetch_all(collection, ["metadatas"])
    docs = {}
    for m in got["metadatas"]:
        d = docs.setdefault(m["source"], {"group": m.get("group", ""), "rev": m.get("revision", ""),
                                          "current": m.get("current", ""), "n": 0, "unverified": 0, "flagged": 0})
        d["n"] += 1
        d["unverified"] += m.get("status") == "unverified"
        d["flagged"] += int(m.get("flagged", 0))
    print(f"{len(got['ids'])} chunks in {len(docs)} documents\n")
    print(f"{'document':42} {'group':9} {'rev':4} {'current':8} {'chunks':>6} {'unverified':>10} {'flagged':>7}")
    for src, d in sorted(docs.items()):
        print(f"{src[:42]:42} {d['group']:9} {d['rev']:4} {d['current']:8} {d['n']:>6} {d['unverified']:>10} {d['flagged']:>7}")
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--approve")
    ap.add_argument("--supersede")
    ap.add_argument("--remove")
    ap.add_argument("--kb-dir", default=KB_DIR)
    ap.add_argument("--staging", default=str(STAGING), help="folder holding the converted files (default: staging)")
    args = ap.parse_args()
    staging = Path(args.staging)
    collection = get_collection(args.kb_dir)

    if args.list:
        list_documents(collection)
    elif args.approve:
        path, pkg = find_package(args.approve, staging)
        pkg["approved"] = True
        path.write_text(json.dumps(pkg, indent=1, ensure_ascii=False), encoding="utf-8")
        n = _update_source(collection, pkg["source"], status="verified", flagged=0)
        print(f"Approved {pkg['source']}: {n} chunks now marked verified. (Only do this after checking the tables against the original pages.)")
    elif args.supersede:
        path, pkg = find_package(args.supersede, staging)
        pkg["current"] = "no"
        for c in pkg["chunks"]:
            c["meta"]["current"] = "no"
        path.write_text(json.dumps(pkg, indent=1, ensure_ascii=False), encoding="utf-8")
        n = _update_source(collection, pkg["source"], current="no")
        print(f"Marked {pkg['source']} as an old revision ({n} chunks). It stays searchable only if the app is told to include old revisions.")
    elif args.remove:
        _, pkg = find_package(args.remove, staging)
        collection.delete(where={"source": pkg["source"]})
        print(f"Removed {pkg['source']} from the database. (The staged file is kept; publish again to restore it.)")
    else:
        paths = [find_package(args.only, staging)[0]] if args.only else sorted(staging.glob("*.json"))
        if not paths:
            raise SystemExit(f"Nothing in {staging}/. Run convert_docs.py first.")
        print("Loading embedding model...")
        embed = default_embedder()
        for p in paths:
            pkg = json.loads(p.read_text(encoding="utf-8"))
            print(f"Publishing {pkg['source']} ({len(pkg['chunks'])} chunks)...")
            publish(pkg, collection, embed)
        print(f"\nDone. Database now holds {collection.count()} chunks.")


if __name__ == "__main__":
    main()
