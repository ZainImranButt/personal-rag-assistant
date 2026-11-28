"""Tests for publish_docs.py with a stand-in embedder and a temporary database.
Run in the rag-assistant env:  python3 test_publish_docs.py"""
import copy, hashlib, json, shutil, tempfile
from pathlib import Path
import chromadb
import publish_docs as pd_

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else: failed += 1; print(f"  FAIL  {name}  {detail}")

def fake_embed(texts):      # deterministic 32-number vectors; real model is used in production
    return [[b / 255 for b in hashlib.sha256(t.encode()).digest()] for t in texts]

def chunk(i, text, **meta):
    base = {"source": "HIP-STD-101_RevC.pdf", "type": "table_row", "page": 2, "group": "company",
            "revision": "C", "current": "yes", "status": "unverified", "flagged": 1}
    return {"id": f"c{i}", "text": text, "meta": {**base, **meta}}

PKG = {"source": "HIP-STD-101_RevC.pdf", "group": "company", "revision": "C", "current": "yes", "approved": False,
       "chunks": [chunk(0, "[HIP-STD-101_RevC.pdf | page 2] Size: M12; Head Height: 7.5"),
                  chunk(1, "[HIP-STD-101_RevC.pdf | page 2] Size: M16; Head Height: 10.0", flagged=0, status="verified"),
                  chunk(2, "Bolts shall be steel.", type="text", flagged=0, status="verified")]}
OTHER = {"source": "Staff_Handbook.docx", "group": "school", "revision": "", "current": "yes", "approved": False,
         "chunks": [chunk(10, "Grade: Grade 6; Total per Term: 5800", source="Staff_Handbook.docx", group="school", revision="", flagged=0, status="verified")]}

tmp = Path(tempfile.mkdtemp())
col = pd_.get_collection(str(tmp / "kb"))
try:
    print("1. Publish")
    pd_.publish(PKG, col, fake_embed); pd_.publish(OTHER, col, fake_embed)
    check("all chunks stored", col.count() == 4, str(col.count()))
    pd_.publish(PKG, col, fake_embed)
    check("publishing the same document again does not duplicate", col.count() == 4, str(col.count()))
    changed = copy.deepcopy(PKG); changed["chunks"] = changed["chunks"][:2]
    pd_.publish(changed, col, fake_embed)
    check("re-publishing a changed document removes its stale chunk", col.count() == 3 and "c2" not in col.get()["ids"], str(col.get()["ids"]))
    pd_.publish(PKG, col, fake_embed)

    print("2. Metadata and search work the way rag_app.py expects")
    got = col.get(ids=["c0"], include=["metadatas", "documents"])
    check("metadata has source and type", got["metadatas"][0]["source"] == "HIP-STD-101_RevC.pdf" and got["metadatas"][0]["type"] == "table_row")
    res = col.query(query_embeddings=fake_embed(["[HIP-STD-101_RevC.pdf | page 2] Size: M12; Head Height: 7.5"]), n_results=1)
    check("query_embeddings search returns the exact chunk", res["ids"][0][0] == "c0")
    only_current = col.get(where={"$and": [{"current": "yes"}, {"group": "school"}]})
    check("filter by group and current works", only_current["ids"] == ["c10"], str(only_current["ids"]))

    print("3. Admin commands")
    docs = pd_.list_documents(col)
    check("list aggregates per document", docs["HIP-STD-101_RevC.pdf"]["n"] == 3 and docs["HIP-STD-101_RevC.pdf"]["flagged"] == 1 and docs["HIP-STD-101_RevC.pdf"]["unverified"] == 1)
    n = pd_._update_source(col, "HIP-STD-101_RevC.pdf", status="verified", flagged=0)
    after = pd_.list_documents(col)["HIP-STD-101_RevC.pdf"]
    check("approve marks all chunks verified and unflagged", n == 3 and after["unverified"] == 0 and after["flagged"] == 0)
    pd_._update_source(col, "HIP-STD-101_RevC.pdf", current="no")
    check("supersede marks old revision", set(m["current"] for m in col.get(where={"source": "HIP-STD-101_RevC.pdf"})["metadatas"]) == {"no"})
    check("other documents untouched by update", col.get(ids=["c10"])["metadatas"][0]["current"] == "yes")
    approved = copy.deepcopy(PKG); approved["approved"] = True
    pd_.publish(approved, col, fake_embed)
    check("an approved package publishes as verified", set(m["status"] for m in col.get(where={"source": "HIP-STD-101_RevC.pdf"})["metadatas"]) == {"verified"})
    col.delete(where={"source": "Staff_Handbook.docx"})
    check("remove deletes only that document", col.count() == 3)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
