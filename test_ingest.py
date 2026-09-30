"""
Minimal end-to-end RAG test: chunk two small test files (one markdown, one
Python), embed the chunks, store them in Chroma, and run a test query to
confirm retrieval actually finds the right thing.

No LLM generation yet -- this just proves the retrieval half works before
we build anything on top of it.

Run from inside the rag-assistant conda env, from the project root:
    python3 test_ingest.py
"""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language,
    MarkdownHeaderTextSplitter,
)

TEST_DOCS_DIR = Path("test_docs")
CHROMA_DB_DIR = "./chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def chunk_markdown(text: str, source: str):
    """Split markdown by headers first (keeps each section coherent),
    then further split any section that's still too long."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2")]
    )
    header_chunks = header_splitter.split_text(text)

    sub_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    chunks = []
    for doc in header_chunks:
        for piece in sub_splitter.split_text(doc.page_content):
            chunks.append({
                "text": piece,
                "source": source,
                "type": "prose",
                "section": doc.metadata.get("h2", doc.metadata.get("h1", "")),
            })
    return chunks


def chunk_python(text: str, source: str):
    """Split Python code using LangChain's language-aware splitter, which
    tries to keep functions/classes intact rather than cutting mid-function."""
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON, chunk_size=500, chunk_overlap=50
    )
    pieces = splitter.split_text(text)
    return [{"text": p, "source": source, "type": "code", "section": ""} for p in pieces]


def main():
    print(f"Loading embedding model ({EMBEDDING_MODEL})...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Setting up Chroma...")
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    try:
        client.delete_collection("test_collection")
    except Exception:
        pass
    collection = client.create_collection("test_collection")

    all_chunks = []
    for file_path in TEST_DOCS_DIR.iterdir():
        text = file_path.read_text()
        if file_path.suffix == ".md":
            chunks = chunk_markdown(text, file_path.name)
        elif file_path.suffix == ".py":
            chunks = chunk_python(text, file_path.name)
        else:
            continue
        all_chunks.extend(chunks)

    print(f"\nProduced {len(all_chunks)} chunks total:")
    for i, c in enumerate(all_chunks):
        print(f"  [{i}] type={c['type']:6s} source={c['source']:12s} section='{c['section']}'")
        print(f"      {c['text'][:80]!r}...")

    print("\nEmbedding and storing chunks...")
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts).tolist()

    collection.add(
        ids=[str(i) for i in range(len(all_chunks))],
        embeddings=embeddings,
        documents=texts,
        metadatas=[{"source": c["source"], "type": c["type"], "section": c["section"]} for c in all_chunks],
    )

    query = "What loss function was used for the multiclass CNN and why?"
    print(f"\n--- Test query: {query!r} ---")
    query_embedding = model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=3)

    for rank, (doc, meta, dist) in enumerate(zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    )):
        print(f"\nRank {rank + 1} (distance={dist:.4f}, source={meta['source']}, type={meta['type']}):")
        print(f"  {doc}")


if __name__ == "__main__":
    main()
