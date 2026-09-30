"""
Ingest real project repos into the RAG knowledge base: recursively scans
given source directories, skips irrelevant folders (git internals, datasets,
training outputs, caches), chunks code/markdown/text files appropriately,
and stores embeddings in a persistent Chroma collection.

Run from inside the rag-assistant conda env, from the project root:
    python3 ingest_real.py
"""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language,
    MarkdownHeaderTextSplitter,
)

# --- Config ---
SOURCE_DIRS = [
    "/mnt/d/WSL-ML-project/visdrone-detector",
    "/home/zaini/autonomous-drone-navigation",
]

EXCLUDE_DIRS = {
    ".git", "__pycache__", "runs", "datasets", ".gradio",
    "node_modules", "venv", ".venv", "chroma_db", "build", "dist",
}

CODE_EXTENSIONS = {".py"}
TEXT_EXTENSIONS = {".md", ".txt", ".yaml", ".yml"}

CHROMA_DB_DIR = "./chroma_db"
COLLECTION_NAME = "personal_knowledge_base"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def should_skip(path: Path) -> bool:
    return any(part in EXCLUDE_DIRS for part in path.parts)


def chunk_markdown(text: str, source: str):
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "h1"), ("##", "h2")])
    try:
        header_chunks = header_splitter.split_text(text)
    except Exception:
        header_chunks = [type("Doc", (), {"page_content": text, "metadata": {}})()]

    sub_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = []
    for doc in header_chunks:
        for piece in sub_splitter.split_text(doc.page_content):
            if piece.strip():
                chunks.append({
                    "text": piece, "source": source, "type": "prose",
                    "section": doc.metadata.get("h2", doc.metadata.get("h1", "")),
                })
    return chunks


def chunk_python(text: str, source: str):
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON, chunk_size=500, chunk_overlap=50
    )
    pieces = splitter.split_text(text)
    return [{"text": p, "source": source, "type": "code", "section": ""} for p in pieces if p.strip()]


def gather_files():
    all_files = []
    for source_dir in SOURCE_DIRS:
        base = Path(source_dir)
        if not base.exists():
            print(f"WARNING: source dir not found, skipping: {source_dir}")
            continue
        for path in base.rglob("*"):
            if path.is_file() and not should_skip(path):
                if path.suffix in CODE_EXTENSIONS or path.suffix in TEXT_EXTENSIONS:
                    all_files.append(path)
    return all_files


def main():
    print("Gathering files...")
    files = gather_files()
    print(f"Found {len(files)} files to ingest.\n")

    print(f"Loading embedding model ({EMBEDDING_MODEL})...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Setting up Chroma...")
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    all_chunks = []
    skipped = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as e:
            skipped.append((str(path), str(e)))
            continue

        rel_source = "/".join(path.parts[-3:])

        if path.suffix in CODE_EXTENSIONS:
            all_chunks.extend(chunk_python(text, rel_source))
        else:
            all_chunks.extend(chunk_markdown(text, rel_source))

    print(f"Produced {len(all_chunks)} chunks from {len(files) - len(skipped)} files.")
    if skipped:
        print(f"Skipped {len(skipped)} files due to read errors (likely binary/encoding issues):")
        for name, err in skipped[:5]:
            print(f"  {name}: {err}")

    if not all_chunks:
        print("No chunks produced -- nothing to embed. Check SOURCE_DIRS paths.")
        return

    print("\nEmbedding and storing (this may take a minute for a real corpus)...")
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    BATCH_SIZE = 500
    for i in range(0, len(all_chunks), BATCH_SIZE):
        batch = all_chunks[i:i + BATCH_SIZE]
        batch_embeddings = embeddings[i:i + BATCH_SIZE]
        collection.add(
            ids=[str(i + j) for j in range(len(batch))],
            embeddings=batch_embeddings,
            documents=[c["text"] for c in batch],
            metadatas=[{"source": c["source"], "type": c["type"], "section": c["section"]} for c in batch],
        )

    print(f"\nDone. Indexed {len(all_chunks)} chunks into collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()
