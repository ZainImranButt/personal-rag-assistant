"""
Full RAG loop: retrieve relevant chunks (as before), then send them to a
local Ollama model to generate an actual grounded answer.

Run from inside the rag-assistant conda env, from the project root:
    python3 test_generate.py
"""

from pathlib import Path

import chromadb
import ollama
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language,
    MarkdownHeaderTextSplitter,
)

TEST_DOCS_DIR = Path("test_docs")
CHROMA_DB_DIR = "./chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.1:8b"
N_RESULTS = 3


def chunk_markdown(text: str, source: str):
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "h1"), ("##", "h2")])
    header_chunks = header_splitter.split_text(text)
    sub_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = []
    for doc in header_chunks:
        for piece in sub_splitter.split_text(doc.page_content):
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
    return [{"text": p, "source": source, "type": "code", "section": ""} for p in pieces]


def build_prompt(question: str, retrieved_chunks: list[str]) -> str:
    """Construct the prompt sent to the LLM: retrieved context + strict
    grounding instruction + the actual question."""
    context = "\n\n---\n\n".join(retrieved_chunks)
    return f"""You are a helpful assistant answering questions using ONLY the context provided below.
If the answer is not contained in the context, say "I don't have that information in the provided documents" -- do not guess or use outside knowledge.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def generate_answer(prompt: str) -> str:
    response = ollama.generate(model=OLLAMA_MODEL, prompt=prompt)
    return response["response"]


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
            all_chunks.extend(chunk_markdown(text, file_path.name))
        elif file_path.suffix == ".py":
            all_chunks.extend(chunk_python(text, file_path.name))

    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts).tolist()
    collection.add(
        ids=[str(i) for i in range(len(all_chunks))],
        embeddings=embeddings,
        documents=texts,
        metadatas=[{"source": c["source"], "type": c["type"], "section": c["section"]} for c in all_chunks],
    )
    print(f"Indexed {len(all_chunks)} chunks.\n")

    while True:
        question = input("Ask a question (or Ctrl+C to quit): ")
        if not question.strip():
            continue

        query_embedding = model.encode([question]).tolist()
        results = collection.query(query_embeddings=query_embedding, n_results=N_RESULTS)
        retrieved = results["documents"][0]

        print("\n[Retrieved chunks:]")
        for i, (doc, meta) in enumerate(zip(retrieved, results["metadatas"][0])):
            print(f"  {i+1}. ({meta['source']}, {meta['type']}) {doc[:60]!r}...")

        prompt = build_prompt(question, retrieved)
        print("\n[Generating answer...]\n")
        answer = generate_answer(prompt)
        print(f"ANSWER:\n{answer}\n")
        print("=" * 60)


if __name__ == "__main__":
    main()
