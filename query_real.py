"""
Interactive query loop against the already-ingested personal knowledge base.
Run ingest_real.py first (or after adding new documents) -- this script only
reads from the existing Chroma collection, it doesn't re-embed anything.

Run from inside the rag-assistant conda env, from the project root:
    python3 query_real.py
"""

import chromadb
import ollama
from sentence_transformers import SentenceTransformer

CHROMA_DB_DIR = "./chroma_db"
COLLECTION_NAME = "personal_knowledge_base"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.1:8b"
N_RESULTS = 5


def build_prompt(question: str, retrieved_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(retrieved_chunks)
    return f"""You are a helpful assistant answering questions using ONLY the context provided below, which comes from the user's own projects, code, and notes.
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

    print("Connecting to existing Chroma collection...")
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    collection = client.get_collection(COLLECTION_NAME)
    print(f"Collection has {collection.count()} chunks indexed.\n")

    while True:
        question = input("Ask a question (or Ctrl+C to quit): ")
        if not question.strip():
            continue

        query_embedding = model.encode([question]).tolist()
        results = collection.query(query_embeddings=query_embedding, n_results=N_RESULTS)
        retrieved = results["documents"][0]

        print("\n[Retrieved chunks:]")
        for i, (doc, meta) in enumerate(zip(retrieved, results["metadatas"][0])):
            print(f"  {i+1}. ({meta['source']}, {meta['type']}) {doc[:70]!r}...")

        prompt = build_prompt(question, retrieved)
        print("\n[Generating answer...]\n")
        answer = generate_answer(prompt)
        print(f"ANSWER:\n{answer}\n")
        print("=" * 60)


if __name__ == "__main__":
    main()
