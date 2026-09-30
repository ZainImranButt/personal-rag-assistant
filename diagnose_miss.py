"""
Diagnose why a known-relevant chunk (about Quadratic Weighted Kappa) didn't
get retrieved for a question about loss functions. Computes the actual
similarity ranking, not just guesses at "semantic mismatch."

Run from inside the rag-assistant conda env, from the project root:
    python3 diagnose_miss.py
"""

import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DB_DIR = "./chroma_db"
COLLECTION_NAME = "personal_knowledge_base"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

ORIGINAL_QUESTION = "Why was focal loss with label smoothing used as a loss function for the multiclass DR? What was the better choice for the loss function instead of this?"


def main():
    model = SentenceTransformer(EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    collection = client.get_collection(COLLECTION_NAME)

    query_embedding = model.encode([ORIGINAL_QUESTION]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=50)

    print(f"Searching top 50 results for the question:\n{ORIGINAL_QUESTION!r}\n")
    print("Looking for chunks mentioning 'kappa' or 'QWK'...\n")

    found_at_rank = None
    for rank, (doc, meta, dist) in enumerate(zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    )):
        if "kappa" in doc.lower() or "qwk" in doc.lower():
            found_at_rank = rank + 1
            print(f"FOUND at rank {rank + 1} (distance={dist:.4f}, source={meta['source']})")
            print(f"  {doc[:200]!r}...\n")

    if found_at_rank is None:
        print("Not found in top 50 at all.")
    else:
        print(f"\nSummary: QWK content first appears at rank {found_at_rank}.")
        print(f"Our app only uses top 8 (N_RESULTS=8), so this {'WAS' if found_at_rank <= 8 else 'was NOT'} being retrieved in practice.")

    print("\n--- For comparison, here's what WAS in the actual top 8: ---")
    for rank in range(8):
        doc = results["documents"][0][rank]
        meta = results["metadatas"][0][rank]
        dist = results["distances"][0][rank]
        print(f"{rank+1}. (distance={dist:.4f}, {meta['source']}) {doc[:100]!r}...")


if __name__ == "__main__":
    main()
