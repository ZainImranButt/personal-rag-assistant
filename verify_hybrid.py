"""
Directly print what hybrid_search actually retrieves for the focal loss
question, to verify whether the QWK content is genuinely in the retrieved
chunks now, or whether the app's answer was still partly unfounded.

Run from inside the rag-assistant conda env, from the project root:
    python3 verify_hybrid.py
"""

import re
import time

import chromadb
import ollama
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHROMA_DB_DIR = "./chroma_db"
COLLECTION_NAME = "personal_knowledge_base"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.1:8b"
N_RESULTS = 8
CANDIDATE_POOL_SIZE = 30
RRF_K = 60

QUESTION = "Why was focal loss with label smoothing used as a loss function for the multiclass DR? What was the better choice for the loss function instead of this?"

print("Loading...")
embed_model = SentenceTransformer(EMBEDDING_MODEL)
client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
collection = client.get_collection(COLLECTION_NAME)

all_data = collection.get(include=["documents", "metadatas"])
all_ids = all_data["ids"]
all_docs = all_data["documents"]
all_metas = all_data["metadatas"]


def tokenize(text):
    return re.findall(r"\w+", text.lower())


t0 = time.time()
bm25_corpus = [tokenize(doc) for doc in all_docs]
bm25_index = BM25Okapi(bm25_corpus)
print(f"BM25 built in {time.time()-t0:.1f}s\n")

print("Generating HyDE hypothetical answer...")
hyde_prompt = f"""Write a short, plausible paragraph answering this question, as if you were a knowledgeable expert in the relevant field. It's fine if some details are guessed or generic -- this is only used to help search for real documents, not shown to the user as a final answer.

Question: {QUESTION}

Hypothetical answer:"""
hypothetical_answer = ollama.generate(model=OLLAMA_MODEL, prompt=hyde_prompt)["response"].strip()
print(f"Hypothetical answer used for search:\n{hypothetical_answer}\n")
print("-" * 60)

query_embedding = embed_model.encode([hypothetical_answer]).tolist()
dense_results = collection.query(query_embeddings=query_embedding, n_results=CANDIDATE_POOL_SIZE)
dense_ids = dense_results["ids"][0]

query_tokens = tokenize(QUESTION)
bm25_scores = bm25_index.get_scores(query_tokens)
top_sparse_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:CANDIDATE_POOL_SIZE]
sparse_ids = [all_ids[i] for i in top_sparse_indices]

rrf_scores = {}
for rank, doc_id in enumerate(dense_ids):
    rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (RRF_K + rank + 1)
for rank, doc_id in enumerate(sparse_ids):
    rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (RRF_K + rank + 1)

fused_ids = sorted(rrf_scores.keys(), key=lambda doc_id: rrf_scores[doc_id], reverse=True)[:N_RESULTS]
id_to_index = {doc_id: i for i, doc_id in enumerate(all_ids)}

print(f"Top {N_RESULTS} chunks retrieved by hybrid search:\n")
for rank, doc_id in enumerate(fused_ids):
    idx = id_to_index[doc_id]
    doc = all_docs[idx]
    meta = all_metas[idx]
    has_kappa = "kappa" in doc.lower() or "qwk" in doc.lower()
    marker = " <<< CONTAINS KAPPA/QWK" if has_kappa else ""
    print(f"{rank+1}. ({meta['source']}) rrf_score={rrf_scores[doc_id]:.5f}{marker}")
    print(f"   {doc[:150]!r}...\n")
