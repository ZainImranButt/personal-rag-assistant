"""
Gradio chat interface for the personal RAG assistant.
Connects to the existing Chroma collection (does not re-ingest).

Run from inside the rag-assistant conda env, from the project root:
    python3 rag_app.py
"""

import re
import time

import chromadb
import gradio as gr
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

print("Loading embedding model...")
embed_model = SentenceTransformer(EMBEDDING_MODEL)

print("Connecting to knowledge base...")
client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
collection = client.get_collection(COLLECTION_NAME)
print(f"Ready. {collection.count()} chunks indexed.")

print("Building BM25 keyword index (one-time, for hybrid search)...")
t0 = time.time()
all_data = collection.get(include=["documents", "metadatas"])
all_ids = all_data["ids"]
all_docs = all_data["documents"]
all_metas = all_data["metadatas"]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


bm25_corpus = [tokenize(doc) for doc in all_docs]
bm25_index = BM25Okapi(bm25_corpus)
print(f"BM25 index built in {time.time() - t0:.1f}s over {len(all_docs)} chunks.")


def hybrid_search(query: str, n_results: int) -> tuple[list[str], list[dict]]:
    """Combine dense (embedding) and sparse (BM25 keyword) search results
    using reciprocal rank fusion, so literal terms that embeddings might
    under-rank (e.g. specific technical terms) still surface if a keyword
    match exists."""

    query_embedding = embed_model.encode([query]).tolist()
    dense_results = collection.query(query_embeddings=query_embedding, n_results=CANDIDATE_POOL_SIZE)
    dense_ids = dense_results["ids"][0]

    query_tokens = tokenize(query)
    bm25_scores = bm25_index.get_scores(query_tokens)
    top_sparse_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:CANDIDATE_POOL_SIZE]
    sparse_ids = [all_ids[i] for i in top_sparse_indices]

    rrf_scores = {}
    for rank, doc_id in enumerate(dense_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (RRF_K + rank + 1)
    for rank, doc_id in enumerate(sparse_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (RRF_K + rank + 1)

    fused_ids = sorted(rrf_scores.keys(), key=lambda doc_id: rrf_scores[doc_id], reverse=True)[:n_results]

    id_to_index = {doc_id: i for i, doc_id in enumerate(all_ids)}
    retrieved_docs = [all_docs[id_to_index[doc_id]] for doc_id in fused_ids]
    retrieved_metas = [all_metas[id_to_index[doc_id]] for doc_id in fused_ids]

    return retrieved_docs, retrieved_metas


def rewrite_query(message: str, history: list) -> str:
    """If there's conversation history, ask the LLM to rewrite the latest
    message as a standalone question that doesn't depend on prior turns
    (resolves pronouns like 'this project', 'it', 'that issue', etc.).

    Gradio 6.x passes history as a flat list of dicts:
    [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]
    """
    if not history:
        return message

    recent_turns = history[-8:]
    transcript = ""
    for turn in recent_turns:
        role = turn.get("role", "unknown").capitalize()
        content = turn.get("content", "")
        transcript += f"{role}: {content}\n\n"

    rewrite_prompt = f"""Given this conversation history and a new message, rewrite the new message as a standalone question that makes sense without needing the history. Resolve any pronouns or vague references (like "this project", "it", "that") into specific terms based on the history. If the new message is already standalone, return it unchanged. Return ONLY the rewritten question, nothing else.

HISTORY:
{transcript}

NEW MESSAGE: {message}

STANDALONE QUESTION:"""

    response = ollama.generate(model=OLLAMA_MODEL, prompt=rewrite_prompt)
    return response["response"].strip()


def build_prompt(question: str, retrieved_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(retrieved_chunks)
    return f"""You are a helpful assistant answering questions using ONLY the context provided below, which comes from the user's own projects, code, and past conversations.
If the answer is not contained in the context, say "I don't have that information in the provided documents" -- do not guess or use outside knowledge.

Give a THOROUGH and DETAILED answer. Use everything relevant in the context -- specific numbers, reasoning, steps taken, and technical details -- rather than a brief summary. If the context contains multiple relevant pieces of information, synthesize them all into a complete answer rather than picking just one.

CONTEXT:
{context}

QUESTION: {question}

DETAILED ANSWER:"""


def respond(message, history):
    resolved_query = rewrite_query(message, history)

    retrieved, metadatas = hybrid_search(resolved_query, N_RESULTS)

    prompt = build_prompt(message, retrieved)
    response = ollama.generate(model=OLLAMA_MODEL, prompt=prompt)
    answer = response["response"]

    seen = set()
    source_lines = []
    for meta in metadatas:
        label = f"{meta['source']} ({meta['type']})"
        if label not in seen:
            seen.add(label)
            source_lines.append(f"- {label}")

    sources_block = "\n".join(source_lines)

    resolved_note = ""
    if resolved_query != message:
        resolved_note = f"\n\n*(Searched as: \"{resolved_query}\")*"

    return f"{answer}{resolved_note}\n\n---\n**Sources:**\n{sources_block}"


custom_css = """
.gradio-container, .gradio-container * {
    color: #e6e6e6 !important;
}
.gradio-container {
    background: #0f0f1a !important;
}
.gradio-container h1, .gradio-container h2, .gradio-container h3 {
    color: #ffffff !important;
}
.block, .form, .panel, .wrap {
    background: #1a1a2e !important;
    border-color: #333355 !important;
}
textarea, input[type="text"] {
    background: #1a1a2e !important;
    border-color: #4a4a7a !important;
}
button {
    background: #6c5ce7 !important;
    color: #ffffff !important;
    border: none !important;
}
button:hover {
    background: #8177e8 !important;
}
a {
    color: #a29bfe !important;
}
code, pre {
    background: #12122a !important;
    color: #ffd479 !important;
}
"""

with gr.Blocks() as demo:
    gr.ChatInterface(
        fn=respond,
        title="Personal Knowledge Assistant",
        description="Ask about your projects, code, and past conversations. Answers are grounded only in your own indexed material.",
        examples=[
            "Why did I train at imgsz=1280 instead of the default 640?",
            "What was the WSL2 disk speed issue I ran into?",
            "What loss function did I use for the diabetic retinopathy CNN?",
        ],
    )

if __name__ == "__main__":
    demo.launch()
