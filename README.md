# Personal Knowledge Assistant (Local RAG)

A fully local, retrieval-augmented generation (RAG) system over my own projects, code, and past AI conversations — built to be genuinely useful (a real, queryable personal knowledge base) and to deliberately test how well RAG actually works, not just whether it technically runs.

Built entirely with free, local tools: no paid API calls, no cloud dependency for generation. Runs on a single consumer GPU (RTX 3070 Ti, 8GB VRAM).

## What it does

- Ingests code and documentation from real GitHub repos, and full exported Claude chat history
- Answers questions grounded only in that ingested material (not general model knowledge)
- Refuses to answer when the information genuinely isn't present, rather than guessing
- Resolves multi-turn follow-up questions ("what about *this* project?") using conversation history
- Combines semantic (embedding) search with keyword search and a hypothetical-answer generation step, to handle both paraphrased and vocabulary-mismatched queries

## Architecture

| Component | Choice | Why |
|---|---|---|
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Free, local, fast enough to run on CPU if needed |
| Vector store | ChromaDB | Lightweight, no separate server needed |
| Generation LLM | Llama 3.1 8B via Ollama | Fully local and free — deliberately chosen over an API-based model to keep this project at zero cost |
| Chunking | `langchain-text-splitters`, language/structure-aware | Code, markdown, and chat content are chunked differently (see below) |
| UI | Gradio `ChatInterface` | Same tool used in the VisDrone project; chat-native component fits this use case directly |

## Data sources

- **Code + docs**: two personal GitHub repos (`visdrone-detector`, `autonomous-drone-navigation`) — `.py` and `.md` files, recursively scanned, with training outputs/datasets/caches explicitly excluded
- **Chat history**: the official Claude data export (`Settings → Privacy → Export data`), covering real past conversations — code, debugging sessions, and project discussions

**Chunking strategy differs by content type**, since naive fixed-size splitting breaks meaning:
- Code: split using `langchain`'s Python-aware splitter, which tries to preserve function/class boundaries
- Markdown/docs: split by header first (keeps each section coherent), then further split if a section is still long
- Chat history: grouped into (question, full response) exchanges rather than individual messages, so a question and its answer are never separated by chunking. Each conversation's own pre-generated summary (included in Anthropic's export) is also indexed as a separate, searchable chunk

## Evaluation

Rather than assume the system works because it runs, each major design decision was tested against real questions with knowable answers, and iterated on when it failed — mirroring the same measure-first approach used in the VisDrone project's SAHI/occlusion analysis.

### 1. Core pipeline validation

On a small, controlled test set (a markdown file + a Python file with a known answer baked in), the system correctly retrieved the right chunk out of unrelated candidates, and correctly refused to answer a question with no relevant context in scope — confirming the hallucination guard works before scaling up.

### 2. Real-data test: information that only exists in chat history

Asked *"What was the WSL2 disk speed issue I ran into?"* — a real problem diagnosed entirely in conversation, never written into any project file. Before chat history was ingested, the system correctly said it didn't have the information (no hallucination). After ingesting chat history, it answered correctly and precisely, citing the actual root cause (WSL2's 9p cross-filesystem translation layer) — a clean, direct demonstration that chat export closes a real information gap that code/docs alone can't.

### 3. Scattered-topic retrieval (cross-conversation)

Tested whether the system could connect two mentions of the same issue (a recurring drone "accelerometer arming failure" bug) separated by 176 messages within one conversation. Retrieval successfully surfaced both mentions — and additionally pulled relevant content from a *second*, separate conversation discussing the same underlying issue. The synthesized narrative connecting the two mentions could not be fully verified against my own memory of events, which is itself an honest limitation of self-evaluating a system built on personal recall.

### 4. Multi-turn follow-up questions

Follow-up questions using vague references ("what are the details of *this* project?") initially retrieved irrelevant content, because retrieval ran independently per-turn with no conversation awareness. Fixed with a query-rewriting step: before retrieval, the LLM rewrites the latest message into a standalone question using recent conversation history (resolving "this project" → "the diabetic retinopathy project", etc.). Verified working correctly after the fix, across a 3-question follow-up sequence in a fresh session.

### 5. A genuine, multi-layered retrieval failure (the most substantial finding)

Asked about the best loss function for an ordinal medical classification problem. The system missed a real, known-correct answer (quadratic weighted kappa) that existed clearly in the ingested chat history. This was investigated in three stages, not just patched once:

- **Diagnosis**: measured the actual retrieval ranking directly. The relevant content scored a similarity distance of 1.11, while everything in the retrieved top-8 scored under 0.93 — a real, substantial gap, not a borderline miss. Root cause: the question used "loss function" vocabulary; the source material discussed the same idea using "metric" vocabulary. Pure embedding search under-ranked it due to this terminology gap.
- **First fix attempt — hybrid search**: added BM25 keyword search alongside embeddings, combined via reciprocal rank fusion. This is the standard fix for cases where dense search under-ranks specific terms. Result: **did not fix this case**. Diagnosis: BM25 can only match words literally present in the query — and the query never contained "kappa," "QWK," or "ordinal" at all. This revealed a second, distinct failure mode (a vocabulary *gap*, not a ranking *mismatch*) that hybrid search cannot address.
- **Second fix attempt — HyDE**: generate a hypothetical answer to the question first, and embed that instead of the literal question, so search vocabulary matches source vocabulary. Result: partial improvement (a kappa-related chunk entered the top 8 for the first time) but still didn't surface the specific chunk with the explicit recommendation. Root cause: HyDE's effectiveness is bounded by how well the *generating* model already knows the right domain vocabulary — Llama 3.1 8B's own hypothetical answer didn't reach for "quadratic weighted kappa" either, since it doesn't reliably know that's the standard answer for ordinal medical grading tasks.

**Honest conclusion**: this remains a partially-unresolved limitation. The clear next fix — using a stronger model specifically for hypothetical-answer generation — was identified but deliberately not pursued, since it would require a paid API call, conflicting with this project's explicit zero-cost constraint.

## Known limitations

- **Local model ceiling**: Llama 3.1 8B occasionally produces answers that are directionally right but garble specific relationships between facts (see the arming-failure test above) — a synthesis-quality limitation separate from retrieval correctness.
- **Vocabulary-gap retrieval failures**: as documented in detail above, remains a real, only-partially-mitigated weakness, particularly for questions where the "correct" domain terminology differs from how the question is naturally phrased.
- **No re-ranking step**: results are combined via reciprocal rank fusion only; a dedicated re-ranking model (common in production RAG systems) was not implemented, given time/scope constraints.
- **Single-embedding-model setup**: only one embedding model was tested; a stronger embedding model might narrow the vocabulary gap independently of the HyDE/hybrid-search work above — not evaluated here.

## Running it

```bash
# Environment
conda create -n rag-assistant python=3.10 -y
conda activate rag-assistant
pip install chromadb sentence-transformers langchain-text-splitters gradio ollama rank_bm25

# Ollama (local LLM runtime)
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.1:8b

# Ingest your own data (edit SOURCE_DIRS in ingest_real.py first)
python3 ingest_real.py
python3 ingest_chats.py   # requires your own Claude data export in chat_export/

# Run the app
python3 rag_app.py
```

**Privacy note**: this repo's `.gitignore` deliberately excludes `chat_export/` and `chroma_db/` — real personal conversation data and its derived embeddings are never meant to be committed. If you fork this, your own exported chat data stays local by default.
