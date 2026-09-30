"""
Ingest the Claude chat export (conversations.json) into the existing RAG
knowledge base. Adds two kinds of chunks per conversation:
  - one "chat_summary" chunk using Anthropic's own pre-generated summary
  - "chat_exchange" chunks, each a human question + Claude's response,
    further split if long

This ADDS to the existing collection (doesn't wipe it), using an "chat-"
ID prefix to avoid colliding with the code/doc chunks already indexed.

Run from inside the rag-assistant conda env, from the project root:
    python3 ingest_chats.py
"""

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

CONVERSATIONS_FILE = "chat_export/conversations.json"
CHROMA_DB_DIR = "./chroma_db"
COLLECTION_NAME = "personal_knowledge_base"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def build_exchanges(chat_messages):
    """Group messages into (human question, assistant response) exchanges.
    An exchange starts at each human message and absorbs all following
    assistant messages until the next human message."""
    exchanges = []
    current = None

    for msg in chat_messages:
        text = msg.get("text", "").strip()
        if not text:
            continue

        if msg["sender"] == "human":
            if current is not None:
                exchanges.append(current)
            current = {"question": text, "answers": []}
        else:
            if current is not None:
                current["answers"].append(text)

    if current is not None:
        exchanges.append(current)

    return exchanges


def main():
    print(f"Loading conversations from {CONVERSATIONS_FILE}...")
    with open(CONVERSATIONS_FILE) as f:
        conversations = json.load(f)
    print(f"Found {len(conversations)} conversations.\n")

    print(f"Loading embedding model ({EMBEDDING_MODEL})...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Connecting to existing Chroma collection...")
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    collection = client.get_or_create_collection(COLLECTION_NAME)
    existing_count = collection.count()
    print(f"Collection currently has {existing_count} chunks.\n")

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

    all_chunks = []

    for convo in conversations:
        name = convo.get("name", "Untitled")
        summary = convo.get("summary", "").strip()

        if summary:
            all_chunks.append({
                "text": summary,
                "source": name,
                "type": "chat_summary",
            })

        exchanges = build_exchanges(convo.get("chat_messages", []))
        for exch in exchanges:
            answer_text = "\n".join(exch["answers"])
            exchange_text = f"Q: {exch['question']}\nA: {answer_text}"

            for piece in splitter.split_text(exchange_text):
                all_chunks.append({
                    "text": piece,
                    "source": name,
                    "type": "chat_exchange",
                })

    print(f"Produced {len(all_chunks)} chunks from chat export.")

    if not all_chunks:
        print("No chunks produced -- nothing to add.")
        return

    print("\nEmbedding and storing...")
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    BATCH_SIZE = 500
    for i in range(0, len(all_chunks), BATCH_SIZE):
        batch = all_chunks[i:i + BATCH_SIZE]
        batch_embeddings = embeddings[i:i + BATCH_SIZE]
        collection.add(
            ids=[f"chat-{i + j}" for j in range(len(batch))],
            embeddings=batch_embeddings,
            documents=[c["text"] for c in batch],
            metadatas=[{"source": c["source"], "type": c["type"]} for c in batch],
        )

    print(f"\nDone. Collection now has {collection.count()} total chunks (was {existing_count}).")


if __name__ == "__main__":
    main()
