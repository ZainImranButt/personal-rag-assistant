"""
Brute-force keyword search across the raw chat export, bypassing embeddings
entirely. Used to find real content we suspect exists but that semantic
search failed to retrieve -- confirms ground truth before diagnosing why.

Run from inside the rag-assistant conda env, from the project root:
    python3 search_raw.py
"""

import json
import re

CONVERSATIONS_FILE = "chat_export/conversations.json"

SEARCH_TERMS = [
    "kappa", "quadratic weighted", "QWK", "ordinal", "CORAL", "CORN",
    "earth mover", "EMD loss", "ordinal regression",
]


def main():
    with open(CONVERSATIONS_FILE) as f:
        conversations = json.load(f)

    for convo in conversations:
        name = convo["name"]
        messages = convo.get("chat_messages", [])

        for term in SEARCH_TERMS:
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            for i, msg in enumerate(messages):
                text = msg.get("text", "")
                if pattern.search(text):
                    match_pos = pattern.search(text).start()
                    start = max(0, match_pos - 100)
                    end = min(len(text), match_pos + 300)
                    snippet = text[start:end]
                    print(f"\n=== Match for {term!r} in {name!r}, message {i} ({msg['sender']}) ===")
                    print(f"...{snippet}...")


if __name__ == "__main__":
    main()
