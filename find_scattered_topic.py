"""
Scan the chat export for topics/keywords that get mentioned early in a
conversation, then again much later (with a big gap in between) -- good
candidates for testing whether our RAG system handles scattered topics well.

Run from inside the rag-assistant conda env, from the project root:
    python3 find_scattered_topic.py
"""

import json
import re
from collections import defaultdict

CONVERSATIONS_FILE = "chat_export/conversations.json"

CANDIDATE_KEYWORDS = [
    "VIO drift", "failureDetection", "testworld3", "testworld4",
    "ground truth", "waypoint", "accelerometer", "excitation maneuver",
    "coordinate frame", "arming failure",
]

MIN_GAP = 50


def main():
    with open(CONVERSATIONS_FILE) as f:
        conversations = json.load(f)

    for convo in conversations:
        name = convo["name"]
        messages = convo.get("chat_messages", [])
        if len(messages) < 100:
            continue

        for keyword in CANDIDATE_KEYWORDS:
            pattern = re.compile(re.escape(keyword), re.IGNORECASE)
            matching_indices = [
                i for i, msg in enumerate(messages)
                if pattern.search(msg.get("text", ""))
            ]

            if len(matching_indices) < 2:
                continue

            gap = matching_indices[-1] - matching_indices[0]
            if gap >= MIN_GAP:
                print(f"\nConversation: {name!r} ({len(messages)} messages)")
                print(f"  Keyword: {keyword!r}")
                print(f"  First mentioned at message {matching_indices[0]}, last at {matching_indices[-1]} (gap: {gap})")
                print(f"  Total mentions: {len(matching_indices)}")

                first_text = messages[matching_indices[0]]["text"][:150]
                last_text = messages[matching_indices[-1]]["text"][:150]
                print(f"  First mention snippet: {first_text!r}...")
                print(f"  Last mention snippet:  {last_text!r}...")


if __name__ == "__main__":
    main()
