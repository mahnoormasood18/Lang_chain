
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from memory import (
    initialize_chat_storage,
    create_conversation,
    save_messages,
    list_conversations,
    delete_conversation,
    get_history_window
)

print("=" * 55)
print("CONVERSATION MANAGEMENT TEST")
print("=" * 55)

# 1. Initialize storage
initialize_chat_storage()

# 2. Create a test conversation
session_id = create_conversation("Test HIES conversation")

# 3. Save multiple exchanges
for i in range(1, 8):

    save_messages(
        session_id,
        f"What is HIES question {i}?",
        f"This is the answer to question {i}."
    )

# 4. List conversations
print("\n--- EXISTING CONVERSATIONS ---")

conversations = list_conversations()

for conversation in conversations:
    print("\nTitle:", conversation["title"])
    print("Session ID:", conversation["session_id"])
    print("Preview:", conversation["preview"])
    print("Created:", conversation["created_at"])
    print("Updated:", conversation["updated_at"])

# 5. Test history window
print("\n--- HISTORY WINDOW ---")

recent_messages = get_history_window(
    session_id,
    max_turns=3
)

print("Messages returned:", len(recent_messages))

for message in recent_messages:
    print(f"{message.type.upper()}: {message.content}")

# 6. Delete test conversation
print("\n--- DELETE CONVERSATION ---")

deleted = delete_conversation(session_id)

print("Deleted:", deleted)

# 7. Verify deletion
remaining = [
    conversation
    for conversation in list_conversations()
    if conversation["session_id"] == session_id
]

print("Conversation still exists:", len(remaining) > 0)

print("\nTEST COMPLETED")
