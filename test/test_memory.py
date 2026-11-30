import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
from memory import (
    initialize_chat_storage,
    create_conversation,
    save_messages,
    load_messages
)

print("=" * 50)
print("POSTGRESQL CHAT STORAGE TEST")
print("=" * 50)

# Initialize tables
initialize_chat_storage()

# Create conversation
session_id = create_conversation()

# Save one user/assistant exchange
save_messages(
    session_id,
    "What is HIES 2024-25?",
    "HIES 2024-25 is Pakistan's Household Integrated Economic Survey."
)

# Retrieve messages
messages = load_messages(session_id)

print("\nRETRIEVED CHAT HISTORY")

for message in messages:
    print(f"\n{message.type.upper()}: {message.content}")

print("\nSession ID:", session_id)
print("\nTest completed.")
