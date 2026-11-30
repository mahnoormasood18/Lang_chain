
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from tools import delete_conversation

session_id = "54e95ca8-1193-43e1-bfac-6efc02344f4f"

print("\nTesting delete_conversation without confirmation...")

result = delete_conversation.invoke({
    "session_id": session_id,
    "confirmed": False
})

print("\nTOOL OUTPUT:")
print(result)
