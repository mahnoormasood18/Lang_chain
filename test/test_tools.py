
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from tools import list_user_conversations

print("\nTesting list_user_conversations tool...")

result = list_user_conversations.invoke({})

print("\nTOOL OUTPUT:")
print(result)
