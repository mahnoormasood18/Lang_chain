
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

load_dotenv(PROJECT_DIR / ".env", override=True)

# Import all four tools
from tools import (
    search_report,
    search_chat_history,
    list_user_conversations,
    delete_conversation
)

# Initialize OpenRouter model
llm = ChatOpenAI(
    model=os.getenv("OPENROUTER_MODEL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0
)

# Register tools with the model
tools = [
    search_report,
    search_chat_history,
    list_user_conversations,
    delete_conversation
]

llm_with_tools = llm.bind_tools(tools)

print("\nAll four tools successfully bound to the model.")

# Ask a question that should trigger report search
response = llm_with_tools.invoke(
    "Use the report search tool to find the literacy rate "
    "in rural Punjab. Do not answer without searching."
)

print("\nMODEL TOOL CALLS:")

if response.tool_calls:
    for tool_call in response.tool_calls:
        print("Tool name:", tool_call["name"])
        print("Arguments:", tool_call["args"])
        print("Tool call ID:", tool_call["id"])
else:
    print("The model did not request a tool call.")
    print("Model response:", response.content)
