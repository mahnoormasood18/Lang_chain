
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

PROJECT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_DIR / ".env"

print("Project directory:", PROJECT_DIR)
print(".env exists:", ENV_PATH.exists())

load_dotenv(ENV_PATH, override=True)

model = os.getenv("OPENROUTER_MODEL")
api_key = os.getenv("OPENROUTER_API_KEY")

print("Loaded model:", repr(model))
print("API key loaded:", bool(api_key))
print("API key starts with:", api_key[:10] if api_key else "MISSING")

if not model or model == "your_openrouter_model_id":
    raise ValueError("OPENROUTER_MODEL is missing or still contains a placeholder.")

if not api_key:
    raise ValueError("OPENROUTER_API_KEY is missing.")

llm = ChatOpenAI(
    model=model,
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
    temperature=0
)

response = llm.invoke("Explain RAG in two simple sentences.")
print("\nMODEL RESPONSE:")
print(response.content)
