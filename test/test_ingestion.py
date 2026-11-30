
import json
from pathlib import Path

import chromadb


PROJECT_DIR = Path(__file__).resolve().parent.parent

REVIEW_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "ingestion_review.json"
)

CHROMA_DIR = PROJECT_DIR / "chroma_db"


# 1. Inspect review report
with open(REVIEW_PATH, "r", encoding="utf-8") as file:
    review_items = json.load(file)

print("=" * 55)
print("INGESTION REVIEW REPORT")
print("=" * 55)

print("Total review items:", len(review_items))

print("\nFirst 15 review items:")

for item in review_items[:15]:
    print(item)


# 2. Inspect ChromaDB
client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

collection = client.get_collection(
    name="knowledge_chunks"
)

print("\n" + "=" * 55)
print("CHROMA DATABASE")
print("=" * 55)

print("Total documents:", collection.count())


# 3. Count text and table chunks
result = collection.get(
    include=["metadatas"]
)

type_counts = {}

for metadata in result["metadatas"]:

    chunk_type = metadata.get(
        "chunk_type",
        "Unknown"
    )

    type_counts[chunk_type] = (
        type_counts.get(chunk_type, 0) + 1
    )

print("\nDocument types:")

for chunk_type, count in type_counts.items():
    print(f"{chunk_type}: {count}")


# 4. Inspect table extracted from page 100
page_100 = collection.get(
    where={
        "$and": [
            {"page": 100},
            {"chunk_type": "table"}
        ]
    },
    include=["documents", "metadatas"]
)

print("\n" + "=" * 55)
print("TABLES FROM PDF PAGE 100")
print("=" * 55)

for document, metadata in zip(
    page_100["documents"],
    page_100["metadatas"]
):

    print("\nMetadata:")
    print(metadata)

    print("\nExtracted content:")
    print(document)

    print("-" * 55)
