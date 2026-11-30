
import os
import re
import argparse
from pathlib import Path

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

load_dotenv(PROJECT_DIR / ".env")

CHROMA_DIR = Path(
    os.getenv("CHROMA_DIR", str(PROJECT_DIR / "chroma_db"))
)

if not CHROMA_DIR.is_absolute():
    CHROMA_DIR = PROJECT_DIR / CHROMA_DIR

COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION",
    "knowledge_chunks"
)

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "all-MiniLM-L6-v2"
)

TOP_K = 6

DENSE_WEIGHT = 0.6
BM25_WEIGHT = 0.4

BATCH_SIZE = 1000


# ============================================================
# 2. INITIALIZE EMBEDDING MODEL
# ============================================================

print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    encode_kwargs={
        "normalize_embeddings": True
    }
)

print("Embedding model loaded successfully!")


# ============================================================
# 3. LOAD EXISTING CHROMA COLLECTION
# ============================================================

print("\nConnecting to existing ChromaDB...")

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(CHROMA_DIR)
)

chroma_collection = vectorstore._collection

total_documents = chroma_collection.count()

print("ChromaDB connected successfully!")
print("Collection:", COLLECTION_NAME)
print("Stored documents:", total_documents)


# ============================================================
# 4. LOAD ALL EXISTING DOCUMENTS FOR BM25
# ============================================================

def load_documents_from_chroma():

    """
    Load the exact documents and metadata already stored
    in ChromaDB.

    These documents will be used to build the BM25 retriever.

    No PDF extraction or embedding generation is performed
    during this operation.
    """

    print("\nLoading documents from ChromaDB for BM25...")

    documents = []

    for offset in range(0, total_documents, BATCH_SIZE):

        result = chroma_collection.get(
            limit=BATCH_SIZE,
            offset=offset,
            include=["documents", "metadatas"]
        )

        stored_texts = result.get("documents") or []
        stored_metadatas = result.get("metadatas") or []

        for text, metadata in zip(
            stored_texts,
            stored_metadatas
        ):

            if not text:
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata=metadata or {}
                )
            )

        print(
            f"Loaded {min(offset + BATCH_SIZE, total_documents)}"
            f"/{total_documents} documents"
        )

    print(
        f"\nTotal documents loaded for BM25: {len(documents)}"
    )

    return documents


# ============================================================
# 5. CREATE DENSE SEMANTIC RETRIEVER
# ============================================================

print("\nCreating dense retriever...")

dense_retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": TOP_K
    }
)

print("Dense retriever created successfully!")


# ============================================================
# 6. CREATE BM25 KEYWORD RETRIEVER
# ============================================================

def tokenize_text(text):

    """
    Normalize text and extract searchable terms.

    Preserves terms such as:
    - HIES
    - Punjab
    - Urban/Rural
    - NER
    - 2024-25
    """

    return re.findall(
        r"[a-zA-Z0-9]+(?:[._/-][a-zA-Z0-9]+)*",
        text.lower()
    )


print("\nCreating BM25 retriever...")

all_documents = load_documents_from_chroma()

if not all_documents:

    raise RuntimeError(
        "No documents found in ChromaDB. "
        "Run the ingestion pipeline first."
    )

bm25_retriever = BM25Retriever.from_documents(
    documents=all_documents,
    preprocess_func=tokenize_text,
    k=TOP_K
)

print("BM25 retriever created successfully!")


# ============================================================
# 7. COMBINE DENSE AND BM25 RETRIEVERS
# ============================================================

print("\nCreating hybrid ensemble retriever...")

ensemble_retriever = EnsembleRetriever(
    retrievers=[
        dense_retriever,
        bm25_retriever
    ],
    weights=[
        DENSE_WEIGHT,
        BM25_WEIGHT
    ]
)

print("Hybrid retriever created successfully!")

print("Dense weight:", DENSE_WEIGHT)
print("BM25 weight:", BM25_WEIGHT)
print("Top K:", TOP_K)


# ============================================================
# 8. HYBRID SEARCH FUNCTION
# ============================================================

def hybrid_search(query, k=TOP_K):

    """
    Search the HIES knowledge base using both
    semantic similarity and keyword matching.

    Returns the combined relevant documents.
    """

    if not query or not query.strip():

        raise ValueError(
            "Search query cannot be empty."
        )

    if k < 1:

        raise ValueError(
            "k must be at least 1."
        )

    # Update the number of results requested by each retriever.
    dense_retriever.search_kwargs["k"] = k

    bm25_retriever.k = k

    # Invoke both retrievers through the ensemble.
    results = ensemble_retriever.invoke(query)

    # Keep the final result count within the requested limit.
    return results[:k]


# ============================================================
# 9. FORMAT RETRIEVED DOCUMENTS
# ============================================================

def format_results(documents):

    """
    Display retrieved chunks with their content
    and source metadata.
    """

    if not documents:

        print("\nNo relevant documents found.")
        return

    print("\n" + "=" * 70)
    print("HYBRID RETRIEVAL RESULTS")
    print("=" * 70)

    for index, document in enumerate(documents, start=1):

        metadata = document.metadata

        page = metadata.get("page", "Unknown")

        chapter = metadata.get("chapter", "Unknown")

        chunk_type = metadata.get(
            "chunk_type",
            "Unknown"
        )

        table_title = metadata.get(
            "table_title",
            "Not applicable"
        )

        print(f"\nRESULT {index}")
        print("-" * 70)

        print(f"Page: {page}")
        print(f"Chapter: {chapter}")
        print(f"Chunk Type: {chunk_type}")

        if chunk_type == "table":

            print(f"Table Title: {table_title}")

        print("\nCONTENT:")
        print(document.page_content)

        print("\n" + "-" * 70)


# ============================================================
# 10. MAIN FUNCTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="HIES Hybrid Retrieval System"
    )

    parser.add_argument(
        "--query",
        type=str,
        default="What is the literacy rate in rural Punjab?",
        help="Question to search in the HIES knowledge base"
    )

    parser.add_argument(
        "--k",
        type=int,
        default=TOP_K,
        help="Number of final documents to retrieve"
    )

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("PAKISTAN HOUSEHOLD INSIGHTS ASSISTANT")
    print("HYBRID RETRIEVAL SYSTEM")
    print("=" * 70)

    print("\nUser Query:")
    print(args.query)

    results = hybrid_search(
        query=args.query,
        k=args.k
    )

    format_results(results)

    print("\nHybrid retrieval completed successfully!")


if __name__ == "__main__":

    main()
