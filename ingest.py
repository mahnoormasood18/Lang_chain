
import os
import re
import json
import argparse
from pathlib import Path
from collections import defaultdict

import pymupdf
import pdfplumber
import chromadb

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

load_dotenv(PROJECT_DIR / ".env")

# PDF path can be configured in .env.
# Relative paths are resolved from the project directory.
pdf_setting = os.getenv(
    "PDF_PATH",
    "data/raw/HIES_Report_2024-25-Social-indicators-Reportupdated.pdf"
)

PDF_PATH = Path(pdf_setting)

if not PDF_PATH.is_absolute():
    PDF_PATH = PROJECT_DIR / PDF_PATH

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

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 32

REVIEW_DIR = PROJECT_DIR / "data" / "processed"


# ============================================================
# 2. HEADING DETECTION
# ============================================================

def detect_heading(page_text):
    """
    Try to identify an explicitly numbered chapter or section.

    If no reliable heading is found, return None rather than
    guessing the chapter.
    """

    lines = [
        line.strip()
        for line in page_text.splitlines()
        if line.strip()
    ]

    for line in lines[:20]:

        if re.match(
            r"^(chapter|section)\s+[\w.-]+",
            line,
            re.IGNORECASE
        ):
            return line

    return None


# ============================================================
# 3. PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_pages():

    print("\n" + "=" * 60)
    print("STEP 1: PDF TEXT EXTRACTION")
    print("=" * 60)

    pages_data = []

    with pymupdf.open(PDF_PATH) as pdf:

        total_pages = len(pdf)

        print(f"PDF: {PDF_PATH.name}")
        print(f"Total pages: {total_pages}")

        current_chapter = None

        for page_index, page in enumerate(pdf):

            page_number = page_index + 1

            page_text = page.get_text("text", sort=True).strip()

            detected_heading = detect_heading(page_text)

            if detected_heading:
                current_chapter = detected_heading

            pages_data.append({
                "page": page_number,
                "chapter": current_chapter,
                "text": page_text
            })

            if page_number % 25 == 0 or page_number == total_pages:
                print(
                    f"Processed page {page_number}/{total_pages}"
                )

    nonempty_pages = sum(
        1 for page in pages_data if page["text"]
    )

    print(f"\nPages processed: {len(pages_data)}")
    print(f"Pages containing text: {nonempty_pages}")
    print(
        f"Pages without extracted text: "
        f"{len(pages_data) - nonempty_pages}"
    )

    return pages_data


# ============================================================
# 4. NARRATIVE TEXT CHUNKING
# ============================================================

def create_text_chunks(pages_data):

    print("\n" + "=" * 60)
    print("STEP 2: TEXT CHUNKING")
    print("=" * 60)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    text_chunks = []

    for page_info in pages_data:

        page_text = page_info["text"].strip()

        if not page_text:
            continue

        chunks = splitter.split_text(page_text)

        for chunk_index, chunk in enumerate(chunks):

            text_chunks.append({
                "text": chunk,
                "metadata": {
                    "page": page_info["page"],
                    "chapter": (
                        page_info["chapter"] or "Unknown"
                    ),
                    "chunk_type": "text",
                    "chunk_index": chunk_index,
                    "source_file": PDF_PATH.name
                }
            })

    print(f"Text chunks generated: {len(text_chunks)}")

    return text_chunks


# ============================================================
# 5. TABLE CLEANING
# ============================================================

def clean_cell(value):

    if value is None:
        return ""

    value = str(value)

    # Normalize line breaks and repeated spaces.
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def clean_table(rows):
    """
    Clean empty rows and normalize cell values.

    Blank cells are preserved because they may represent
    merged or multi-level table headers.
    """

    if not rows:
        return []

    cleaned_rows = []

    for row in rows:

        if row is None:
            continue

        cleaned_row = [
            clean_cell(cell)
            for cell in row
        ]

        # Remove completely empty rows.
        if not any(cleaned_row):
            continue

        cleaned_rows.append(cleaned_row)

    if not cleaned_rows:
        return []

    # Make all rows the same width.
    max_columns = max(
        len(row) for row in cleaned_rows
    )

    normalized_rows = []

    for row in cleaned_rows:

        row = row + [""] * (max_columns - len(row))

        normalized_rows.append(row)

    return normalized_rows


# ============================================================
# 6. TABLE CLASSIFICATION AND HEADER DETECTION
# ============================================================

def classify_table(rows):

    combined_text = " ".join(
        cell.lower()
        for row in rows
        for cell in row
    )

    # Identify table-of-contents style tables.
    if (
        "table description" in combined_text
        or (
            "sr.#" in combined_text
            and "page" in combined_text
        )
    ):
        return "table_of_contents"

    # Other extracted tables are treated as statistical
    # candidates, not guaranteed statistical tables.
    return "statistical_candidate"


def find_header_row(rows):

    if not rows:
        return None

    # Prefer a row that looks like a table-of-contents header.
    for index, row in enumerate(rows[:8]):

        row_text = " ".join(
            cell.lower() for cell in row
        )

        if (
            "table description" in row_text
            or (
                "sr.#" in row_text
                and "page" in row_text
            )
        ):
            return index

    # Look for the row with the greatest number of populated
    # cells in the first few rows.
    #
    # Choosing the last row in a tie helps preserve multi-level
    # headers, such as the HIES NER table.
    candidate_rows = rows[:8]

    populated_counts = [
        sum(1 for cell in row if cell.strip())
        for row in candidate_rows
    ]

    if not populated_counts or max(populated_counts) < 2:
        return None

    maximum = max(populated_counts)

    best_index = max(
        index
        for index, count in enumerate(populated_counts)
        if count == maximum
    )

    return best_index


def extract_table_title(rows):

    for row in rows[:5]:

        for cell in row:

            match = re.search(
                r"\bTable\s+\d+[a-zA-Z]?\b",
                cell,
                re.IGNORECASE
            )

            if match:
                return match.group(0)

    return "Unknown"


# ============================================================
# 7. CONVERT TABLES INTO MARKDOWN
# ============================================================

def convert_table_to_markdown(rows, header_index):

    if not rows:
        return ""

    if header_index is None:
        header_index = 0

    header = rows[header_index]

    body_rows = rows[header_index + 1:]

    # If the detected header contains too few useful cells,
    # use generic column labels instead of losing the data.
    if sum(bool(cell.strip()) for cell in header) < 2:

        column_count = len(header)

        header = [
            f"Column {index + 1}"
            for index in range(column_count)
        ]

        body_rows = rows

    def escape_cell(value):

        value = clean_cell(value)

        return value.replace("|", r"\|")

    markdown_lines = []

    markdown_lines.append(
        "| " + " | ".join(
            escape_cell(cell) for cell in header
        ) + " |"
    )

    markdown_lines.append(
        "| " + " | ".join(
            ["---"] * len(header)
        ) + " |"
    )

    for row in body_rows:

        # Match the header width.
        row = row[:len(header)]

        row = row + [""] * (len(header) - len(row))

        markdown_lines.append(
            "| " + " | ".join(
                escape_cell(cell) for cell in row
            ) + " |"
        )

    return "\n".join(markdown_lines)


# ============================================================
# 8. TABLE QUALITY CHECKS
# ============================================================

def assess_table_quality(rows, header_index):

    reasons = []

    if not rows:
        return True, ["Empty table"]

    row_count = len(rows)
    column_count = len(rows[0])

    if row_count < 2:
        reasons.append("Fewer than two nonempty rows")

    if column_count < 2:
        reasons.append("Fewer than two columns")

    total_cells = row_count * column_count

    populated_cells = sum(
        1
        for row in rows
        for cell in row
        if cell.strip()
    )

    populated_ratio = (
        populated_cells / total_cells
        if total_cells else 0
    )

    if populated_ratio < 0.35:
        reasons.append("Very sparse extracted table")

    if header_index is None:
        reasons.append("Header row could not be identified")

    return bool(reasons), reasons


# ============================================================
# 9. TABLE EXTRACTION
# ============================================================

def extract_tables(pages_data):

    print("\n" + "=" * 60)
    print("STEP 3: TABLE EXTRACTION")
    print("=" * 60)

    page_lookup = {
        page["page"]: page
        for page in pages_data
    }

    table_chunks = []

    review_items = []

    total_detected = 0
    total_extracted = 0

    pages_with_tables = set()

    with pdfplumber.open(PDF_PATH) as pdf:

        for page_index, page in enumerate(pdf.pages):

            page_number = page_index + 1

            # Detect tables once and extract from those objects.
            detected_tables = page.find_tables()

            total_detected += len(detected_tables)

            if detected_tables:
                pages_with_tables.add(page_number)

            extracted_on_page = 0

            for table_index, table_object in enumerate(
                detected_tables
            ):

                try:
                    raw_rows = table_object.extract()

                    rows = clean_table(raw_rows)

                    if not rows:
                        review_items.append({
                            "page": page_number,
                            "table_index": table_index,
                            "reason": ["Empty extraction"]
                        })
                        continue

                    category = classify_table(rows)

                    header_index = find_header_row(rows)

                    markdown_table = convert_table_to_markdown(
                        rows,
                        header_index
                    )

                    needs_review, reasons = assess_table_quality(
                        rows,
                        header_index
                    )

                    table_title = extract_table_title(rows)

                    page_info = page_lookup.get(
                        page_number, {}
                    )

                    chapter = (
                        page_info.get("chapter") or "Unknown"
                    )

                    metadata = {
                        "page": page_number,
                        "chapter": chapter,
                        "chunk_type": "table",
                        "table_index": table_index,
                        "table_category": category,
                        "table_title": table_title,
                        "needs_review": needs_review,
                        "source_file": PDF_PATH.name
                    }

                    # Preserve preceding rows as header context.
                    # This is important for multi-level headers.
                    context_rows = (
                        rows[:header_index]
                        if header_index is not None
                        else []
                    )

                    header_context = []

                    for context_row in context_rows:

                        context_text = " | ".join(
                            cell for cell in context_row
                            if cell
                        )

                        if context_text:
                            header_context.append(context_text)

                    if header_context:

                        context_text = (
                            "Table header context: "
                            + " ; ".join(header_context)
                        )

                        markdown_table = (
                            context_text
                            + "\n\n"
                            + markdown_table
                        )

                    table_chunks.append({
                        "text": markdown_table,
                        "metadata": metadata
                    })

                    total_extracted += 1
                    extracted_on_page += 1

                    if needs_review:

                        review_items.append({
                            "page": page_number,
                            "table_index": table_index,
                            "table_title": table_title,
                            "reason": reasons
                        })

                except Exception as error:

                    review_items.append({
                        "page": page_number,
                        "table_index": table_index,
                        "reason": [
                            f"Extraction error: {str(error)}"
                        ]
                    })

            if (
                len(detected_tables) > 0
                and extracted_on_page == 0
            ):
                review_items.append({
                    "page": page_number,
                    "reason": [
                        "Tables detected but no usable table extracted"
                    ]
                })

            if page_number % 25 == 0 or page_number == len(pdf.pages):
                print(
                    f"Checked table extraction on page "
                    f"{page_number}/{len(pdf.pages)}"
                )

    # Flag pages that look table-like but have no detected tables.
    # This is only a heuristic and requires manual verification.
    for page_info in pages_data:

        page_number = page_info["page"]
        page_text = page_info["text"]

        if not page_text:
            continue

        looks_table_like = bool(
            re.search(r"\bTable\s+\d+", page_text, re.IGNORECASE)
        )

        if (
            looks_table_like
            and page_number not in pages_with_tables
        ):
            review_items.append({
                "page": page_number,
                "reason": [
                    "Possible table content, but no table was detected"
                ]
            })

    print(f"\nTables detected: {total_detected}")
    print(f"Usable tables extracted: {total_extracted}")
    print(f"Table chunks created: {len(table_chunks)}")
    print(f"Review items: {len(review_items)}")

    return table_chunks, review_items, total_detected


# ============================================================
# 10. SAVE MANUAL REVIEW REPORT
# ============================================================

def save_review_report(review_items):

    REVIEW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = REVIEW_DIR / "ingestion_review.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            review_items,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Review report saved: {report_path}")


# ============================================================
# 11. PREPARE ALL DOCUMENTS
# ============================================================

def prepare_documents(text_chunks, table_chunks):

    all_chunks = text_chunks + table_chunks

    documents = [
        chunk["text"]
        for chunk in all_chunks
    ]

    metadatas = [
        chunk["metadata"]
        for chunk in all_chunks
    ]

    ids = [
        f"chunk_{index:07d}"
        for index in range(len(all_chunks))
    ]

    print("\n" + "=" * 60)
    print("STEP 4: DOCUMENT PREPARATION")
    print("=" * 60)

    print(f"Text chunks: {len(text_chunks)}")
    print(f"Table chunks: {len(table_chunks)}")
    print(f"Total documents: {len(documents)}")

    return documents, metadatas, ids


# ============================================================
# 12. CREATE EMBEDDINGS AND STORE IN CHROMA
# ============================================================

def store_in_chroma(documents, metadatas, ids, rebuild=False):

    print("\n" + "=" * 60)
    print("STEP 5: EMBEDDINGS AND CHROMA STORAGE")
    print("=" * 60)

    CHROMA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    if rebuild:

        try:
            client.delete_collection(
                name=COLLECTION_NAME
            )

            print("Existing collection deleted.")

        except Exception:
            print("No existing collection to delete.")

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine"
        }
    )

    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )

    total_documents = len(documents)

    for start in range(0, total_documents, BATCH_SIZE):

        end = min(
            start + BATCH_SIZE,
            total_documents
        )

        batch_documents = documents[start:end]

        batch_metadatas = metadatas[start:end]

        batch_ids = ids[start:end]

        embeddings = embedding_model.encode(
            batch_documents,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True
        )

        collection.upsert(
            ids=batch_ids,
            documents=batch_documents,
            metadatas=batch_metadatas,
            embeddings=embeddings.tolist()
        )

        print(
            f"Stored {end}/{total_documents} documents"
        )

    print("\nChroma storage completed.")

    print(f"Collection: {COLLECTION_NAME}")
    print(f"Collection document count: {collection.count()}")
    print(f"Database location: {CHROMA_DIR}")

    return collection


# ============================================================
# 13. MAIN PIPELINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="HIES PDF ingestion pipeline"
    )

    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete the existing Chroma collection and rebuild it"
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("PAKISTAN HOUSEHOLD INSIGHTS ASSISTANT")
    print("HIES PDF INGESTION PIPELINE")
    print("=" * 60)

    if not PDF_PATH.exists():

        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}\n"
            "Check PDF_PATH in your .env file."
        )

    # Step 1: Extract PDF pages.
    pages_data = extract_pdf_pages()

    # Step 2: Create narrative text chunks.
    text_chunks = create_text_chunks(pages_data)

    # Step 3: Extract and process tables.
    table_chunks, review_items, detected_count = extract_tables(
        pages_data
    )

    # Step 4: Save manual review report.
    save_review_report(review_items)

    # Step 5: Prepare all documents.
    documents, metadatas, ids = prepare_documents(
        text_chunks,
        table_chunks
    )

    if not documents:
        raise RuntimeError(
            "No documents were extracted. Chroma was not updated."
        )

    # Step 6: Generate embeddings and store in Chroma.
    collection = store_in_chroma(
        documents,
        metadatas,
        ids,
        rebuild=args.rebuild
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 60)
    print("INGESTION COMPLETED")
    print("=" * 60)

    print(f"PDF pages processed: {len(pages_data)}")
    print(f"Text chunks: {len(text_chunks)}")
    print(f"Tables detected: {detected_count}")
    print(f"Table chunks: {len(table_chunks)}")
    print(f"Total documents: {len(documents)}")
    print(f"Review items: {len(review_items)}")
    print(f"Chroma documents: {collection.count()}")

    print("\nOutput locations:")
    print(f"Chroma database: {CHROMA_DIR}")
    print(
        f"Review report: "
        f"{REVIEW_DIR / 'ingestion_review.json'}"
    )

    print("\nYour HIES ingestion pipeline has finished.")


if __name__ == "__main__":
    main()
