# 🇵🇰 Pakistan Household Insights Assistant

An AI-powered assistant built with **LangChain, Retrieval-Augmented Generation (RAG), Hybrid Search, OpenRouter, ChromaDB, PostgreSQL, and Streamlit** to explore Pakistan's Household Integrated Economic Survey (HIES) 2024-25 report.

The application allows users to ask natural-language questions about Pakistan's household and social indicators, retrieve relevant information from the official report, view supporting evidence, and manage persistent chat conversations.

---

## Project Overview

The Pakistan Household Insights Assistant is designed to make statistical information from Pakistan's HIES 2024-25 report easier to access and understand.

Instead of manually searching through a lengthy PDF document, users can ask questions in natural language and receive answers based on retrieved report content.

The system uses a LangChain-based agent with tool calling to interact with the report knowledge base and saved conversation history.

A hybrid retrieval approach combines semantic search and keyword-based search to improve document retrieval.

## Objectives

- Make Pakistan's HIES 2024-25 statistics easier to explore.
- Implement a Retrieval-Augmented Generation (RAG) pipeline.
- Extract both narrative text and statistical tables from PDF documents.
- Combine dense semantic retrieval with BM25 keyword retrieval.
- Use an LLM with LangChain tool calling.
- Maintain persistent conversation history using PostgreSQL.
- Provide source references and retrieved evidence.
- Build a simple and interactive Streamlit interface.

## Key Features

### 1. PDF Ingestion Pipeline

- Extracts PDF text using PyMuPDF.
- Extracts tables using pdfplumber.
- Cleans and processes extracted table data.
- Splits narrative text into smaller chunks.
- Preserves metadata such as page numbers, chapters, and table information.
- Generates document embeddings using Sentence Transformers.
- Stores documents and embeddings in ChromaDB.
- Generates a JSON report for tables and extraction issues requiring manual review.

### 2. Hybrid Retrieval System

The application combines two retrieval techniques:

| Retrieval Method      | Weight | Purpose                                 |
| --------------------- | -----: | --------------------------------------- |
| Dense Semantic Search |    60% | Finds conceptually relevant information |
| BM25 Keyword Search   |    40% | Finds exact terms and keyword matches   |

**Dense Retrieval:**

- Uses `all-MiniLM-L6-v2` embeddings.
- Uses ChromaDB for vector similarity search.
- Uses cosine similarity.

**BM25 Retrieval:**

- Uses the BM25 ranking algorithm.
- Searches document content using keyword matching.
- Loads existing documents from ChromaDB when the retriever initializes.

**Ensemble Retrieval:**

LangChain's `EnsembleRetriever` combines the two retrieval methods using weighted Reciprocal Rank Fusion.

The final retrieval result contains up to six documents by default.

### 3. LangChain Agent and Tool Calling

The application uses an OpenRouter-hosted language model through LangChain's `ChatOpenAI` integration.

The agent uses a manual tool-calling loop to process tool requests and return results to the model.

The available tools include:

| Tool                      | Function                                         |
| ------------------------- | ------------------------------------------------ |
| `search_report`           | Searches the HIES knowledge base                 |
| `search_chat_history`     | Searches saved PostgreSQL conversations          |
| `list_user_conversations` | Lists previous conversations                     |
| `delete_conversation`     | Provides a confirmation-aware deletion interface |

The agent supports multiple tool-calling iterations, with a maximum of six iterations per request.

The LLM is cached using Python's `lru_cache` to avoid repeatedly initializing the same model and tool-bound model.

### 4. PostgreSQL Conversational Memory

PostgreSQL is used to maintain persistent conversation history.

The system stores:

- Conversation IDs
- User IDs
- Conversation titles
- Creation timestamps
- Last updated timestamps
- Human messages
- Assistant messages

LangChain's `PostgresChatMessageHistory` manages message storage.

The agent retrieves the latest five conversation turns as context when generating a response.

### 5. Conversation Management

Users can:

- Start a new conversation.
- View previous conversations.
- Switch between saved conversations.
- Delete a selected conversation.
- Confirm or cancel deletion.

Deletion is performed through the Streamlit sidebar after explicit user confirmation.

### 6. Evidence and Source References

For report-related questions, the application collects retrieved passages and their metadata.

The interface can display:

- PDF page numbers
- Chapter information
- Content type
- Table titles
- Retrieved document passages

This helps users understand which report content supports the generated answer.

### 7. Streamlit Interface

The application provides:

- Interactive chat interface.
- Conversation sidebar.
- New conversation functionality.
- Conversation history.
- Deletion confirmation.
- Retrieved evidence display.
- Loading indicators while processing questions.

---

## System Architecture

The project has two main workflows.

**1. Offline PDF Ingestion**

The HIES report is processed through text extraction, table extraction, cleaning, chunking, embedding generation, and ChromaDB storage.

**2. Online Question Answering**

Users interact with the Streamlit interface. The LangChain agent communicates with the OpenRouter model and executes the appropriate tools. Report searches use hybrid retrieval, while conversation searches access PostgreSQL.

### Architecture Diagram

![Pakistan Household Insights Assistant Architecture](architecture.png)

---

## Technology Stack

| Category               | Technologies                      |
| ---------------------- | --------------------------------- |
| Programming Language   | Python                            |
| LLM Integration        | OpenRouter                        |
| LLM Framework          | LangChain                         |
| LLM Interface          | ChatOpenAI                        |
| Embedding Model        | Sentence Transformers             |
| Embedding Model Name   | all-MiniLM-L6-v2                  |
| Vector Database        | ChromaDB                          |
| Dense Retrieval        | Chroma Vector Similarity          |
| Keyword Retrieval      | BM25                              |
| Hybrid Retrieval       | EnsembleRetriever                 |
| PDF Text Extraction    | PyMuPDF                           |
| PDF Table Extraction   | pdfplumber                        |
| Database               | PostgreSQL                        |
| Chat History           | LangChain PostgreSQL Chat History |
| Database Driver        | psycopg                           |
| Frontend               | Streamlit                         |
| Environment Management | python-dotenv                     |
| Testing                | pytest                            |

---

## Project Structure

```text
Pakistan_Household_Insights_Assistant/
│
├── data/
│   ├── raw/
│   │   └── HIES_Report_2024-25.pdf
│   │
│   └── processed/
│       └── ingestion_review.json
│
├── chroma_db/
│
├── test/
│
├── agent.py
├── app.py
├── ingest.py
├── memory.py
├── retriever.py
├── tools.py
│
├── requirements.txt
├── .env
├── .gitignore
│
├── architecture.png
│
└── README.md
```

### Main Python Files

| File           | Description                                                                                                |
| -------------- | ---------------------------------------------------------------------------------------------------------- |
| `ingest.py`    | Extracts PDF text and tables, processes documents, generates embeddings, and stores them in ChromaDB.      |
| `retriever.py` | Initializes dense and BM25 retrievers and combines them into a hybrid retriever.                           |
| `tools.py`     | Implements report search, chat history search, conversation listing, and deletion tools.                   |
| `memory.py`    | Manages PostgreSQL connections, conversation creation, message storage, retrieval, and deletion.           |
| `agent.py`     | Initializes the OpenRouter model, registers tools, manages the tool-calling loop, and generates responses. |
| `app.py`       | Implements the Streamlit interface and connects the user to the agent.                                     |

---

## Installation and Setup

### Prerequisites

Before starting, ensure you have:

- Python 3.11 or a compatible supported Python version.
- PostgreSQL installed and running.
- An OpenRouter API key.
- Git installed.
- Access to the HIES 2024-25 PDF report.

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd Pakistan_Household_Insights_Assistant
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root.

Add the following configuration:

```env
# OpenRouter Configuration
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_MODEL=your_openrouter_model_id

# ChromaDB Configuration
CHROMA_DIR=chroma_db
CHROMA_COLLECTION=knowledge_chunks

# Embedding Configuration
EMBEDDING_MODEL=all-MiniLM-L6-v2

# PDF Configuration
PDF_PATH=data/raw/HIES_Report_2024-25-Social-indicators-Reportupdated.pdf

# PostgreSQL Configuration
PGHOST=localhost
PGPORT=5432
PGDATABASE=household_insights
PGUSER=postgres
PGPASSWORD=your_postgresql_password
```

### Step 5: Configure PostgreSQL

Create a PostgreSQL database named:

```sql
CREATE DATABASE household_insights;
```

The application initializes the required conversation tables through `memory.py`.

Make sure PostgreSQL is running and the configured credentials have permission to access the database.

### Step 6: Add the HIES PDF

Place the HIES 2024-25 PDF inside:

```text
data/raw/
```

Make sure the filename matches the `PDF_PATH` value in your `.env` file.

The PDF is not included in the GitHub repository by default.

---

## Running the Application

### Step 1: Run the PDF Ingestion Pipeline

To extract, process, embed, and store the HIES report:

```bash
python ingest.py
```

To rebuild the existing ChromaDB collection:

```bash
python ingest.py --rebuild
```

The ingestion pipeline performs:

1. PDF text extraction.
2. Narrative text chunking.
3. Statistical table extraction.
4. Table cleaning and processing.
5. Table quality checks.
6. Ingestion review report generation.
7. Embedding generation.
8. ChromaDB storage.

The processed data is stored in the persistent ChromaDB directory.

### Step 2: Start the Streamlit Application

Run:

```bash
streamlit run app.py
```

The application will open in your browser.

You can now ask questions about Pakistan's HIES 2024-25 report.

---

## Example Questions

Try asking the following questions:

**Education and Literacy**

- What is the literacy rate in rural Punjab?
- Compare literacy rates between urban and rural areas.
- What are the education indicators reported in HIES 2024-25?

**Household Indicators**

- What household indicators are covered in the report?
- What information is available about household living conditions?

**Report Exploration**

- Summarize the major social indicators.
- Find information about a particular statistical table.
- What does the report say about regional differences?

**Conversation Memory**

- What did I ask you in my previous conversation?
- Search my saved conversations for literacy-related discussions.
- Show my previous conversations.

Answers to report-related questions depend on the evidence successfully retrieved from the report.

---

## How Hybrid Retrieval Works

The hybrid retriever combines two complementary retrieval approaches.

**Dense Semantic Retrieval (60%)**

Converts documents and queries into vector representations using `all-MiniLM-L6-v2`. ChromaDB retrieves semantically similar documents using cosine similarity.

**BM25 Keyword Retrieval (40%)**

Uses keyword matching and BM25 ranking to identify documents containing relevant terms.

**Ensemble Retrieval**

Both retrievers are combined using LangChain's `EnsembleRetriever`.

The ensemble uses weighted Reciprocal Rank Fusion to combine the ranked results.

This helps the system retrieve both conceptually relevant passages and documents containing specific keywords, names, indicators, or statistical terminology.

---

## Security and Configuration

The project uses environment variables to store sensitive configuration.

The following items should not be committed to GitHub:

- `.env`
- API keys
- Database passwords
- ChromaDB persistent database files
- Original private or large source documents
- Python virtual environment

The `.gitignore` file excludes sensitive and generated project data.

---

## Testing

The project includes a `test/` directory for checking important application components.

Run the test suite using:

```bash
pytest
```

Tests should be run after the environment and database have been configured.

---

## Current Implementation Details

- The OpenRouter model is initialized using `ChatOpenAI`.
- The LLM and tool-bound LLM use `lru_cache`.
- The agent uses a manual tool-calling loop.
- The maximum number of tool-calling iterations is six.
- The default retrieval count is six documents.
- The hybrid retriever uses 60% dense retrieval and 40% BM25.
- BM25 documents are loaded from ChromaDB during retriever initialization.
- Conversation history is persisted in PostgreSQL.
- The latest five conversation turns are supplied as context.
- Report evidence is collected during the current agent turn and displayed in Streamlit.
- Conversation deletion requires explicit confirmation through the application interface.

---

## Author

**Mahnoor**

BS Computer Science

Pakistan Household Insights Assistant

---

## Data Source

Household Integrated Economic Survey (HIES) 2024-25 – Provincial Social Report.

**Source:** Pakistan Bureau of Statistics, Government of Pakistan.

The assistant is designed to retrieve information from the supplied report. Users should consult the original report for official statistics and detailed context.

---

## Acknowledgements

Built using the Python, LangChain, OpenRouter, ChromaDB, PostgreSQL, Sentence Transformers, and Streamlit ecosystems.
