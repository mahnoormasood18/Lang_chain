
from langchain_core.tools import tool

from retriever import hybrid_search

from memory import (
    get_connection,
    DEMO_USER_ID,
    list_conversations,
    delete_conversation as delete_saved_conversation,
)


# ============================================================
# REPORT RETRIEVAL HELPERS
# ============================================================

def retrieve_report_documents(query: str):
    """Retrieve relevant report documents using hybrid search."""

    if not query or not query.strip():
        return []

    return hybrid_search(query, k=6)


def format_report_documents(documents):
    """Format retrieved documents for the language model."""

    if not documents:
        return "No relevant information was found in the HIES report."

    results = []

    for index, document in enumerate(documents, start=1):

        metadata = document.metadata or {}

        page = metadata.get("page", "Unknown")
        chapter = metadata.get("chapter", "Unknown")
        chunk_type = metadata.get("chunk_type", "Unknown")
        table_title = metadata.get("table_title")

        source_info = [
            f"PDF Page: {page}",
            f"Chapter: {chapter}",
            f"Content Type: {chunk_type}",
        ]

        if chunk_type == "table" and table_title:
            source_info.append(f"Table Title: {table_title}")

        result = (
            f"RESULT {index}\n"
            f"{' | '.join(source_info)}\n\n"
            f"CONTENT:\n{document.page_content}"
        )

        results.append(result)

    return (
        "HIES REPORT RETRIEVAL RESULTS\n"
        "Use only the following retrieved evidence "
        "when answering report-related questions.\n\n"
        + ("\n\n" + "-" * 60 + "\n\n").join(results)
    )


# ============================================================
# TOOL 1: SEARCH HIES REPORT
# ============================================================

@tool
def search_report(query: str) -> str:
    """
    Search the HIES 2024-25 report for information relevant
    to the user's question.

    Returns relevant passages and tables with PDF page
    numbers, chapters, and table metadata.
    """

    documents = retrieve_report_documents(query)

    return format_report_documents(documents)


# ============================================================
# TOOL 2: SEARCH SAVED CHAT HISTORY
# ============================================================

@tool
def search_chat_history(query: str) -> str:
    """
    Search the current user's saved PostgreSQL conversations.

    Returns matching message snippets with session IDs,
    conversation titles, and message types.
    """

    if not query or not query.strip():
        return "Please provide a valid search query."

    sql = """
        SELECT
            h.session_id::text,
            s.title,
            s.updated_at,
            h.message->>'type' AS message_type,
            h.message->'data'->>'content' AS content

        FROM chat_history AS h

        INNER JOIN chat_sessions AS s
            ON s.session_id = h.session_id

        WHERE s.user_id = %s

          AND to_tsvector(
                'english',
                COALESCE(h.message->'data'->>'content', '')
              )
              @@ plainto_tsquery('english', %s)

        ORDER BY s.updated_at DESC

        LIMIT 5;
    """

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                sql,
                (DEMO_USER_ID, query)
            )

            rows = cursor.fetchall()

    if not rows:
        return (
            "No matching messages were found "
            "in the user's saved conversation history."
        )

    results = []

    for index, row in enumerate(rows, start=1):

        session_id = row[0]
        title = row[1]
        updated_at = row[2]
        message_type = row[3]
        content = row[4] or ""

        snippet = content[:500]

        if len(content) > 500:
            snippet += "..."

        results.append(
            f"MATCH {index}\n"
            f"Session ID: {session_id}\n"
            f"Conversation Title: {title}\n"
            f"Last Updated: {updated_at}\n"
            f"Message Type: {message_type}\n"
            f"Saved Message: {snippet}"
        )

    return (
        "SAVED CONVERSATION SEARCH RESULTS\n\n"
        + "\n\n".join(results)
    )


# ============================================================
# TOOL 3: LIST USER CONVERSATIONS
# ============================================================

@tool
def list_user_conversations() -> str:
    """
    List the current user's saved conversations.

    Returns conversation IDs, titles, dates, and previews.
    """

    conversations = list_conversations()

    if not conversations:
        return "The user has no saved conversations."

    results = []

    for index, conversation in enumerate(
        conversations,
        start=1
    ):

        results.append(
            f"CONVERSATION {index}\n"
            f"Session ID: {conversation['session_id']}\n"
            f"Title: {conversation['title']}\n"
            f"Created At: {conversation['created_at']}\n"
            f"Updated At: {conversation['updated_at']}\n"
            f"Preview: {conversation['preview']}"
        )

    return (
        "USER'S SAVED CONVERSATIONS\n\n"
        + "\n\n".join(results)
    )


# ============================================================
# TOOL 4: DELETE USER CONVERSATION
# ============================================================

@tool
def delete_conversation(
    session_id: str,
    confirmed: bool = False
) -> str:
    """
    Delete a saved conversation and its messages.

    Requires explicit confirmation.
    """

    if not confirmed:
        return (
            "CONFIRMATION REQUIRED. No conversation was deleted. "
            "Ask the user to explicitly confirm deletion of "
            f"conversation {session_id}."
        )

    try:

        deleted = delete_saved_conversation(session_id)

        if deleted:
            return (
                f"Conversation {session_id} and its messages "
                "were successfully deleted."
            )

        return (
            f"Conversation {session_id} was not found "
            "or does not belong to the current user."
        )

    except Exception as error:

        return f"Could not delete conversation: {error}"
