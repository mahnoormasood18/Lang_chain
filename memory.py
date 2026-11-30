
import os
import uuid

import psycopg
from dotenv import load_dotenv
from langchain_postgres import PostgresChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage

from pathlib import Path


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

DEMO_USER_ID = "demo_user_001"

CHAT_SESSIONS_TABLE = "chat_sessions"
CHAT_HISTORY_TABLE = "chat_history"


# --------------------------------------------------
# 2. DATABASE CONNECTION
# --------------------------------------------------

def get_connection():

    database_url = os.getenv("DATABASE_URL")

    if database_url:
        return psycopg.connect(database_url)

    return psycopg.connect(
        host=os.getenv("PGHOST", "localhost"),
        port=os.getenv("PGPORT", "5432"),
        dbname=os.getenv("PGDATABASE", "household_insights"),
        user=os.getenv("PGUSER", "postgres"),
        password=os.getenv("PGPASSWORD")
    )


# --------------------------------------------------
# 3. INITIALIZE CHAT TABLES
# --------------------------------------------------

def initialize_chat_storage():

    with get_connection() as connection:

        # Conversation/session information
        with connection.cursor() as cursor:

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id UUID PRIMARY KEY,
                    user_id VARCHAR(100) NOT NULL,
                    title TEXT DEFAULT 'New conversation',
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    updated_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_chat_sessions_user_id
                ON chat_sessions(user_id);
            """)

        # LangChain manages the actual message table
        PostgresChatMessageHistory.create_tables(
            connection,
            CHAT_HISTORY_TABLE
        )

    print("[OK] Chat storage initialized.")


# --------------------------------------------------
# 4. CREATE A NEW CONVERSATION
# --------------------------------------------------

def create_conversation(title="New conversation"):

    session_id = str(uuid.uuid4())

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                """
                INSERT INTO chat_sessions
                    (session_id, user_id, title)
                VALUES (%s, %s, %s);
                """,
                (session_id, DEMO_USER_ID, title)
            )

    print("[OK] Conversation created:", session_id)

    return session_id


# --------------------------------------------------
# 5. GET CHAT HISTORY OBJECT
# --------------------------------------------------

def get_chat_history(session_id, connection):

    return PostgresChatMessageHistory(
        CHAT_HISTORY_TABLE,
        session_id,
        sync_connection=connection
    )


# --------------------------------------------------
# 6. READ CONVERSATION MESSAGES
# --------------------------------------------------

def load_messages(session_id):

    with get_connection() as connection:

        history = get_chat_history(session_id, connection)

        return history.messages


# --------------------------------------------------
# 7. APPEND HUMAN AND AI MESSAGES
# --------------------------------------------------

def save_messages(session_id, human_text, ai_text):

    with get_connection() as connection:

        history = get_chat_history(session_id, connection)

        history.add_messages([
            HumanMessage(content=human_text),
            AIMessage(content=ai_text)
        ])

        with connection.cursor() as cursor:

            cursor.execute(
                """
                UPDATE chat_sessions
                SET updated_at = NOW(),
                    title = CASE
                        WHEN title = 'New conversation'
                        THEN LEFT(%s, 60)
                        ELSE title
                    END
                WHERE session_id = %s
                  AND user_id = %s;
                """,
                (human_text, session_id, DEMO_USER_ID)
            )

    print("[OK] Messages saved.")



# --------------------------------------------------
# 8. LIST USER CONVERSATIONS
# --------------------------------------------------

def list_conversations():

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT
                    s.session_id,
                    s.title,
                    s.created_at,
                    s.updated_at,
                    latest.preview

                FROM chat_sessions AS s

                LEFT JOIN LATERAL (
                    SELECT
                        message->'data'->>'content' AS preview
                    FROM chat_history
                    WHERE session_id = s.session_id
                    ORDER BY id DESC
                    LIMIT 1
                ) AS latest ON TRUE

                WHERE s.user_id = %s

                ORDER BY s.updated_at DESC;
            """, (DEMO_USER_ID,))

            rows = cursor.fetchall()

    conversations = []

    for row in rows:

        conversations.append({
            "session_id": str(row[0]),
            "title": row[1],
            "created_at": row[2],
            "updated_at": row[3],
            "preview": (
                str(row[4])[:150] if row[4] else "No messages yet"
            )
        })

    return conversations


# --------------------------------------------------
# 9. DELETE A CONVERSATION
# --------------------------------------------------

def delete_conversation(session_id):

    with get_connection() as connection:

        with connection.cursor() as cursor:

            # Verify that this conversation belongs to the demo user
            cursor.execute("""
                SELECT session_id
                FROM chat_sessions
                WHERE session_id = %s::uuid
                  AND user_id = %s;
            """, (session_id, DEMO_USER_ID))

            conversation = cursor.fetchone()

            if conversation is None:
                print("[INFO] Conversation not found.")
                return False

            # Delete associated messages first
            cursor.execute("""
                DELETE FROM chat_history
                WHERE session_id = %s::uuid;
            """, (session_id,))

            # Delete conversation metadata
            cursor.execute("""
                DELETE FROM chat_sessions
                WHERE session_id = %s::uuid
                  AND user_id = %s;
            """, (session_id, DEMO_USER_ID))

    print("[OK] Conversation deleted:", session_id)

    return True


# --------------------------------------------------
# 10. HISTORY WINDOW
# --------------------------------------------------

def get_history_window(session_id, max_turns=5):

    if max_turns < 1:
        raise ValueError("max_turns must be at least 1")

    # Retrieve complete history from PostgreSQL
    full_history = load_messages(session_id)

    # One turn normally consists of:
    # HumanMessage + AIMessage

    max_messages = max_turns * 2

    # Only return the most recent messages.
    # The original PostgreSQL history remains unchanged.
    recent_history = full_history[-max_messages:]

    return recent_history
