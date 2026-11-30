
import streamlit as st

from memory import (
    create_conversation,
    list_conversations,
    load_messages,
    delete_conversation,
)

from agent import run_agent_turn


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Pakistan Household Insights Assistant",
    page_icon="📊",
    layout="wide",
)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def get_welcome_message():

    return [
        {
            "role": "assistant",
            "content": (
                "Hello! I am your Pakistan Household "
                "Insights Assistant.\n\n"
                "Ask me anything about Pakistan's "
                "HIES 2024-25 report."
            ),
            "evidence": [],
        }
    ]


def load_chat_messages(session_id):

    saved_messages = load_messages(session_id)

    messages = []

    for message in saved_messages:

        if message.type == "human":
            role = "user"

        elif message.type == "ai":
            role = "assistant"

        else:
            continue

        messages.append({
            "role": role,
            "content": message.content,
            "evidence": [],
        })

    if not messages:
        return get_welcome_message()

    return messages


def render_evidence(evidence):

    if not evidence:
        return

    # Collect unique PDF pages
    pages = []

    for item in evidence:

        page = item.get("page", "Unknown")

        if page != "Unknown" and page not in pages:
            pages.append(page)

    # Collect unique chapter names
    chapters = []

    for item in evidence:

        chapter = item.get("chapter", "Unknown")

        if (
            chapter
            and chapter != "Unknown"
            and chapter not in chapters
        ):
            chapters.append(chapter)

    # Display source citations
    if pages:

        page_text = ", ".join(
            f"p. {page}" for page in pages
        )

        st.caption(f"Sources: HIES 2024-25 PDF — {page_text}")

    if chapters:

        st.caption(
            "Chapters: " + ", ".join(chapters)
        )

    # Display retrieved passages
    with st.expander(
        f"📚 Retrieved Evidence ({len(evidence)} passages)"
    ):

        for index, item in enumerate(evidence, start=1):

            st.markdown(f"**Passage {index}**")

            st.caption(
                f"PDF Page: {item.get('page', 'Unknown')} | "
                f"Chapter: {item.get('chapter', 'Unknown')} | "
                f"Type: {item.get('chunk_type', 'Unknown')}"
            )

            if item.get("table_title"):
                st.caption(
                    f"Table: {item['table_title']}"
                )

            st.write(item.get("content", ""))

            if index < len(evidence):
                st.divider()


def render_chat_message(message):

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Evidence and citations appear below assistant replies
        if message["role"] == "assistant":

            render_evidence(
                message.get("evidence", [])
            )


# ============================================================
# 3. SESSION INITIALIZATION
# ============================================================

if "session_id" not in st.session_state:

    st.session_state.session_id = create_conversation()


if "messages" not in st.session_state:

    st.session_state.messages = get_welcome_message()


if "confirm_delete" not in st.session_state:

    st.session_state.confirm_delete = False


# ============================================================
# 4. APPLICATION HEADER
# ============================================================

st.title("📊 Pakistan Household Insights Assistant")

st.markdown(
    """
    Your AI assistant for exploring Pakistan's
    **Household Integrated Economic Survey (HIES) 2024-25**.

    Ask questions about household income, expenditure,
    education, literacy, health, and social indicators.
    """
)

st.divider()


# ============================================================
# 5. SIDEBAR: CONVERSATION MANAGEMENT
# ============================================================

with st.sidebar:

    st.title("💬 Conversations")

    # --------------------------------------------------------
    # NEW CHAT
    # --------------------------------------------------------

    if st.button(
        "➕ New Chat",
        use_container_width=True
    ):

        new_session_id = create_conversation()

        st.session_state.session_id = new_session_id
        st.session_state.messages = get_welcome_message()
        st.session_state.confirm_delete = False

        st.rerun()

    st.divider()

    st.subheader("Previous Conversations")

    # Retrieve conversations from PostgreSQL
    conversations = list_conversations()

    if conversations:

        for conversation in conversations:

            session_id = conversation["session_id"]

            title = (
                conversation["title"]
                or "New conversation"
            )

            is_active = (
                session_id == st.session_state.session_id
            )

            if is_active:
                button_label = f"📍 {title}"
            else:
                button_label = f"💬 {title}"

            if st.button(
                button_label,
                key=f"conversation_{session_id}",
                use_container_width=True,
            ):

                st.session_state.session_id = session_id

                st.session_state.messages = load_chat_messages(
                    session_id
                )

                st.session_state.confirm_delete = False

                st.rerun()

    else:

        st.caption("No previous conversations found.")

    st.divider()

    # --------------------------------------------------------
    # DELETE CONVERSATION
    # --------------------------------------------------------

    st.subheader("Manage Conversation")

    active_conversation_exists = any(
        conversation["session_id"]
        == st.session_state.session_id
        for conversation in conversations
    )

    if st.button(
        "🗑️ Delete Selected Conversation",
        use_container_width=True,
        disabled=not active_conversation_exists,
    ):

        st.session_state.confirm_delete = True

        st.rerun()

    # Explicit confirmation
    if st.session_state.confirm_delete:

        st.warning(
            "Are you sure you want to permanently delete "
            "this conversation and all its saved messages?"
        )

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "Yes, Delete",
                type="primary",
                use_container_width=True,
            ):

                selected_session_id = (
                    st.session_state.session_id
                )

                deleted = delete_conversation(
                    selected_session_id
                )

                if deleted:

                    
                    

                    st.session_state.confirm_delete = False

                    st.success(
                        "Conversation deleted successfully."
                    )

                else:

                    st.session_state.confirm_delete = False

                    st.error(
                        "Conversation could not be deleted."
                    )

                st.rerun()

        with col2:

            if st.button(
                "Cancel",
                use_container_width=True,
            ):

                st.session_state.confirm_delete = False

                st.rerun()

    st.divider()

    st.caption("Active Session ID")

    st.code(
        st.session_state.session_id,
        language=None,
    )


# ============================================================
# 6. CHAT MESSAGE FEED
# ============================================================

st.subheader("Chat")

for message in st.session_state.messages:

    render_chat_message(message)


# ============================================================
# 7. CHAT INPUT AND AGENT CONNECTION
# ============================================================

user_prompt = st.chat_input(
    "Ask a question about the HIES 2024-25 report..."
)

if user_prompt:

    # Add and display user message
    user_message = {
        "role": "user",
        "content": user_prompt,
        "evidence": [],
    }

    st.session_state.messages.append(user_message)

    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Run the agent
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching the report and preparing your answer..."
        ):

            try:

                result = run_agent_turn(
                    st.session_state.session_id,
                    user_prompt,
                )

                assistant_answer = result["answer"]

                retrieved_evidence = result["evidence"]

            except Exception as error:

                assistant_answer = (
                    "Sorry, an error occurred while processing "
                    "your question. Please try again.\n\n"
                    f"Error: {error}"
                )

                retrieved_evidence = []

        # Display final answer
        st.markdown(assistant_answer)

        # Display citations and retrieved passages
        render_evidence(retrieved_evidence)

    # Save the response in Streamlit session state
    # PostgreSQL saving is already handled by agent.py
    st.session_state.messages.append({
        "role": "assistant",
        "content": assistant_answer,
        "evidence": retrieved_evidence,
    })
