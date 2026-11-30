
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from functools import lru_cache
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)

from memory import (
    create_conversation,
    save_messages,
    get_history_window,
)

from tools import (
    search_report,
    search_chat_history,
    list_user_conversations,
    delete_conversation,
    retrieve_report_documents,
    format_report_documents,
)


# --------------------------------------------------
# 1. ENVIRONMENT CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

load_dotenv(
    PROJECT_DIR / ".env",
    override=True
)



# --------------------------------------------------
# 2. INITIALIZE OPENROUTER MODEL WITH LRU CACHE
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_llm():

    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
    )


# --------------------------------------------------
# 3. REGISTER TOOLS
# --------------------------------------------------

tools = [
    search_report,
    search_chat_history,
    list_user_conversations,
    delete_conversation,
]


tool_map = {
    tool.name: tool
    for tool in tools
}


@lru_cache(maxsize=1)
def get_llm_with_tools():

    return get_llm().bind_tools(tools)


llm_with_tools = get_llm_with_tools()


# --------------------------------------------------
# 4. SYSTEM PROMPT
# --------------------------------------------------

SYSTEM_PROMPT = """
You are the Pakistan Household Insights Assistant.

You answer questions using two separate sources:

1. The HIES 2024-25 report stored in the knowledge base.
2. The current user's saved PostgreSQL chat history.

TOOL USAGE RULES:

- For report statistics, indicators, findings, or report
  information, use search_report.
- For previous discussions, use search_chat_history.
- To list saved conversations, use list_user_conversations.
- For deletion requests, use delete_conversation only to
  identify the requested conversation and request confirmation.
- Never claim a tool was executed unless it was actually executed.

REPORT GROUNDING RULES:

- Base report answers only on retrieved report passages.
- Include PDF page numbers and chapter information when available.
- Never invent statistics, page numbers, or report findings.
- If retrieved evidence does not answer the question, say so.
- Clearly distinguish population groups and indicators.
- Do not confuse overall literacy for people aged 10 and above
  with adult literacy for people aged 15 and above.
- Explain findings in simple language.

CHAT HISTORY RULES:

- Answer previous-discussion questions only from retrieved
  saved messages.
- Include conversation information when available.
- If information is not found, say so.

DELETION RULES:

- Deletion requires explicit user confirmation.
- Never claim deletion occurred unless the application
  actually performed it.
- Do not treat a tool argument as user approval.
- In the Streamlit application, direct the user to the
  sidebar deletion control.
"""


# --------------------------------------------------
# 5. AGENT TURN
# --------------------------------------------------

def run_agent_turn(session_id, user_text):

    # Retrieve recent conversation history
    history = get_history_window(
        session_id,
        max_turns=5
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *history,
        HumanMessage(content=user_text),
    ]

    # Evidence collected during this turn only
    evidence = []

    max_iterations = 6

    for iteration in range(max_iterations):

        ai_msg = llm_with_tools.invoke(messages)

        # --------------------------------------------------
        # FINAL ANSWER
        # --------------------------------------------------

        if not ai_msg.tool_calls:

            final_answer = ai_msg.content

            if isinstance(final_answer, list):
                final_answer = str(final_answer)

            final_answer = str(final_answer)

            # Save user question and assistant response
            save_messages(
                session_id,
                user_text,
                final_answer
            )

            return {
                "answer": final_answer,
                "evidence": evidence,
            }

        # Add assistant tool request
        messages.append(ai_msg)

        # --------------------------------------------------
        # EXECUTE REQUESTED TOOLS
        # --------------------------------------------------

        for tool_call in ai_msg.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            print(f"\n[TOOL REQUESTED] {tool_name}")
            print(f"[ARGUMENTS] {tool_args}")

            if tool_name not in tool_map:

                result = f"Error: Unknown tool '{tool_name}'."

            # --------------------------------------------------
            # REPORT SEARCH WITH EVIDENCE CAPTURE
            # --------------------------------------------------

            elif tool_name == "search_report":

                query = tool_args.get("query", "")

                documents = retrieve_report_documents(query)

                # Save structured evidence for Streamlit
                for document in documents:

                    metadata = document.metadata or {}

                    evidence.append({
                        "page": metadata.get("page", "Unknown"),
                        "chapter": metadata.get("chapter", "Unknown"),
                        "chunk_type": metadata.get(
                            "chunk_type",
                            "Unknown"
                        ),
                        "table_title": metadata.get("table_title"),
                        "content": document.page_content,
                    })

                # Give the same retrieved documents to the model
                result = format_report_documents(documents)

            # --------------------------------------------------
            # DELETION SAFETY
            # --------------------------------------------------

            elif tool_name == "delete_conversation":

                # Streamlit must handle deletion through its
                # explicit sidebar confirmation controls.
                result = (
                    "No conversation was deleted. "
                    "Please use the Delete Selected Conversation "
                    "control in the Streamlit sidebar to delete "
                    "a conversation after confirmation."
                )

            # --------------------------------------------------
            # OTHER TOOLS
            # --------------------------------------------------

            else:

                result = tool_map[tool_name].invoke(tool_args)

            print("[TOOL RESULT]")
            print(result)

            # Return result to the model
            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call_id,
                )
            )

    # Maximum iterations reached
    error_answer = (
        "I could not complete the request within the allowed "
        "number of tool-calling steps. Please try again."
    )

    save_messages(
        session_id,
        user_text,
        error_answer
    )

    return {
        "answer": error_answer,
        "evidence": evidence,
    }


# --------------------------------------------------
# 6. INTERACTIVE CLI
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)
    print("PAKISTAN HOUSEHOLD INSIGHTS ASSISTANT")
    print("=" * 60)

    session_id = create_conversation()

    print("\nNew conversation started.")
    print("Session ID:", session_id)
    print("\nType 'exit' to end the conversation.")

    while True:

        user_text = input("\nYou: ").strip()

        if user_text.lower() == "exit":
            print("\nConversation ended.")
            break

        if not user_text:
            continue

        try:

            result = run_agent_turn(
                session_id,
                user_text
            )

            print("\nAssistant:", result["answer"])

            if result["evidence"]:

                print("\nRetrieved evidence:")

                for item in result["evidence"]:

                    print(
                        f"PDF Page: {item['page']} | "
                        f"Chapter: {item['chapter']}"
                    )

        except Exception as error:

            print("\n[ERROR]", error)


if __name__ == "__main__":
    main()
