import math
import os

from dotenv import load_dotenv
from typing import Annotated

from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage

from langchain_tavily import TavilySearch
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import InjectedState

from database import save_memory, search_memory
from rag import retrieve_from_rag


load_dotenv()


# ==========================================
# 1. WEB SEARCH TOOL
# ==========================================

web_search = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="advanced"
)


# ==========================================
# 2. QUERY REWRITING MODEL
# ==========================================

query_rewriter = ChatGoogleGenerativeAI(
    model=os.getenv(
        "RAG_QUERY_REWRITE_MODEL",
        "gemini-3.5-flash-lite"
    ),
    temperature=0
)


# ==========================================
# 3. QUERY REWRITING FUNCTION
# ==========================================

def rewrite_search_query(
    query: str,
    messages: list[AnyMessage]
) -> str:
    """
    Convert conversational follow-up questions
    into standalone search queries using conversation history.
    """

    history = []

    # Get recent conversation context
    for message in messages[-8:]:

        if isinstance(message, HumanMessage):
            history.append(f"User: {message.content}")

        elif isinstance(message, AIMessage) and not message.tool_calls:
            history.append(f"Assistant: {message.content}")

    conversation = "\n".join(history)

    prompt = f"""
You are an expert query rewriting assistant for a RAG system.

Convert the current question into a standalone search query.

Rules:
1. Use conversation history to resolve references like it, they, this, that, and those.
2. Preserve the original meaning.
3. Do not answer the question.
4. Do not invent information.
5. If the question is already clear, keep it unchanged.
6. Return only the rewritten query.
7. Do not include explanations or quotation marks.

Conversation history:
{conversation}

Current question:
{query}

Standalone search query:
"""

    try:

        response = query_rewriter.invoke(prompt)

        content = response.content

        # Handle Gemini response as a string
        if isinstance(content, str):

            rewritten_query = content.strip()

        # Handle Gemini response as a list
        elif isinstance(content, list):

            text_parts = []

            for item in content:

                if isinstance(item, dict):
                    text_parts.append(item.get("text", ""))

                elif isinstance(item, str):
                    text_parts.append(item)

            rewritten_query = " ".join(text_parts).strip()

        else:

            rewritten_query = str(content).strip()

        if rewritten_query:

            return rewritten_query

    except Exception as e:

        print(f"Query rewriting failed: {e}")

    # Fallback to original query
    return query


# ==========================================
# 4. CALCULATOR TOOL
# ==========================================

@tool
def calculator(expression: str) -> str:
    """
    Useful for simple math calculations.
    Input should be a valid math expression.
    Example: 2 + 2, math.sqrt(16), 10 * 5
    """

    try:

        allowed = {
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum
        }

        result = eval(
            expression,
            {"__builtins__": {}},
            allowed
        )

        return str(result)

    except Exception as e:

        return f"Calculation error: {str(e)}"


# ==========================================
# 5. DOCUMENT SEARCH TOOL WITH QUERY REWRITING
# ==========================================

@tool
def search_uploaded_documents(
    query: str,
    messages: Annotated[
        list[AnyMessage],
        InjectedState("messages")
    ],
    config: RunnableConfig
) -> str:
    """
    Search uploaded documents using conversation-aware
    query rewriting and thread-specific retrieval.
    """

    thread_id = config.get(
        "configurable", {}
    ).get("thread_id")

    if not thread_id:

        return "Error: Conversation thread ID is missing."

    # Step 1: Rewrite query using conversation history
    rewritten_query = rewrite_search_query(
        query=query,
        messages=messages
    )

    print("\n========== QUERY REWRITING ==========")
    print(f"Original query: {query}")
    print(f"Rewritten query: {rewritten_query}")
    print("=====================================\n")

    # Step 2: Retrieve documents using rewritten query
    return retrieve_from_rag(
        query=rewritten_query,
        thread_id=thread_id
    )


# ==========================================
# 6. SAVE LONG-TERM MEMORY TOOL
# ==========================================

@tool
def remember_this(
    memory: str,
    config: RunnableConfig
) -> str:
    """
    Save an important user preference or fact
    into long-term memory.
    Use when the user asks you to remember something.
    """

    thread_id = config.get(
        "configurable", {}
    ).get("thread_id")

    if not thread_id:

        return "Error: Conversation thread ID is missing."

    return save_memory(
        thread_id=thread_id,
        memory=memory
    )


# ==========================================
# 7. RECALL LONG-TERM MEMORY TOOL
# ==========================================

@tool
def recall_memory(
    query: str,
    config: RunnableConfig
) -> str:
    """
    Recall saved long-term memories about
    the user or this conversation.
    """

    thread_id = config.get(
        "configurable", {}
    ).get("thread_id")

    if not thread_id:

        return "Error: Conversation thread ID is missing."

    return search_memory(
        thread_id=thread_id,
        query=query
    )


# ==========================================
# 8. REGISTER ALL TOOLS
# ==========================================

tools = [
    calculator,
    search_uploaded_documents,
    remember_this,
    recall_memory,
    web_search
]