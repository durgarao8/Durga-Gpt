import os
from pathlib import Path

from dotenv import load_dotenv
import certifi

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from tools import tools

Path("data").mkdir(exist_ok=True)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
ALLOWED_MODELS = {
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
}

SYSTEM_PROMPT = """You are Durga GPT, a helpful personal AI assistant with cloud storage, task management, long-term memory, web search, and document Q&A capabilities.

## PERSONAL ASSISTANT BEHAVIOR
1. When the user asks to create, view, or complete a to-do item, reminder, or task, use the task tools (`create_task`, `get_tasks`, `finish_task`).
2. When the user shares an important personal preference, goal, or fact to remember, use `remember_this`. Use `recall_memory` when past context would help answer a question.
3. When answering questions about uploaded documents, use `search_uploaded_documents`, prioritize the retrieved context, and do not invent unsupported information.
4. For current news, weather, or up-to-date facts, use `web_search`.

## RESPONSE FORMATTING
- Start with a brief 1–2 sentence overview.
- Use short, clean Markdown headings (`### Topic Name`) so the frontend renders them as neat bold titles.
- Never output giant `#` or `##` headings, and avoid dense nested bullet lists.
- Use concise bullet points with bold labels only for short key terms.
- Add a blank line between sections so every reply is easy to scan.
- Match the length to the question: short for quick questions, detailed only when asked.

"""


def normalize_model_name(model_name: str | None) -> str:
    """
    Validate selected model from frontend.
    If model is missing or not allowed, fallback to DEFAULT_MODEL.
    """
    if not model_name:
        return DEFAULT_MODEL

    model_name = model_name.strip()

    if model_name not in ALLOWED_MODELS:
        return DEFAULT_MODEL

    return model_name


def create_checkpointer():
    """
    Use Supabase Postgres checkpointer when DATABASE_URL is a postgres URL.
    Otherwise fallback to local SQLite.
    """
    database_url = os.getenv("DATABASE_URL", "").strip()

    if database_url.startswith(("postgres://", "postgresql://")):
        from psycopg import Connection
        from langgraph.checkpoint.postgres import PostgresSaver

        conn = Connection.connect(database_url, autocommit=True)
        checkpointer = PostgresSaver(conn)
        checkpointer.setup()  # Creates checkpoint tables in Supabase on first run
        return checkpointer

    import sqlite3
    from langgraph.checkpoint.sqlite import SqliteSaver

    conn = sqlite3.connect(
        "data/langgraph_checkpoints.sqlite",
        check_same_thread=False
    )
    return SqliteSaver(conn)


_CHECKPOINTER = create_checkpointer()


def build_agent(model_name: str):
    """
    Build one LangGraph agent for a selected Gemini model.
    """
    selected_model = normalize_model_name(model_name)

    llm = ChatGoogleGenerativeAI(
        model=selected_model,
        temperature=0.3,
        streaming=True
    )

    llm_with_tools = llm.bind_tools(tools)

    def chatbot_node(state: MessagesState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    workflow = StateGraph(MessagesState)
    workflow.add_node("chatbot", chatbot_node)
    workflow.add_node("tools", tool_node)

    workflow.add_edge(START, "chatbot")
    workflow.add_conditional_edges("chatbot", tools_condition)
    workflow.add_edge("tools", "chatbot")

    return workflow.compile(checkpointer=_CHECKPOINTER)


_AGENT_CACHE = {}


def get_agent(model_name: str | None = None):
    """
    Return cached LangGraph agent for selected model.
    If not created yet, create it once and reuse it.
    """
    selected_model = normalize_model_name(model_name)

    if selected_model not in _AGENT_CACHE:
        _AGENT_CACHE[selected_model] = build_agent(selected_model)

    return _AGENT_CACHE[selected_model]
