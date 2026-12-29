import math
import os
import urllib.request
import urllib.parse
import json

from dotenv import load_dotenv
from typing import Annotated

from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage

from langchain_tavily import TavilySearch
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import InjectedState

from database import (
    save_memory,
    search_memory,
    add_task,
    list_tasks,
    complete_task,
)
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
# 2. FREE WEATHER TOOL (OPEN-METEO, NO KEY)
# ==========================================

@tool
def get_weather(city: str) -> str:
    """
    Get current weather and temperature for any city using Open-Meteo (free, no API key).
    """
    try:
        # Step 1: Geocode city name to lat/lon
        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?name="
            + urllib.parse.quote(city)
            + "&count=1&language=en&format=json"
        )
        with urllib.request.urlopen(geo_url, timeout=10) as resp:
            geo_data = json.loads(resp.read().decode())

        results = geo_data.get("results")
        if not results:
            return f"Could not find coordinates for '{city}'."

        place = results[0]
        lat, lon = place["latitude"], place["longitude"]
        resolved_name = f"{place.get('name', city)}, {place.get('country', '')}".strip(", ")

        # Step 2: Fetch current weather
        weather_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m"
        )
        with urllib.request.urlopen(weather_url, timeout=10) as resp:
            w_data = json.loads(resp.read().decode())

        current = w_data.get("current", {})
        return (
            f"Weather in {resolved_name}:\n"
            f"- Temperature: {current.get('temperature_2m')} °C\n"
            f"- Feels like: {current.get('apparent_temperature')} °C\n"
            f"- Humidity: {current.get('relative_humidity_2m')}%\n"
            f"- Wind Speed: {current.get('wind_speed_10m')} km/h"
        )
    except Exception as e:
        return f"Weather lookup failed: {e}"


# ==========================================
# 3. QUERY REWRITING MODEL & FUNCTION
# ==========================================

query_rewriter = ChatGoogleGenerativeAI(
    model=os.getenv("RAG_QUERY_REWRITE_MODEL", "gemini-3.5-flash-lite"),
    temperature=0
)


def rewrite_search_query(query: str, messages: list[AnyMessage]) -> str:
    """
    Convert conversational follow-up questions
    into standalone search queries using conversation history.
    """
    history = []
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

        if isinstance(content, str):
            rewritten_query = content.strip()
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
        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)
    except Exception as e:
        return f"Calculation error: {str(e)}"


# ==========================================
# 5. DOCUMENT SEARCH TOOL WITH QUERY REWRITING
# ==========================================

@tool
def search_uploaded_documents(
    query: str,
    messages: Annotated[list[AnyMessage], InjectedState("messages")],
    config: RunnableConfig
) -> str:
    """
    Search uploaded documents using conversation-aware
    query rewriting and thread-specific retrieval.
    """
    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return "Error: Conversation thread ID is missing."

    rewritten_query = rewrite_search_query(query=query, messages=messages)

    print("\n========== QUERY REWRITING ==========")
    print(f"Original query: {query}")
    print(f"Rewritten query: {rewritten_query}")
    print("=====================================\n")

    return retrieve_from_rag(query=rewritten_query, thread_id=thread_id)


# ==========================================
# 6. LONG-TERM MEMORY TOOLS
# ==========================================

@tool
def remember_this(memory: str, config: RunnableConfig) -> str:
    """
    Save an important user preference or fact into cloud long-term memory.
    Use when the user asks you to remember something.
    """
    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return "Error: Conversation thread ID is missing."
    return save_memory(thread_id=thread_id, memory=memory)


@tool
def recall_memory(query: str, config: RunnableConfig) -> str:
    """
    Recall saved long-term memories about the user or past conversations.
    """
    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return "Error: Conversation thread ID is missing."
    return search_memory(thread_id=thread_id, query=query)


# ==========================================
# 7. PERSONAL TASK MANAGER TOOLS (SUPABASE)
# ==========================================

@tool
def create_task(title: str, due_date: str = "", priority: str = "medium") -> str:
    """
    Create a personal to-do task in the cloud database.
    due_date format: YYYY-MM-DD (optional).
    priority: low, medium, or high.
    """
    return add_task(title=title, due_date=due_date or None, priority=priority)


@tool
def get_tasks(include_completed: bool = False) -> str:
    """
    List the user's saved tasks from the cloud database.
    """
    return list_tasks(include_completed=include_completed)


@tool
def finish_task(task_id: int) -> str:
    """
    Mark a task as completed by its numeric task ID.
    """
    return complete_task(task_id=task_id)


# ==========================================
# 8. REGISTER ALL TOOLS
# ==========================================

tools = [
    calculator,
    search_uploaded_documents,
    remember_this,
    recall_memory,
    create_task,
    get_tasks,
    finish_task,
    get_weather,
    web_search,
]
