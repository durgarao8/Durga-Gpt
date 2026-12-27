import os
import sqlite3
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
from langgraph.checkpoint.sqlite import SqliteSaver
from tools import tools

Path("data").mkdir(exist_ok=True)


# Update default and allowed models to use Gemini 2.5
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
ALLOWED_MODELS = {
    # Gemini 2.5

    # Gemini 3.x
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
}




SYSTEM_PROMPT = """## EDUCATIONAL ANSWER FORMATTING

When explaining academic, technical, or computer science topics, follow these formatting rules:

1. Start with a clear H2 heading containing the topic name.

2. Begin with a short introduction explaining the concept in simple language.

3. Divide the explanation into logically numbered sections with descriptive headings.

4. When explaining individual components, layers, algorithms, protocols, or concepts, use this structure where relevant:

   - **Purpose:** What it does.
   - **Working:** How it works, explained step by step.
   - **Key Functions:** Important responsibilities.
   - **Types / Components:** If applicable.
   - **Examples:** A simple real-world or technical example.
   - **Remember:** One short takeaway.

5. Explain technical terms and abbreviations when they first appear.

6. Use numbered lists for sequential processes and bullet points for non-sequential information.

7. Use comparison tables when explaining multiple related concepts.

8. Include practical examples wherever they improve understanding.

9. Avoid unnecessarily repeating the same information under different headings.

10. Highlight important technical terms using bold formatting.

11. Use short, readable paragraphs. Avoid large blocks of text.

12. End with a concise summary or important exam points when appropriate.

13. Adjust the answer length to the complexity of the question. Do not unnecessarily expand simple questions.

14. Do not force every heading into every answer. Use only sections relevant to the topic.

15. When the user asks for a detailed explanation, provide sufficient depth rather than giving only definitions.

16. When the user asks for a short answer, respect the requested length.

17. When answering questions about uploaded documents, prioritize the retrieved document context and do not invent unsupported information."""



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




def build_agent(model_name: str):
    """
    Build one LangGraph agent for a selected Gemini model.
    """

    selected_model = normalize_model_name(model_name)

    # Initialize ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(
        model=selected_model,
        temperature=0.3,
        streaming=True
    )

    llm_with_tools = llm.bind_tools(tools)

    def chatbot_node(state: MessagesState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]

        response = llm_with_tools.invoke(messages)

        return {
            "messages": [response]
        }

    tool_node = ToolNode(tools)

    workflow = StateGraph(MessagesState)

    workflow.add_node("chatbot", chatbot_node)
    workflow.add_node("tools", tool_node)

    workflow.add_edge(START, "chatbot")
    workflow.add_conditional_edges("chatbot", tools_condition)
    workflow.add_edge("tools", "chatbot")

    conn = sqlite3.connect(
        "data/langgraph_checkpoints.sqlite",
        check_same_thread=False
    )

    checkpointer = SqliteSaver(conn)

    return workflow.compile(checkpointer=checkpointer)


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