# Durga GPT

Durga GPT is a personalized, cloud-persistent **agentic AI assistant** built with **Python, FastAPI, LangGraph, LangChain, Google Gemini, Supabase (Postgres, `pgvector`, and Storage), Tavily, and Open-Meteo**.

It supports real-time streaming chat, cloud document uploads with SHA-256 deduplication, multi-query Retrieval-Augmented Generation (RAG) with Reciprocal Rank Fusion (RRF), persistent cloud task management, long-term memory, live weather, web search, and a clean Markdown-rendered web UI.

---

## Features

* **Cloud-Persistent AI Agent:** Powered by Google Gemini via Google AI Studio with selectable models (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-3.6-flash`, `gemini-3.8-flash`).
* **Real-Time Streaming Chat:** Server-Sent Events (SSE) streaming with clean Markdown rendering via `marked.js`.
* **100% Cloud Data Persistence (Supabase Free Tier):**
  * **Supabase Postgres:** Stores conversations, chat history, long-term memory, tasks, uploaded document metadata, and LangGraph state checkpoints.
  * **Supabase Storage (`documents` bucket):** Stores uploaded PDF, DOCX, TXT, MD, PY, and CSV files in the cloud.
  * **Supabase `pgvector`:** Stores document chunks and embeddings (`gemini-embedding-001`) in the cloud, with automatic local ChromaDB fallback.
* **Advanced RAG Pipeline:**
  * Page-level PDF metadata preservation.
  * SHA-256 file hash deduplication per chat thread.
  * Multi-query generation + Reciprocal Rank Fusion (RRF) for higher-accuracy document Q&A.
* **Persistent Task Manager:** Create, view, and complete tasks with priority and due dates (`create_task`, `get_tasks`, `finish_task`), plus a `/tasks` JSON endpoint.
* **Long-Term Memory:** Save and recall user preferences and important facts across separate chat sessions (`remember_this`, `recall_memory`).
* **Live Tools (Free Tier):** Web search via Tavily and live weather lookup via Open-Meteo (no API key required).
* **Container & Cloud Ready:** Supports local execution, Docker, and cloud deployment.

---

## Project Overview

This project combines:

* **FastAPI & Uvicorn** for the backend server, file upload handling, and SSE streaming API
* **Jinja2 & `marked.js`** for the frontend chat interface with styled Markdown rendering
* **LangGraph** for agent orchestration and persistent Postgres checkpointing
* **LangChain** for tools, message handling, and multi-query RAG workflows
* **Google Gemini** for LLM reasoning and `gemini-embedding-001` vector embeddings
* **Supabase** for Postgres database, `pgvector` similarity search, and cloud file storage
* **Tavily** for web search
* **Open-Meteo** for free live weather forecasts

---

## Prerequisites

Make sure you have the following:

* Python 3.11+ (tested on Python 3.13)
* `pip` or `conda`
* Git
* **Google AI Studio API key** (Gemini)
* **Tavily API key** (Web search)
* **Supabase account & project** (Free tier) with:
  * **Database** using the **Session pooler** IPv4 connection string
  * **`vector` extension** enabled (`Database → Extensions → vector`)
  * **Storage bucket** named `documents` (with an RLS `INSERT`/`SELECT` policy or using the Secret/`service_role` key)

---

## Getting Started

### 1. Navigate to the project directory

```bash
cd Durga-Gpt
