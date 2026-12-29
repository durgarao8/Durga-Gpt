from pathlib import Path
from typing import List
from uuid import uuid4
from dotenv import load_dotenv
import os
import certifi
import re
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pypdf import PdfReader
import docx2txt


# --------------------------------------------------
# DIRECTORIES
# --------------------------------------------------

Path("uploads").mkdir(exist_ok=True)


# --------------------------------------------------
# EMBEDDINGS
# --------------------------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# --------------------------------------------------
# VECTOR STORE (SUPABASE PGVECTOR WITH CHROMA FALLBACK)
# --------------------------------------------------

COLLECTION_NAME = "agentic_chatbot_docs"
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()

if DATABASE_URL.startswith(("postgres://", "postgresql://", "postgresql+psycopg://")):
    pg_url = DATABASE_URL
    if pg_url.startswith("postgres://"):
        pg_url = pg_url.replace("postgres://", "postgresql+psycopg://", 1)
    elif pg_url.startswith("postgresql://"):
        pg_url = pg_url.replace("postgresql://", "postgresql+psycopg://", 1)

    from langchain_postgres import PGVector

    vectorstore = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=pg_url,
        use_jsonb=True,
    )
    print("RAG Vector Store: Supabase pgvector (cloud)")
else:
    from langchain_chroma import Chroma

    Path("chroma_db").mkdir(exist_ok=True)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory="chroma_db",
    )
    print("RAG Vector Store: Local ChromaDB")



# --------------------------------------------------
# TEXT SPLITTER
# --------------------------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=150,
    add_start_index=True
)


# --------------------------------------------------
# DOCUMENT LOADING
# --------------------------------------------------

def load_file_documents(file_path: str) -> List[Document]:

    path = Path(file_path)
    suffix = path.suffix.lower()

    documents = []

    # PDF: Preserve individual page numbers
    if suffix == ".pdf":

        reader = PdfReader(file_path)

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            if not text.strip():
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": path.name,
                        "page": page_number
                    }
                )
            )

    # DOCX
    elif suffix == ".docx":

        text = docx2txt.process(file_path)

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": path.name
                    }
                )
            )

    # TXT, MD, PY, CSV
    elif suffix in [".txt", ".md", ".py", ".csv"]:

        text = path.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": path.name
                    }
                )
            )

    else:
        raise ValueError(
            "Unsupported file type. Upload PDF, DOCX, TXT, MD, PY, or CSV."
        )

    if not documents:
        raise ValueError(
            "No text could be extracted from this file."
        )

    return documents


# --------------------------------------------------
# BACKWARD-COMPATIBLE TEXT EXTRACTION
# --------------------------------------------------

def read_file_text(file_path: str) -> str:

    documents = load_file_documents(file_path)

    return "\n\n".join(
        doc.page_content for doc in documents
    )

# ==========================================
# MULTI-QUERY GENERATION MODEL
# ==========================================

query_generation_llm = ChatGoogleGenerativeAI(
    model=os.getenv(
        "RAG_MULTI_QUERY_MODEL",
        "gemini-3.5-flash-lite"
    ),
    temperature=0
)

# --------------------------------------------------
# ADD DOCUMENT TO RAG
# --------------------------------------------------

def add_document_to_rag(file_path: str, thread_id: str):

    if not thread_id or not thread_id.strip():
        raise ValueError("Valid thread_id is required.")

    path = Path(file_path)

    # Load document with page-level metadata
    documents = load_file_documents(file_path)

    # Generate unique ID for this uploaded document
    document_id = str(uuid4())

    # Split documents while preserving metadata
    chunks = splitter.split_documents(documents)

    docs = []

    for chunk_index, chunk in enumerate(chunks):

        metadata = {
            **chunk.metadata,
            "thread_id": thread_id,
            "document_id": document_id,
            "chunk_index": chunk_index
        }

        docs.append(
            Document(
                page_content=chunk.page_content,
                metadata=metadata
            )
        )

    # Store chunks in ChromaDB
    vectorstore.add_documents(docs)

    return {
        "filename": path.name,
        "document_id": document_id,
        "chunks": len(docs)
    }

# ==========================================
# MULTI-QUERY GENERATION
# ==========================================

def generate_multi_queries(query: str) -> List[str]:
    """
    Generate alternative search queries for better document retrieval.
    """

    prompt = f"""
You are an expert search query generation system.

Generate 3 different search queries that explore the same
information need from different perspectives.

Rules:
1. Preserve the original meaning.
2. Use different wording and terminology.
3. Do not answer the question.
4. Do not introduce unrelated topics.
5. Return exactly 3 queries.
6. Return one query per line.
7. Do not include numbering or explanations.

Original query:
{query}

Alternative queries:
"""

    try:
        response = query_generation_llm.invoke(prompt)
        content = response.content

        # Normalize the model response
        if isinstance(content, str):
            text = content

        elif isinstance(content, list):
            text_parts = []

            for item in content:
                if isinstance(item, dict):
                    text_parts.append(item.get("text", ""))
                elif isinstance(item, str):
                    text_parts.append(item)

            text = "\n".join(text_parts)

        else:
            text = str(content)

        # Extract individual queries
        queries = []

        for line in text.splitlines():
            line = re.sub(r"^\s*(?:\d+[\.\)]|[-*])\s*", "", line)
            line = line.strip().strip('"').strip("'")

            if line and line not in queries:
                queries.append(line)

        # Always include the original query
        return [query] + queries[:3]

    except Exception as e:
        print(f"Multi-query generation failed: {e}")

        # Fallback to normal retrieval
        return [query]

# ==========================================
# RECIPROCAL RANK FUSION
# ==========================================

def reciprocal_rank_fusion(
    search_results: List[List[Document]],
    rrf_k: int = 60
) -> List[Document]:
    """
    Combine multiple retrieval results using RRF.
    Remove duplicate chunks and rank them by fused score.
    """

    scores = {}
    documents = {}

    for results in search_results:

        for rank, doc in enumerate(results, start=1):

            # Create a unique identifier for each chunk
            doc_id = (
                doc.metadata.get("document_id"),
                doc.metadata.get("chunk_index")
            )

            # Fallback for older documents
            if None in doc_id:
                doc_id = (
                    doc.metadata.get("source", ""),
                    doc.metadata.get("page", ""),
                    doc.page_content
                )

            scores[doc_id] = scores.get(doc_id, 0) + (
                1 / (rrf_k + rank)
            )

            documents[doc_id] = doc

    # Sort chunks by their fused scores
    ranked_ids = sorted(
        scores,
        key=lambda doc_id: scores[doc_id],
        reverse=True
    )

    return [documents[doc_id] for doc_id in ranked_ids]
# --------------------------------------------------
# RETRIEVE DOCUMENT CONTENT
# --------------------------------------------------

# ==========================================
# MULTI-QUERY DOCUMENT RETRIEVAL
# ==========================================

def retrieve_from_rag(
    query: str,
    thread_id: str,
    k: int = 4
) -> str:

    if not thread_id:
        return "Conversation thread ID is missing."

    if not query or not query.strip():
        return "Please provide a valid search query."

    # STEP 1: Generate alternative queries
    queries = generate_multi_queries(query)

    print("\n========== MULTI-QUERY RETRIEVAL ==========")

    for index, generated_query in enumerate(queries, start=1):
        print(f"Query {index}: {generated_query}")

    # STEP 2: Retrieve documents for each query
    search_results = []

    for generated_query in queries:

        docs = vectorstore.similarity_search(
            generated_query,
            k=k,
            filter={
                "thread_id": thread_id
            }
        )

        search_results.append(docs)

    # STEP 3: Combine results using RRF
    fused_docs = reciprocal_rank_fusion(search_results)

    # STEP 4: Select the best chunks
    final_docs = fused_docs[:k]

    print(f"Total unique chunks retrieved: {len(fused_docs)}")
    print(f"Final chunks selected: {len(final_docs)}")
    print("===========================================\n")

    if not final_docs:
        return "No relevant uploaded document content found."

    # STEP 5: Format results
    results = []

    for i, doc in enumerate(final_docs, start=1):

        source = doc.metadata.get(
            "source",
            "uploaded document"
        )

        page = doc.metadata.get("page")

        if page is not None:
            source_info = f"{source}, Page {page}"
        else:
            source_info = source

        results.append(
            f"[Source {i}: {source_info}]\n"
            f"{doc.page_content}"
        )

    return "\n\n".join(results)