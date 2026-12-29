import os
from datetime import datetime
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Boolean, or_
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

# Falls back to local SQLite only if DATABASE_URL is not set
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///data/chatbot_memory.db")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,  # Prevents stale connection drops in cloud Postgres
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class Conversation(Base):
    __tablename__ = "conversations"
    id = Column(Integer, primary_key=True, index=True)
    thread_id = Column(String, unique=True, index=True)
    title = Column(String, default="New Chat")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow)


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    id = Column(Integer, primary_key=True, index=True)
    thread_id = Column(String, index=True)
    role = Column(String)
    content = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)


class LongTermMemory(Base):
    __tablename__ = "long_term_memory"
    id = Column(Integer, primary_key=True, index=True)
    thread_id = Column(String, index=True)
    memory = Column(Text)
    category = Column(String, default="general")
    created_at = Column(DateTime, default=datetime.utcnow)


class Task(Base):
    __tablename__ = "tasks"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    due_date = Column(String, nullable=True)  # e.g., "2026-12-30"
    priority = Column(String, default="medium")  # low | medium | high
    completed = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class UploadedDocument(Base):
    __tablename__ = "uploaded_documents"
    id = Column(Integer, primary_key=True, index=True)
    thread_id = Column(String, index=True)
    filename = Column(String)
    file_hash = Column(String, index=True)  # SHA-256 to prevent duplicates
    storage_path = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)


def init_db():
    Base.metadata.create_all(bind=engine)


# --- Conversations & Messages (same signatures as your existing app.py) ---
def create_or_update_conversation(thread_id: str, first_message: str | None = None):
    db = SessionLocal()
    try:
        conv = db.query(Conversation).filter(Conversation.thread_id == thread_id).first()
        if not conv:
            title = "New Chat"
            if first_message:
                clean = first_message.strip()
                title = clean[:40] + ("..." if len(clean) > 40 else "")
            conv = Conversation(thread_id=thread_id, title=title)
            db.add(conv)
        else:
            conv.updated_at = datetime.utcnow()
        db.commit()
    finally:
        db.close()


def list_conversations():
    db = SessionLocal()
    try:
        return db.query(Conversation).order_by(Conversation.updated_at.desc()).all()
    finally:
        db.close()


def save_chat_message(thread_id: str, role: str, content: str):
    db = SessionLocal()
    try:
        db.add(ChatMessage(thread_id=thread_id, role=role, content=content))
        conv = db.query(Conversation).filter(Conversation.thread_id == thread_id).first()
        if conv:
            conv.updated_at = datetime.utcnow()
        db.commit()
    finally:
        db.close()


def get_chat_history(thread_id: str):
    db = SessionLocal()
    try:
        return (
            db.query(ChatMessage)
            .filter(ChatMessage.thread_id == thread_id)
            .order_by(ChatMessage.created_at.asc())
            .all()
        )
    finally:
        db.close()


# --- Improved Long-Term Memory (global + keyword search) ---
def save_memory(thread_id: str, memory: str, category: str = "general"):
    db = SessionLocal()
    try:
        db.add(LongTermMemory(thread_id=thread_id, memory=memory, category=category))
        db.commit()
        return "Memory saved to cloud successfully."
    finally:
        db.close()


def search_memory(thread_id: str, query: str):
    db = SessionLocal()
    try:
        keywords = [w for w in query.lower().split() if len(w) > 2]
        q = db.query(LongTermMemory)
        if keywords:
            filters = [LongTermMemory.memory.ilike(f"%{kw}%") for kw in keywords]
            q = q.filter(or_(*filters))
        memories = q.order_by(LongTermMemory.created_at.desc()).limit(15).all()
        if not memories:
            return "No matching saved memory found."
        return "\n".join([f"- [{m.category}] {m.memory}" for m in memories])
    finally:
        db.close()


# --- New: Personal Task Manager ---
def add_task(title: str, due_date: str | None = None, priority: str = "medium"):
    db = SessionLocal()
    try:
        task = Task(title=title, due_date=due_date, priority=priority.lower())
        db.add(task)
        db.commit()
        db.refresh(task)
        return f"Task #{task.id} added: '{task.title}' (due: {task.due_date or 'none'}, priority: {task.priority})"
    finally:
        db.close()


def list_tasks(include_completed: bool = False):
    db = SessionLocal()
    try:
        q = db.query(Task)
        if not include_completed:
            q = q.filter(Task.completed == False)  # noqa: E712
        tasks = q.order_by(Task.created_at.desc()).all()
        if not tasks:
            return "No tasks found."
        return "\n".join([
            f"- [#{t.id}] {'[DONE]' if t.completed else '[TODO]'} {t.title} (due: {t.due_date or 'none'}, priority: {t.priority})"
            for t in tasks
        ])
    finally:
        db.close()


def complete_task(task_id: int):
    db = SessionLocal()
    try:
        task = db.query(Task).filter(Task.id == task_id).first()
        if not task:
            return f"Task #{task_id} not found."
        task.completed = True
        db.commit()
        return f"Marked task #{task_id} ('{task.title}') as completed."
    finally:
        db.close()


# --- New: Document Deduplication ---
def find_document_by_hash(thread_id: str, file_hash: str):
    db = SessionLocal()
    try:
        return (
            db.query(UploadedDocument)
            .filter(UploadedDocument.thread_id == thread_id, UploadedDocument.file_hash == file_hash)
            .first()
        )
    finally:
        db.close()


def record_uploaded_document(thread_id: str, filename: str, file_hash: str, storage_path: str):
    db = SessionLocal()
    try:
        db.add(UploadedDocument(
            thread_id=thread_id,
            filename=filename,
            file_hash=file_hash,
            storage_path=storage_path
        ))
        db.commit()
    finally:
        db.close()
