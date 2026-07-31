import os

from pydantic import BaseModel

from rag.mcp_rag_adapter import McpRagAdapter
from services.knowledge_service import get_knowledge_service


def search_knowledge_base(arguments: BaseModel, context) -> dict:
    query = getattr(arguments, "query", "")
    top_k = getattr(arguments, "top_k", 3)
    if os.getenv("RAG_BACKEND", "local").strip().lower() == "mcp":
        chunks = McpRagAdapter().search(query, top_k=top_k)
    else:
        service = get_knowledge_service()
        service.ensure_initialized_sync()
        chunks = service.search_chunks_sync(query, top_k=top_k)
    return {
        "chunks": chunks,
    }
