from __future__ import annotations

import numpy as np
import pytest
import pytest_asyncio

import api.knowledge as knowledge_api
import services.knowledge_service as knowledge_module
from agents.operations.graph import run_operations_turn
from services.knowledge_service import KnowledgeIndexSyncError, KnowledgeService
from tools import knowledge_tools


def _embedding(text: str) -> list[float]:
    vector = np.zeros(64, dtype="float32")
    for character in text:
        vector[ord(character) % len(vector)] += 1
    norm = float(np.linalg.norm(vector))
    return (vector / norm if norm else vector).tolist()


@pytest_asyncio.fixture
async def knowledge_service(tmp_path, monkeypatch):
    monkeypatch.setattr(knowledge_module, "embed_input", _embedding)
    service = KnowledgeService(
        f"sqlite:///{tmp_path / 'knowledge.sqlite3'}",
        min_score=0,
    )
    service.default_knowledge = []
    await service.initialize()
    return service


@pytest.mark.asyncio
async def test_management_crud_is_immediately_visible_to_agent_tool(
    knowledge_service,
    monkeypatch,
):
    monkeypatch.setattr(
        knowledge_api, "get_knowledge_service", lambda: knowledge_service
    )
    monkeypatch.setattr(
        knowledge_tools, "get_knowledge_service", lambda: knowledge_service
    )

    created = await knowledge_api.add_knowledge(
        knowledge_api.KnowledgeItem(
            question="宠物能进入门店吗？",
            answer="仅允许装在封闭宠物包中的宠物进入等候区。",
            category="门店政策",
        )
    )
    document_id = created["document_id"]
    first_result = knowledge_tools.search_knowledge_base(
        type("Arguments", (), {"query": "宠物进入等候区", "top_k": 3})(),
        context=None,
    )

    assert created["index_status"]["state"] == "ready"
    assert first_result["chunks"][0]["chunk_id"] == f"knowledge:{document_id}"
    assert "封闭宠物包" in first_result["chunks"][0]["text_preview"]

    monkeypatch.setenv("OPERATIONS_DECISION_MODE", "rules")
    agent_result = run_operations_turn(
        {
            "user_id": "knowledge-user",
            "conversation_id": "knowledge-conversation",
            "message": "宠物进入门店有什么政策？",
        }
    )
    assert "封闭宠物包" in agent_result["reply"]
    assert agent_result["rag_citations"]["chunks"][0]["chunk_id"] == (
        f"knowledge:{document_id}"
    )

    recommendation_document = await knowledge_api.add_knowledge(
        knowledge_api.KnowledgeItem(
            question="张伟技师擅长什么？",
            answer="张伟技师擅长舒缓手法，适合希望放松体验的顾客。",
            category="技师信息",
        )
    )
    recommendation_result = run_operations_turn(
        {
            "user_id": "knowledge-user",
            "conversation_id": "knowledge-recommendation",
            "message": "推荐一位擅长舒缓手法的技师",
        }
    )
    assert "张伟" in recommendation_result["reply"]
    assert "舒缓手法" in recommendation_result["reply"]
    assert recommendation_result["rag_citations"]["chunks"][0]["chunk_id"] == (
        f"knowledge:{recommendation_document['document_id']}"
    )
    await knowledge_api.delete_knowledge(recommendation_document["document_id"])

    updated = await knowledge_api.update_knowledge(
        document_id,
        knowledge_api.KnowledgeItem(
            question="宠物能进入门店吗？",
            answer="门店暂不接待宠物进入。",
            category="门店政策",
        ),
    )
    second_result = knowledge_tools.search_knowledge_base(
        type("Arguments", (), {"query": "门店接待宠物", "top_k": 3})(),
        context=None,
    )

    assert updated["index_status"]["state"] == "ready"
    assert "暂不接待宠物" in second_result["chunks"][0]["text_preview"]

    deleted = await knowledge_api.delete_knowledge(document_id)
    final_result = knowledge_tools.search_knowledge_base(
        type("Arguments", (), {"query": "宠物进入门店", "top_k": 3})(),
        context=None,
    )

    assert deleted["index_status"]["document_count"] == 0
    assert final_result["chunks"] == []


@pytest.mark.asyncio
async def test_index_sync_failure_is_observable_and_rebuildable(
    knowledge_service,
    monkeypatch,
):
    original_build = knowledge_service._build_vector_index

    async def fail_build():
        raise RuntimeError("index unavailable")

    monkeypatch.setattr(knowledge_service, "_build_vector_index", fail_build)

    with pytest.raises(KnowledgeIndexSyncError) as exc_info:
        await knowledge_service.add_document(
            content="问题: 测试同步\n答案: 数据已写入。",
            category="测试",
        )

    assert exc_info.value.persisted is True
    assert knowledge_service.get_index_status()["state"] == "degraded"
    assert knowledge_service.get_documents_count() == 1

    monkeypatch.setattr(knowledge_service, "_build_vector_index", original_build)
    status = await knowledge_service.rebuild_index()

    assert status["state"] == "ready"
    assert status["document_count"] == 1


def test_default_local_knowledge_tool_uses_shared_service(monkeypatch):
    class FakeKnowledgeService:
        initialized = True

        def ensure_initialized_sync(self):
            return None

        def search_chunks_sync(self, query: str, top_k: int = 3):
            return [
                {
                    "source": "sqlite:knowledge_documents",
                    "chunk_id": "knowledge:42",
                    "score": 0.93,
                    "text_preview": query,
                }
            ][:top_k]

    monkeypatch.delenv("RAG_BACKEND", raising=False)
    monkeypatch.setattr(
        knowledge_tools, "get_knowledge_service", lambda: FakeKnowledgeService()
    )

    result = knowledge_tools.search_knowledge_base(
        type("Arguments", (), {"query": "统一知识", "top_k": 1})(),
        context=None,
    )

    assert result["chunks"][0]["source"] == "sqlite:knowledge_documents"
