import asyncio
import logging
import os
import re
from threading import Lock, RLock
from typing import Any

import numpy as np

from db.db_router import DatabaseRouter

from .text_embedding import embed_input

logger = logging.getLogger(__name__)

try:
    import faiss
except ImportError:
    faiss = None


class KnowledgeIndexSyncError(RuntimeError):
    def __init__(self, message: str, *, persisted: bool) -> None:
        super().__init__(message)
        self.persisted = persisted


class KnowledgeService:
    """知识库服务类 - 结合数据库存储和向量检索"""
    
    def __init__(
        self,
        db_path: str = "sqlite:///data/smart_appointment.db",
        min_score: float | None = None,
    ):
        # 使用统一的DatabaseRouter，符合架构设计
        self.db_router = DatabaseRouter(db_path)
        self.db = self.db_router.knowledge  # 通过router访问knowledge repository
        self.index = None
        self.document_ids = []  # 维护文档ID与索引位置的映射
        self.initialized = False
        self._index_lock = RLock()
        self._initialization_lock = Lock()
        self._index_state = "uninitialized"
        self._index_error: str | None = None
        self._indexed_document_count = 0
        self.min_score = (
            float(os.getenv("KNOWLEDGE_MIN_SCORE", "0.55"))
            if min_score is None
            else min_score
        )
        
        # 默认知识库内容
        self.default_knowledge = [
            {
                "content": "我们推拿房的营业时间是每天上午9点到晚上10点，全年无休。",
                "category": "营业时间",
                "keywords": ["营业时间", "开门", "关门", "几点", "时间"]
            },
            {
                "content": "我们提供多种推拿服务：全身推拿（120元/60分钟）、肩颈推拿（80元/30分钟）、足底按摩（100元/45分钟）、背部推拿（90元/40分钟）。",
                "category": "服务项目",
                "keywords": ["服务", "推拿", "按摩", "价格", "收费", "多少钱"]
            },
            {
                "content": "我们有专业的男女技师为您服务。所有技师都经过专业培训，持有相关资格证书。您可以根据个人喜好选择男技师或女技师。",
                "category": "技师信息",
                "keywords": ["技师", "师傅", "男", "女", "专业", "资格"]
            },
            {
                "content": "我们店的位置位于北京海淀区中关村大街27号，交通便利，地铁2号线A口向北步行100米即可到达",
                "category": "门店地址",
                "keywords": ["地址", "门店信息", "到达方式", "交通"]
            },
            {
                "content": "全身推拿能够舒缓全身肌肉疲劳，促进血液循环，缓解压力。特别适合久坐办公室的上班族和体力劳动者。",
                "category": "服务介绍",
                "keywords": ["全身推拿", "效果", "作用", "好处", "适合"]
            },
            {
                "content": "肩颈推拿专门针对颈椎和肩部问题，能有效缓解颈椎疼痛、肩膀僵硬等问题。特别推荐给长期使用电脑的人群。",
                "category": "服务介绍",
                "keywords": ["肩颈推拿", "颈椎", "肩膀", "疼痛", "僵硬"]
            },
            {
                "content": "足底按摩通过刺激足部穴位，能够调节全身气血运行，缓解疲劳，改善睡眠质量。",
                "category": "服务介绍",
                "keywords": ["足底按摩", "脚", "穴位", "睡眠", "疲劳"]
            },
            {
                "content": "我们的技师都有3年以上的专业经验，定期接受培训以确保服务质量。我们注重客户体验，力求为每位客户提供最舒适的服务。",
                "category": "服务质量",
                "keywords": ["经验", "专业", "培训", "质量", "舒适"]
            },
            {
                "content": "如需取消或更改预约，请提前至少2小时通知我们。临时取消可能会产生一定的费用。",
                "category": "预约政策",
                "keywords": ["取消", "更改", "改期", "退约", "政策"]
            },
            {
                "content": "我们提供会员卡服务，充值500元送50元，充值1000元送150元。会员还可享受预约优先权和生日优惠。",
                "category": "会员服务",
                "keywords": ["会员", "充值", "优惠", "折扣", "生日"]
            }
        ]

    async def initialize(self):
        """初始化知识库服务"""
        if self.initialized and self._index_state in {"ready", "empty"}:
            return
        try:
            # 检查数据库中是否已有数据
            existing_docs = self.db.get_all_documents()
            
            if not existing_docs:
                logger.info("数据库为空，初始化默认知识库")
                await self._create_default_knowledge()
            else:
                logger.info(f"从数据库加载了 {len(existing_docs)} 条知识")
            
            # 构建向量索引
            await self._build_vector_index()
            self.initialized = True
            logger.info("知识库服务初始化完成")
            
        except Exception as e:
            logger.error(f"知识库服务初始化失败: {e}")
            raise

    async def _create_default_knowledge(self):
        """创建默认知识库"""
        for knowledge in self.default_knowledge:
            try:
                # 生成嵌入向量
                text_for_embedding = f"{knowledge['content']} {' '.join(knowledge['keywords'])}"
                embedding = embed_input(text_for_embedding)
                
                # 保存到数据库
                self.db.add_document(
                    content=knowledge['content'],
                    category=knowledge['category'],
                    keywords=knowledge['keywords'],
                    embedding=embedding
                )
                logger.debug(f"添加默认知识: {knowledge['content'][:50]}...")
                
            except Exception as e:
                logger.error(f"添加默认知识失败: {e}")

    async def _build_vector_index(self):
        """构建向量索引"""
        try:
            documents = self.db.get_all_documents()
            if not documents:
                logger.warning("没有文档可用于构建索引")
                with self._index_lock:
                    self.index = None
                    self.document_ids = []
                    self._index_state = "empty"
                    self._index_error = None
                    self._indexed_document_count = 0
                return

            embeddings = []
            document_ids = []

            first_document = documents[0]
            first_text = self._embedding_text(first_document)
            probe_embedding = embed_input(first_text)
            expected_dimension = len(probe_embedding)

            for position, doc in enumerate(documents):
                stored_embedding = doc.get("embedding")
                if (
                    isinstance(stored_embedding, list)
                    and len(stored_embedding) == expected_dimension
                ):
                    embedding = stored_embedding
                else:
                    logger.warning(
                        "文档 %s 的向量缺失或维度过期，正在重新生成...",
                        doc["id"],
                    )
                    embedding = (
                        probe_embedding
                        if position == 0
                        else embed_input(self._embedding_text(doc))
                    )
                    self.db.update_document(doc["id"], embedding=embedding)

                embeddings.append(embedding)
                document_ids.append(doc["id"])

            if embeddings:
                embeddings_array = np.array(embeddings).astype('float32')
                if faiss is not None:
                    # 创建FAISS索引
                    dimension = embeddings_array.shape[1]
                    new_index = faiss.IndexFlatIP(dimension)  # 内积相似度
                    new_index.add(embeddings_array)
                else:
                    new_index = embeddings_array
                with self._index_lock:
                    self.index = new_index
                    self.document_ids = document_ids
                    self._index_state = "ready"
                    self._index_error = None
                    self._indexed_document_count = len(document_ids)
                logger.info(f"构建向量索引完成，包含 {len(embeddings)} 个向量")
            else:
                logger.warning("没有有效的嵌入向量，无法构建索引")
                with self._index_lock:
                    self.index = None
                    self.document_ids = []
                    self._index_state = "empty"
                    self._index_error = None
                    self._indexed_document_count = 0

        except Exception as e:
            self._record_index_failure(e)
            logger.error(f"构建向量索引失败: {e}")
            raise

    def ensure_initialized_sync(self) -> None:
        """Initialize lazily for synchronous tool calls outside FastAPI startup."""
        if self.initialized:
            return
        with self._initialization_lock:
            if self.initialized:
                return
            asyncio.run(self.initialize())

    async def search(
        self,
        query: str,
        top_k: int = 3,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        """搜索相关文档"""
        return self.search_sync(query, top_k=top_k, category=category)

    def search_sync(
        self,
        query: str,
        top_k: int = 3,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        """供同步 Tool Gateway 使用的向量检索入口。"""
        try:
            with self._index_lock:
                index = self.index
                document_ids = list(self.document_ids)
                state = self._index_state
            if not self.initialized or index is None or not document_ids:
                if state not in {"empty", "uninitialized"}:
                    logger.warning("知识库索引当前不可用: %s", state)
                return []

            query_embedding = embed_input(query)
            query_array = np.array([query_embedding]).astype("float32")
            candidate_count = min(top_k * 2, len(document_ids))
            if faiss is not None:
                scores, indices = index.search(query_array, candidate_count)
            else:
                fallback_scores = np.dot(index, query_array[0])
                fallback_indices = np.argsort(fallback_scores)[::-1][:candidate_count]
                scores = np.array([fallback_scores[fallback_indices]])
                indices = np.array([fallback_indices])

            results = []
            for score, idx in zip(scores[0], indices[0]):
                if float(score) < self.min_score:
                    continue
                if 0 <= idx < len(document_ids):
                    doc_id = document_ids[idx]
                    doc = self.db.get_document(doc_id)
                    if doc:
                        if category and doc.get("category") != category:
                            continue
                        if not _document_has_lexical_support(query, doc):
                            continue
                        doc["score"] = float(score)
                        doc["rank"] = len(results) + 1
                        results.append(doc)
                        if len(results) >= top_k:
                            break
            return results

        except Exception as e:
            logger.error(f"搜索知识库失败: {e}")
            return []

    def search_chunks_sync(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """将 SQLite 检索结果转换为 Agent 的引用块协议。"""
        return [
            {
                "source": "sqlite:knowledge_documents",
                "chunk_id": f"knowledge:{document['id']}",
                "score": document["score"],
                "text_preview": " ".join(document["content"].split())[:240],
            }
            for document in self.search_sync(query, top_k=top_k)
        ]

    async def add_document(
        self,
        content: str,
        category: str,
        keywords: list[str] | None = None,
    ) -> int | bool:
        """添加新文档"""
        doc_id: int | None = None
        try:
            if keywords is None:
                keywords = []
            
            # 生成嵌入向量
            text_for_embedding = f"{content} {' '.join(keywords)}"
            embedding = embed_input(text_for_embedding)
            
            # 保存到数据库
            doc_id = self.db.add_document(content, category, keywords, embedding)
            
            # 重建索引
            await self._build_vector_index()
            
            logger.info(f"成功添加文档 {doc_id}: {content[:50]}...")
            return doc_id
            
        except Exception as e:
            logger.error(f"添加文档失败: {e}")
            if doc_id is not None:
                self._record_index_failure(e)
                raise KnowledgeIndexSyncError(
                    "知识已写入 SQLite，但向量索引同步失败。",
                    persisted=True,
                ) from e
            return False

    async def update_document(
        self,
        doc_id: int,
        content: str | None = None,
        category: str | None = None,
        keywords: list[str] | None = None,
    ) -> bool:
        """更新文档"""
        persisted = False
        try:
            # 如果更新了内容或关键词，需要重新生成嵌入向量
            embedding = None
            if content is not None or keywords is not None:
                # 获取当前文档信息
                current_doc = self.db.get_document(doc_id)
                if not current_doc:
                    return False
                
                # 使用新值或保持原值
                final_content = content if content is not None else current_doc['content']
                final_keywords = keywords if keywords is not None else current_doc.get('keywords', [])
                
                # 生成新的嵌入向量
                text_for_embedding = f"{final_content} {' '.join(final_keywords)}"
                embedding = embed_input(text_for_embedding)
            
            # 更新数据库
            success = self.db.update_document(
                doc_id,
                content,
                category,
                keywords,
                embedding,
            )
            persisted = success
            
            if success and embedding is not None:
                # 重建索引
                await self._build_vector_index()
            
            return success
            
        except Exception as e:
            logger.error(f"更新文档失败: {e}")
            if persisted:
                self._record_index_failure(e)
                raise KnowledgeIndexSyncError(
                    "知识已更新到 SQLite，但向量索引同步失败。",
                    persisted=True,
                ) from e
            return False

    async def delete_document(self, doc_id: int, soft_delete: bool = True) -> bool:
        """删除文档"""
        persisted = False
        try:
            success = self.db.delete_document(doc_id, soft_delete)
            persisted = success
            
            if success:
                # 重建索引
                await self._build_vector_index()
            
            return success
            
        except Exception as e:
            logger.error(f"删除文档失败: {e}")
            if persisted:
                self._record_index_failure(e)
                raise KnowledgeIndexSyncError(
                    "知识已从 SQLite 删除，但向量索引同步失败。",
                    persisted=True,
                ) from e
            return False

    async def rebuild_index(self) -> dict[str, Any]:
        """从 SQLite 全量重建派生向量索引。"""
        await self._build_vector_index()
        self.initialized = True
        return self.get_index_status()

    def get_index_status(self) -> dict[str, Any]:
        with self._index_lock:
            return {
                "state": self._index_state,
                "document_count": self.db.get_documents_count(),
                "indexed_document_count": self._indexed_document_count,
                "last_error": self._index_error,
            }

    def _record_index_failure(self, error: Exception) -> None:
        with self._index_lock:
            self._index_state = "degraded"
            self._index_error = str(error)

    @staticmethod
    def _embedding_text(document: dict[str, Any]) -> str:
        return (
            f"{document['content']} "
            f"{' '.join(document.get('keywords') or [])}"
        ).strip()

    def get_all_documents(
        self,
        include_inactive: bool = False,
    ) -> list[dict[str, Any]]:
        """获取所有文档"""
        return self.db.get_all_documents(include_inactive)

    def get_document(self, doc_id: int) -> dict[str, Any] | None:
        """获取指定文档"""
        return self.db.get_document(doc_id)

    def get_all_categories(self) -> list[str]:
        """获取所有分类"""
        return self.db.get_all_categories()

    def get_documents_count(self) -> int:
        """获取文档总数"""
        return self.db.get_documents_count()

    def search_by_category(self, category: str) -> list[dict[str, Any]]:
        """按分类搜索文档"""
        return self.db.search_documents_by_category(category)

    def search_by_keywords(self, keywords: list[str]) -> list[dict[str, Any]]:
        """按关键词搜索文档"""
        return self.db.search_documents_by_keywords(keywords)


_knowledge_service: KnowledgeService | None = None
_knowledge_service_lock = Lock()


def get_knowledge_service() -> KnowledgeService:
    """返回管理 API、启动流程和 Agent 工具共享的进程级服务。"""
    global _knowledge_service
    if _knowledge_service is None:
        with _knowledge_service_lock:
            if _knowledge_service is None:
                _knowledge_service = KnowledgeService()
    return _knowledge_service


_GENERIC_QUERY_TERMS = {
    "你们",
    "我们",
    "有没有",
    "有没",
    "没有",
    "什么",
    "怎么",
    "怎样",
    "哪些",
    "推荐",
    "一个",
    "一位",
    "按摩",
    "套餐",
    "政策",
    "服务",
    "项目",
    "门店",
    "技师",
    "师傅",
}
_QUERY_SUPPORT_ALIASES = {
    "迟到": {"预约", "更改", "取消", "改期"},
    "晚到": {"预约", "更改", "取消", "改期"},
    "服务项目": {"推拿", "按摩", "价格"},
}


def _document_has_lexical_support(query: str, document: dict[str, Any]) -> bool:
    searchable = " ".join(
        [
            str(document.get("content") or ""),
            str(document.get("category") or ""),
            " ".join(document.get("keywords") or []),
        ]
    ).lower()
    query_text = query.lower()
    for marker, aliases in _QUERY_SUPPORT_ALIASES.items():
        if marker in query_text and any(alias in searchable for alias in aliases):
            return True

    lexical_query = query_text
    for generic_term in sorted(_GENERIC_QUERY_TERMS, key=len, reverse=True):
        lexical_query = lexical_query.replace(generic_term, " ")

    terms: set[str] = set()
    for segment in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", lexical_query):
        if segment.isascii():
            if len(segment) >= 2:
                terms.add(segment)
            continue
        for size in (2, 3, 4):
            terms.update(
                segment[index : index + size]
                for index in range(len(segment) - size + 1)
            )
    return any(term in searchable for term in terms)
