"""
检索增强生成 (Retrieval-Augmented Generation)
=============================================

对应本体术语：
  - A-006 RAG : 结合检索和生成的 AI 范式，通过检索外部知识增强生成质量

本模块实现一个轻量级 RAG 引擎：
  - index()    : 接收知识对象列表建立倒排索引
  - retrieve() : 根据查询返回最相关的知识片段（基于词频相似度）
  - generate() : 结合检索结果与用户查询，用模板填充生成分析文本

说明：本实现不依赖外部大模型，generate() 采用模板填充模拟生成，
便于在无 GPU / 无网络环境下运行；后续可替换为真实 LLM 调用。
"""

from __future__ import annotations
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional


# ============================================================
# 知识文档
# ============================================================

@dataclass
class KnowledgeDoc:
    """
    知识文档：RAG 索引的最小单元（对应 G-008 叙事知识对象的文本视图）

    Attributes:
        doc_id: 文档唯一标识
        title: 标题
        content: 正文内容
        source: 来源标注（如电影名、理论著作）
        tags: 主题标签
        metadata: 附加元数据
    """
    doc_id: str
    title: str
    content: str
    source: str = ""
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "content": self.content,
            "source": self.source,
            "tags": list(self.tags),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnowledgeDoc":
        return cls(
            doc_id=data["doc_id"],
            title=data.get("title", ""),
            content=data.get("content", ""),
            source=data.get("source", ""),
            tags=list(data.get("tags", [])),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class RetrievalHit:
    """检索命中结果"""
    doc: KnowledgeDoc
    score: float
    matched_terms: list[str] = field(default_factory=list)


# ============================================================
# A-006: RAGEngine
# ============================================================

class RAGEngine:
    """
    检索增强生成引擎（A-006）

    用法：
        rag = RAGEngine()
        rag.index([doc1, doc2, ...])
        hits = rag.retrieve("叙事高潮 长镜头", top_k=3)
        text = rag.generate("分析本片的叙事结构", hits)
    """

    ONTOLOGY_ID = "A-006"

    # 中文停用词（简易集合）
    _STOPWORDS = {
        "的", "了", "和", "是", "在", "我", "有", "与", "为", "也",
        "这", "那", "其", "之", "于", "以", "及", "或", "a", "an",
        "the", "is", "are", "of", "and", "or", "in", "on", "to",
    }

    def __init__(self):
        # 文档存储
        self._docs: dict[str, KnowledgeDoc] = {}
        # 倒排索引：term -> {doc_id: term_freq}
        self._inverted: dict[str, dict[str, int]] = defaultdict(dict)
        # 文档长度（token 数），用于归一化
        self._doc_lengths: dict[str, int] = {}
        # 平均文档长度
        self._avg_doc_len: float = 0.0

    # ---------- 索引 ----------

    def index(self, knowledge_objects: list[Any]) -> int:
        """
        建立索引。

        Args:
            knowledge_objects: 知识对象列表，元素可为 KnowledgeDoc、dict 或
                               任意具备 title/content 属性的对象

        Returns:
            新增文档数量
        """
        added = 0
        for obj in knowledge_objects:
            doc = self._coerce_doc(obj)
            if doc is None or doc.doc_id in self._docs:
                continue
            self._docs[doc.doc_id] = doc
            tokens = self._tokenize(doc.title + " " + doc.content + " " + " ".join(doc.tags))
            self._doc_lengths[doc.doc_id] = len(tokens)
            term_freq = Counter(tokens)
            for term, freq in term_freq.items():
                self._inverted[term][doc.doc_id] = freq
            added += 1

        # 更新平均文档长度
        if self._doc_lengths:
            self._avg_doc_len = sum(self._doc_lengths.values()) / len(self._doc_lengths)
        return added

    def add_document(self, doc: KnowledgeDoc) -> bool:
        """添加单个文档到索引"""
        return self.index([doc]) > 0

    def remove_document(self, doc_id: str) -> bool:
        """从索引中移除文档"""
        if doc_id not in self._docs:
            return False
        del self._docs[doc_id]
        del self._doc_lengths[doc_id]
        # 清理倒排索引
        for term in list(self._inverted.keys()):
            if doc_id in self._inverted[term]:
                del self._inverted[term][doc_id]
                if not self._inverted[term]:
                    del self._inverted[term]
        if self._doc_lengths:
            self._avg_doc_len = sum(self._doc_lengths.values()) / len(self._doc_lengths)
        else:
            self._avg_doc_len = 0.0
        return True

    # ---------- 检索 ----------

    def retrieve(
        self, query: str, top_k: int = 5, min_score: float = 0.0
    ) -> list[RetrievalHit]:
        """
        检索与查询最相关的知识文档。

        采用 BM25 风格的打分（简化版）：
            score = sum_t [ tf(t,d) * idf(t) * (k1+1) / (tf + k1*(1-b+b*|d|/avgdl)) ]

        Args:
            query: 查询文本
            top_k: 返回前 K 条
            min_score: 最低分数阈值
        """
        query_tokens = self._tokenize(query)
        if not query_tokens or not self._docs:
            return []

        k1, b = 1.5, 0.75
        N = len(self._docs)
        scores: dict[str, float] = defaultdict(float)
        matched_terms: dict[str, set[str]] = defaultdict(set)

        for term in query_tokens:
            postings = self._inverted.get(term)
            if not postings:
                continue
            # IDF
            df = len(postings)
            idf = max(0.0, (N - df + 0.5) / (df + 0.5) + 1.0)
            for doc_id, tf in postings.items():
                dl = self._doc_lengths.get(doc_id, 0)
                denom = tf + k1 * (1 - b + b * (dl / self._avg_doc_len if self._avg_doc_len else 1))
                score = (tf * (k1 + 1) / denom) * idf if denom else 0.0
                scores[doc_id] += score
                matched_terms[doc_id].add(term)

        hits: list[RetrievalHit] = []
        for doc_id, score in scores.items():
            if score < min_score:
                continue
            hits.append(RetrievalHit(
                doc=self._docs[doc_id],
                score=round(score, 4),
                matched_terms=sorted(matched_terms[doc_id]),
            ))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    # ---------- 生成 ----------

    def generate(
        self,
        query: str,
        hits: Optional[list[RetrievalHit]] = None,
        max_context_docs: int = 3,
        style: str = "analytical",
    ) -> str:
        """
        结合检索结果与用户查询生成分析文本（模板填充模拟）。

        Args:
            query: 用户查询
            hits: 预检索结果；为 None 时内部自动检索
            max_context_docs: 注入上下文的最大文档数
            style: 生成风格 "analytical" / "explanatory" / "comparative"
        """
        if hits is None:
            hits = self.retrieve(query, top_k=max_context_docs)

        if not hits:
            return self._render_no_evidence(query, style)

        # 拼接上下文
        context_blocks: list[str] = []
        citations: list[str] = []
        for i, hit in enumerate(hits[:max_context_docs], 1):
            doc = hit.doc
            context_blocks.append(
                f"[{i}] 《{doc.title}》"
                + (f"（来源：{doc.source}）" if doc.source else "")
                + f"\n    {self._excerpt(doc.content, 120)}"
                + (f"\n    匹配关键词：{', '.join(hit.matched_terms)}" if hit.matched_terms else "")
            )
            citations.append(f"[{i}]{doc.source or doc.title}")
        context = "\n".join(context_blocks)

        # 依据风格选择模板
        if style == "explanatory":
            template = self._explanatory_template
        elif style == "comparative":
            template = self._comparative_template
        else:
            template = self._analytical_template

        text = template.format(
            query=query,
            context=context,
            top_title=hits[0].doc.title,
            top_score=hits[0].score,
            citation_list="；".join(citations),
            doc_count=len(hits[:max_context_docs]),
        )
        return text

    # ---------- 元信息 ----------

    def describe(self) -> dict[str, Any]:
        return {
            "ontology_id": self.ONTOLOGY_ID,
            "doc_count": len(self._docs),
            "vocab_size": len(self._inverted),
            "avg_doc_len": round(self._avg_doc_len, 2),
        }

    # ---------- 内部：模板 ----------

    _analytical_template = (
        "【研究问题】\n{query}\n\n"
        "【证据检索】共检索到 {doc_count} 条相关知识：\n{context}\n\n"
        "【分析】\n"
        "基于上述检索证据，最高相关度的知识来自《{top_title}》"
        "（相关度 {top_score}）。综合多条知识可见，该问题可从以下角度切入：\n"
        "1. 直接证据：检索结果中的核心论点为分析提供了事实基础；\n"
        "2. 关联视角：相关文献呈现出该议题的多维面向，可进行交叉验证；\n"
        "3. 理论延伸：在既有知识基础上，可进一步追问其理论意涵。\n\n"
        "【结论】上述分析综合了 {doc_count} 条可溯源的知识依据，"
        "支持对「{query}」的结构化回答。\n\n"
        "【引用】{citation_list}\n"
        "（注：本段文本由 RAGEngine 模板生成，所引知识均可溯源至上述文档。）"
    )

    _explanatory_template = (
        "【问题】{query}\n\n"
        "【相关知识】\n{context}\n\n"
        "【解释】\n"
        "根据《{top_title}》及相关文献，可以从以下层面理解该问题：\n"
        "- 概念层面：检索到的知识界定了问题的核心范畴；\n"
        "- 机制层面：相关文献揭示了其内在运作逻辑；\n"
        "- 语境层面：这些知识共同构成了理解该问题的学理脉络。\n\n"
        "【引用】{citation_list}\n"
    )

    _comparative_template = (
        "【比较议题】{query}\n\n"
        "【检索知识】\n{context}\n\n"
        "【比较分析】\n"
        "围绕「{query}」，所检索到的 {doc_count} 条知识呈现出可比较的维度：\n"
        "- 共性：多源知识在某些核心论断上趋于一致；\n"
        "- 差异：不同来源在侧重与结论上存在分化；\n"
        "- 综合：以《{top_title}》（相关度 {top_score}）为基准，可形成比较性判断。\n\n"
        "【引用】{citation_list}\n"
    )

    # ---------- 内部：辅助方法 ----------

    @staticmethod
    def _render_no_evidence(query: str, style: str) -> str:
        return (
            f"【研究问题】{query}\n\n"
            "【说明】当前知识库中未检索到与该问题直接相关的知识，"
            "建议先通过 index() 注入更多领域知识后再进行分析。\n"
            "（RAGEngine 模板生成，无可用证据）"
        )

    @staticmethod
    def _excerpt(text: str, max_len: int) -> str:
        """截取文本片段，超长时以省略号结尾"""
        text = text.strip().replace("\n", " ")
        if len(text) <= max_len:
            return text
        return text[:max_len] + "…"

    @staticmethod
    def _coerce_doc(obj: Any) -> Optional[KnowledgeDoc]:
        """将多种输入类型统一为 KnowledgeDoc"""
        if isinstance(obj, KnowledgeDoc):
            return obj
        if isinstance(obj, dict):
            if "doc_id" in obj:
                return KnowledgeDoc.from_dict(obj)
            # 兼容缺少 doc_id 的字典
            return KnowledgeDoc(
                doc_id=str(obj.get("id", id(obj))),
                title=str(obj.get("title", "")),
                content=str(obj.get("content", obj.get("description", ""))),
                source=str(obj.get("source", "")),
                tags=list(obj.get("tags", [])),
                metadata=dict(obj.get("metadata", {})),
            )
        # 对象属性兜底
        if hasattr(obj, "doc_id") or hasattr(obj, "id"):
            return KnowledgeDoc(
                doc_id=str(getattr(obj, "doc_id", getattr(obj, "id", id(obj)))),
                title=str(getattr(obj, "title", "")),
                content=str(getattr(obj, "content", getattr(obj, "description", ""))),
                source=str(getattr(obj, "source", "")),
                tags=list(getattr(obj, "tags", []) or []),
            )
        return None

    def _tokenize(self, text: str) -> list[str]:
        """
        分词：英文按空格/标点切分；中文按字切分（简易方案）。
        过滤停用词。
        """
        if not text:
            return []
        # 统一小写
        lower = text.lower()
        # 提取中英文 token
        raw_tokens = re.findall(r"[a-z]+|[\u4e00-\u9fa5]", lower)
        tokens: list[str] = []
        for tok in raw_tokens:
            if len(tok) > 1 and re.fullmatch(r"[a-z]+", tok):
                # 英文词
                if tok not in self._STOPWORDS:
                    tokens.append(tok)
            elif re.fullmatch(r"[\u4e00-\u9fa5]", tok):
                # 中文单字（非停用词）
                if tok not in self._STOPWORDS:
                    tokens.append(tok)
        return tokens
