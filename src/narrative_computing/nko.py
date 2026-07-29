"""
Narrative Knowledge Object (NKO) — 叙事知识对象 (G-008)
================================================
原创术语：电影叙事分析之后形成的可引用、可计算、可共享的知识对象。

NKO 不是纯文本报告，而是结构化的知识实体，包含：
  - 分析结论 (conclusion)
  - 证据链 (evidence_chain)
  - 理论映射 (theory_mappings)
  - 可追溯的数据引用 (data_references)

NKO 是构成知识图谱 (A-003) 的基本单元。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional
import uuid


@dataclass
class Evidence:
    """证据条目"""
    evidence_id: str
    source_type: str           # "shot" | "scene" | "dialogue" | "audio" | "metric"
    source_id: str             # 源对象的ID
    description: str           # 证据描述
    value: Optional[Any] = None  # 量化值（如CPI=0.72）
    timestamp: Optional[float] = None  # 时间码


@dataclass
class TheoryMappingRecord:
    """理论映射记录"""
    framework: str             # 理论框架名称
    source_concept: str        # 源概念（数据侧）
    theory_concept: str        # 理论概念（理论侧）
    confidence: float          # 置信度 [0, 1]
    explanation: str           # 映射解释


@dataclass
class DataReference:
    """数据引用（可追溯）"""
    ref_type: str              # "shot" | "scene" | "character" | "dialogue" | "event"
    ref_id: str                # 被引用对象的ID
    ref_label: str             # 可读标签
    context: str = ""          # 引用上下文说明


class NarrativeKnowledgeObject:
    """
    叙事知识对象 (NKO) — G-008

    可引用（Citable）：拥有唯一ID，可被其他NKO或论文引用
    可计算（Computable）：结构化数据，可被算法处理和推理
    可共享（Shareable）：可序列化为JSON/RDF，跨系统交换
    """

    ONTOLOGY_ID = "G-008"

    def __init__(
        self,
        nko_id: Optional[str] = None,
        title: str = "",
        analysis_type: str = "",        # "counterpoint" | "narrative_arc" | "character_analysis" | ...
        conclusion: str = "",
        author: str = "OpenFilmDH Engine",
        film_id: str = "",
    ):
        self.nko_id: str = nko_id or f"NKO-{uuid.uuid4().hex[:12]}"
        self.title: str = title
        self.analysis_type: str = analysis_type
        self.conclusion: str = conclusion
        self.author: str = author
        self.film_id: str = film_id

        self.evidence_chain: list[Evidence] = []
        self.theory_mappings: list[TheoryMappingRecord] = []
        self.data_references: list[DataReference] = []

        self.created_at: str = datetime.now().isoformat()
        self.updated_at: str = self.created_at
        self.citations: list[str] = []          # 引用其他NKO的ID
        self.cited_by: list[str] = []           # 被哪些NKO引用
        self.tags: list[str] = []
        self.confidence: float = 0.0            # 整体置信度 [0, 1]
        self.metadata: dict[str, Any] = {}

    # ---- 证据链管理 ----

    def add_evidence(self, evidence: Evidence) -> None:
        """添加证据"""
        self.evidence_chain.append(evidence)
        self._update_timestamp()

    def add_evidence_simple(
        self, source_type: str, source_id: str,
        description: str, value: Any = None, timestamp: float = None,
    ) -> Evidence:
        """快捷添加证据"""
        ev = Evidence(
            evidence_id=f"EV-{uuid.uuid4().hex[:8]}",
            source_type=source_type,
            source_id=source_id,
            description=description,
            value=value,
            timestamp=timestamp,
        )
        self.add_evidence(ev)
        return ev

    # ---- 理论映射管理 ----

    def add_theory_mapping(self, mapping: TheoryMappingRecord) -> None:
        """添加理论映射记录"""
        self.theory_mappings.append(mapping)
        self._update_timestamp()

    def add_theory_mapping_simple(
        self, framework: str, source_concept: str,
        theory_concept: str, confidence: float, explanation: str = "",
    ) -> TheoryMappingRecord:
        """快捷添加理论映射"""
        tm = TheoryMappingRecord(
            framework=framework,
            source_concept=source_concept,
            theory_concept=theory_concept,
            confidence=confidence,
            explanation=explanation,
        )
        self.add_theory_mapping(tm)
        return tm

    # ---- 数据引用管理 ----

    def add_reference(self, ref: DataReference) -> None:
        """添加数据引用"""
        self.data_references.append(ref)
        self._update_timestamp()

    def add_reference_simple(
        self, ref_type: str, ref_id: str, ref_label: str, context: str = "",
    ) -> DataReference:
        """快捷添加数据引用"""
        ref = DataReference(
            ref_type=ref_type, ref_id=ref_id,
            ref_label=ref_label, context=context,
        )
        self.add_reference(ref)
        return ref

    # ---- 引用管理 ----

    def cite(self, other_nko_id: str) -> None:
        """引用另一个NKO"""
        if other_nko_id not in self.citations:
            self.citations.append(other_nko_id)
        self._update_timestamp()

    def add_tag(self, tag: str) -> None:
        """添加标签"""
        if tag not in self.tags:
            self.tags.append(tag)

    def set_confidence(self, confidence: float) -> None:
        """设置整体置信度"""
        self.confidence = max(0.0, min(1.0, confidence))

    # ---- 序列化 ----

    def to_dict(self) -> dict:
        """序列化为字典（可转JSON/RDF）"""
        return {
            "nko_id": self.nko_id,
            "ontology_id": self.ONTOLOGY_ID,
            "title": self.title,
            "analysis_type": self.analysis_type,
            "conclusion": self.conclusion,
            "author": self.author,
            "film_id": self.film_id,
            "evidence_chain": [
                {
                    "evidence_id": e.evidence_id,
                    "source_type": e.source_type,
                    "source_id": e.source_id,
                    "description": e.description,
                    "value": e.value,
                    "timestamp": e.timestamp,
                }
                for e in self.evidence_chain
            ],
            "theory_mappings": [
                {
                    "framework": tm.framework,
                    "source_concept": tm.source_concept,
                    "theory_concept": tm.theory_concept,
                    "confidence": tm.confidence,
                    "explanation": tm.explanation,
                }
                for tm in self.theory_mappings
            ],
            "data_references": [
                {
                    "ref_type": r.ref_type,
                    "ref_id": r.ref_id,
                    "ref_label": r.ref_label,
                    "context": r.context,
                }
                for r in self.data_references
            ],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "citations": self.citations,
            "cited_by": self.cited_by,
            "tags": self.tags,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> NarrativeKnowledgeObject:
        """从字典反序列化"""
        nko = cls(
            nko_id=data.get("nko_id"),
            title=data.get("title", ""),
            analysis_type=data.get("analysis_type", ""),
            conclusion=data.get("conclusion", ""),
            author=data.get("author", ""),
            film_id=data.get("film_id", ""),
        )
        nko.created_at = data.get("created_at", nko.created_at)
        nko.updated_at = data.get("updated_at", nko.updated_at)
        nko.citations = data.get("citations", [])
        nko.cited_by = data.get("cited_by", [])
        nko.tags = data.get("tags", [])
        nko.confidence = data.get("confidence", 0.0)
        nko.metadata = data.get("metadata", {})

        for ev_data in data.get("evidence_chain", []):
            nko.evidence_chain.append(Evidence(**ev_data))
        for tm_data in data.get("theory_mappings", []):
            nko.theory_mappings.append(TheoryMappingRecord(**tm_data))
        for ref_data in data.get("data_references", []):
            nko.data_references.append(DataReference(**ref_data))

        return nko

    # ---- 内部方法 ----

    def _update_timestamp(self):
        self.updated_at = datetime.now().isoformat()

    def __repr__(self) -> str:
        return (
            f"NKO(id={self.nko_id}, title={self.title!r}, "
            f"type={self.analysis_type!r}, confidence={self.confidence:.2f})"
        )


class NKOBuilder:
    """
    NKO 构建器（Builder 模式）

    提供链式API，方便逐步构建复杂的知识对象。
    """

    def __init__(self, title: str = "", analysis_type: str = "", film_id: str = ""):
        self._nko = NarrativeKnowledgeObject(
            title=title, analysis_type=analysis_type, film_id=film_id
        )

    def conclusion(self, text: str) -> NKOBuilder:
        """设置分析结论"""
        self._nko.conclusion = text
        return self

    def author(self, name: str) -> NKOBuilder:
        """设置作者"""
        self._nko.author = name
        return self

    def evidence(
        self, source_type: str, source_id: str,
        description: str, value: Any = None, timestamp: float = None,
    ) -> NKOBuilder:
        """添加证据"""
        self._nko.add_evidence_simple(
            source_type, source_id, description, value, timestamp
        )
        return self

    def theory(
        self, framework: str, source_concept: str,
        theory_concept: str, confidence: float, explanation: str = "",
    ) -> NKOBuilder:
        """添加理论映射"""
        self._nko.add_theory_mapping_simple(
            framework, source_concept, theory_concept, confidence, explanation
        )
        return self

    def reference(
        self, ref_type: str, ref_id: str, ref_label: str, context: str = "",
    ) -> NKOBuilder:
        """添加数据引用"""
        self._nko.add_reference_simple(ref_type, ref_id, ref_label, context)
        return self

    def tag(self, *tags: str) -> NKOBuilder:
        """添加标签"""
        for t in tags:
            self._nko.add_tag(t)
        return self

    def confidence(self, value: float) -> NKOBuilder:
        """设置置信度"""
        self._nko.set_confidence(value)
        return self

    def metadata(self, key: str, value: Any) -> NKOBuilder:
        """添加元数据"""
        self._nko.metadata[key] = value
        return self

    def build(self) -> NarrativeKnowledgeObject:
        """构建完成，返回NKO"""
        return self._nko
