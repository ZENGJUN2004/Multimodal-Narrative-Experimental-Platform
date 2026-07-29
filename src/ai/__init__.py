"""
OpenFilmDH L3 AI 概念层 (AI Concepts Layer)
================================================

实现 Theory-aware AI 的核心能力，包括：
  - AI Agent / Research Copilot (A-001 / A-002)
  - Knowledge Graph            (A-003)
  - RAG 检索增强生成             (A-006)
  - Reasoning 推理引擎           (A-008)
  - Theory Mapping 理论映射      (G-009)

本层是连接 L2 数据概念与 L1 核心理论概念的桥梁：
  数据对象 (Shot/Scene/Event...) ──[TheoryMapper]──> 理论框架 (Narrative/Style/...)
  知识对象 (NKO) ──[KnowledgeGraph]──> 结构化知识库 ──[Reasoning]──> 新结论
  知识库 ──[RAG]──> 可溯源的分析文本

所有类均标注对应本体术语 ID（ONTOLOGY_ID 类属性），
可追溯至 src.ontology.glossary 中的术语定义。
"""

from .agent import Agent, ResearchCopilot
from .knowledge_graph import KGNode, KGEdge, KnowledgeGraph
from .theory_mapping import (
    TheoryFramework, MappingEntry, TheoryMapper,
)
from .reasoning import ReasoningEngine, ReasoningResult
from .rag import RAGEngine

__all__ = [
    # A-001 / A-002
    "Agent", "ResearchCopilot",
    # A-003
    "KGNode", "KGEdge", "KnowledgeGraph",
    # G-009
    "TheoryFramework", "MappingEntry", "TheoryMapper",
    # A-008
    "ReasoningEngine", "ReasoningResult",
    # A-006
    "RAGEngine",
]
