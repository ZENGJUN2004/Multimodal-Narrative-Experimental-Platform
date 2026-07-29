"""
OpenFilmDH 概念本体 (Conceptual Ontology)
四层概念架构：L1核心理论 / L2数据概念 / L3 AI概念 / L4基础设施概念

本模块是整个平台的唯一术语来源（Single Source of Truth），
后续所有 Domain Model、Knowledge Graph、API、AI Agent 均引用此处定义。
"""

from .glossary import (
    Term, ConceptLayer, TermStatus, RelationType,
    Glossary, GLOSSARY,
    L1_CORE_TERMS, L2_DATA_TERMS, L3_AI_TERMS, L4_INFRA_TERMS,
)
from .core_concepts import (
    ConceptGraph, CONCEPT_GRAPH,
    get_concept_by_id, get_concepts_by_layer,
    get_related_concepts, trace_concept,
)

__all__ = [
    # 基础类型
    "Term", "ConceptLayer", "TermStatus", "RelationType",
    # 注册表
    "Glossary", "GLOSSARY",
    # 术语集
    "L1_CORE_TERMS", "L2_DATA_TERMS", "L3_AI_TERMS", "L4_INFRA_TERMS",
    # 概念图
    "ConceptGraph", "CONCEPT_GRAPH",
    # 查询函数
    "get_concept_by_id", "get_concepts_by_layer",
    "get_related_concepts", "trace_concept",
]
