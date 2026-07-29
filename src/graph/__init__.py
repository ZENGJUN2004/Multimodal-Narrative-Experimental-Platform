"""
Phase 3 — 叙事知识图谱 (Narrative Knowledge Graph)
================================================
对应本体术语：
  - A-003 Knowledge Graph : 以图谱形式组织电影叙事知识的结构化知识库

模块结构：
  schema.py   — 图谱本体（节点/边类型枚举，对齐 L1-L4 概念层）
  builder.py  — 图谱构建器（从 FilmObject + CPI 结果 → 完整叙事图谱）
  query.py    — 图谱查询 API（子图提取/路径查询/中心性/模式匹配）
"""

from .schema import (
    GraphNodeType,
    GraphEdgeType,
    NODE_LABELS,
    EDGE_LABELS,
)
from .builder import NarrativeGraphBuilder
from .query import NarrativeGraphQuery

__all__ = [
    "GraphNodeType",
    "GraphEdgeType",
    "NODE_LABELS",
    "EDGE_LABELS",
    "NarrativeGraphBuilder",
    "NarrativeGraphQuery",
]
