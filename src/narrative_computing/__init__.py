"""
Narrative Computing 核心层
================================================
三大原创概念的实现：

  G-008  Narrative Knowledge Object (NKO)  — 叙事知识对象
  G-004  Knowledge Production Lifecycle     — 知识生产生命周期
  G-010  Narrative Computing Engine          — 叙事计算引擎

本层是 OpenFilmDH 四层架构的集成层：
  L1 本体 → L2 数据 → L3 AI → L4 基础设施
  全部汇聚至此，形成完整的叙事计算能力。
"""

from .nko import NarrativeKnowledgeObject, NKOBuilder
from .kpl import KPLStage, KnowledgeProductionLifecycle
from .engine import NarrativeComputingEngine

__all__ = [
    # G-008
    "NarrativeKnowledgeObject", "NKOBuilder",
    # G-004
    "KPLStage", "KnowledgeProductionLifecycle",
    # G-010
    "NarrativeComputingEngine",
]
