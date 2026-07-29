"""
L2 数据概念层 (Domain Module)

对应本体术语 D-001 ~ D-010 的十个核心数据模型。
所有模型继承自 DomainModel 基类，通过 ONTOLOGY_ID
与 L1 概念本体建立映射，实现数据与理论的统一追溯。

模型层级关系：
  FilmObject (D-001)
    ├── Shot (D-002)
    ├── Scene (D-003) → Shot
    ├── Sequence (D-004) → Scene
    ├── Character (D-005)
    └── Dialogue (D-006)

  Event (D-007)
    └── NarrativeUnit (D-008) → Event
          └── NarrativeArc (D-009) → NarrativeUnit
                └── NarrativePattern (D-010) → NarrativeArc
"""

from .models import (
    DomainModel,
    FilmObject,
    Shot,
    Scene,
    Sequence,
    Character,
    Dialogue,
    Event,
    NarrativeUnit,
    NarrativeArc,
    NarrativePattern,
)

__all__ = [
    "DomainModel",
    "FilmObject",
    "Shot",
    "Scene",
    "Sequence",
    "Character",
    "Dialogue",
    "Event",
    "NarrativeUnit",
    "NarrativeArc",
    "NarrativePattern",
]
