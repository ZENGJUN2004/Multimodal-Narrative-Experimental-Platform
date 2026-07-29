"""
图谱本体 (Graph Schema)
======================
定义叙事知识图谱的节点类型和边类型枚举，
对齐 OpenFilmDH 四层概念架构（L1-L4）。

节点类型：
  - film / scene / shot   : L2 数据概念层 (D-001/D-003/D-002)
  - character / dialogue  : L2 数据概念层 (D-005/D-006)
  - nko                   : G-008 叙事知识对象
  - theory_concept        : G-009 理论映射目标
  - counterpoint_result  : Phase 2 CPI 分析结果
  - conflict_zone / rhythm_evolution / narrative_arc_point : Phase 3 动态维度
"""

from enum import Enum


class GraphNodeType(str, Enum):
    """叙事知识图谱节点类型"""

    # —— L2 数据概念层 ——
    FILM = "film"                       # D-001 电影对象
    SCENE = "scene"                     # D-003 场景
    SHOT = "shot"                       # D-002 镜头
    CHARACTER = "character"             # D-005 人物
    DIALOGUE = "dialogue"               # D-006 对白

    # —— G-008 叙事知识对象 ——
    NKO = "nko"                         # 叙事知识对象
    DATA_REF = "data_reference"         # 数据引用节点

    # —— G-009 理论映射 ——
    THEORY_CONCEPT = "theory_concept"   # 理论概念

    # —— Phase 2 CPI ——
    COUNTERPOINT_RESULT = "counterpoint_result"  # CPI 分析结果

    # ================================================================
    # Phase 3 动态叙事图谱（Dynamic Story Graph）新增节点类型
    # ================================================================

    # 高频冲突区（CPI ≥ 阈值的连续时间片）
    CONFLICT_ZONE = "conflict_zone"

    # 节奏演变弧线节点：每个 Scene/Sequence 的剪辑节奏状态
    RHYTHM_EVOLUTION = "rhythm_evolution"

    # 叙事弧线关键节点（Setup / RisingAction / Climax / FallingAction / Resolution）
    NARRATIVE_ARC_POINT = "narrative_arc_point"

    # 情感轨迹采样点（逐 Scene/Shot 采样 VA 坐标）
    EMOTION_SAMPLE = "emotion_sample"

    # —— 本体元节点 ——
    ONTOLOGY_TERM = "ontology_term"     # L1 本体术语引用


class GraphEdgeType(str, Enum):
    """叙事知识图谱边类型"""

    # —— 层级结构 ——
    PART_OF = "part_of"                 # A part_of B（A 是 B 的一部分）
    CONTAINS = "contains"               # A contains B（A 包含 B）

    # —— 时间/叙事结构 ——
    TEMPORAL_NEXT = "temporal_next"     # 时间顺序：A 之后 B
    CAUSAL_LINK = "causal_link"         # 因果：A 导致 B
    EMOTIONAL_TRAJECTORY = "emotional_trajectory"  # 情感轨迹

    # —— 音画对位（Phase 2） ——
    COUNTERPOINT_PAIR = "counterpoint_pair"  # 音画对位配对
    CPI_ANCHOR_VISUAL = "cpi_anchor_visual"  # CPI 视觉锚点关联
    CPI_ANCHOR_AUDIO = "cpi_anchor_audio"    # CPI 音频锚点关联

    # —— 知识关联 ——
    REFERENCES = "references"           # NKO 引用数据
    CITES = "cites"                     # NKO 引用其他 NKO
    MAPS_TO = "maps_to"                 # NKO 映射到理论概念

    # —— 人物关系 ——
    APPEARS_IN = "appears_in"           # 人物出现在场景中
    SPEAKS_IN = "speaks_in"             # 人物在场景中有对白

    # ================================================================
    # Phase 3 动态叙事图谱新增边类型
    # ================================================================

    # 冲突区包含：冲突区 → 包含的镜头（双向）
    ZONE_CONTAINS = "zone_contains"     # 冲突区 contains shot
    PART_OF_ZONE = "part_of_zone"       # shot part_of 冲突区

    # 节奏演变：逐 Scene/Shot 串成弧线
    RHYTHM_FOLLOWS = "rhythm_follows"   # R(n+1) follows R(n)
    RHYTHM_OF = "rhythm_of"             # rhythm_evolution of scene

    # 叙事弧线节点：Rising Action → Climax 等
    ARC_FOLLOWS = "arc_follows"
    ARC_PART_OF_FILM = "arc_part_of_film"
    ARC_COVERS_SCENE = "arc_covers_scene"

    # 情感采样点：连接前后 + 归属场景
    EMOTION_FOLLOWS = "emotion_follows"
    EMOTION_OF = "emotion_of"           # emotion sample of shot/scene


# —— 节点类型中文标签 ——
NODE_LABELS: dict[GraphNodeType, str] = {
    GraphNodeType.FILM: "电影",
    GraphNodeType.SCENE: "场景",
    GraphNodeType.SHOT: "镜头",
    GraphNodeType.CHARACTER: "人物",
    GraphNodeType.DIALOGUE: "对白",
    GraphNodeType.NKO: "叙事知识对象",
    GraphNodeType.DATA_REF: "数据引用",
    GraphNodeType.THEORY_CONCEPT: "理论概念",
    GraphNodeType.COUNTERPOINT_RESULT: "音画对位分析",
    # Phase 3 动态节点
    GraphNodeType.CONFLICT_ZONE: "高频冲突区",
    GraphNodeType.RHYTHM_EVOLUTION: "节奏演变点",
    GraphNodeType.NARRATIVE_ARC_POINT: "叙事弧线关键点",
    GraphNodeType.EMOTION_SAMPLE: "情感采样点",
    GraphNodeType.ONTOLOGY_TERM: "本体术语",
}

# —— 边类型中文标签 ——
EDGE_LABELS: dict[GraphEdgeType, str] = {
    GraphEdgeType.PART_OF: "属于",
    GraphEdgeType.CONTAINS: "包含",
    GraphEdgeType.TEMPORAL_NEXT: "时间上先于",
    GraphEdgeType.CAUSAL_LINK: "导致",
    GraphEdgeType.EMOTIONAL_TRAJECTORY: "情感延续",
    GraphEdgeType.COUNTERPOINT_PAIR: "音画对位",
    GraphEdgeType.CPI_ANCHOR_VISUAL: "匹配视觉锚点",
    GraphEdgeType.CPI_ANCHOR_AUDIO: "匹配音频锚点",
    GraphEdgeType.REFERENCES: "引用",
    GraphEdgeType.CITES: "引用",
    GraphEdgeType.MAPS_TO: "映射到",
    GraphEdgeType.APPEARS_IN: "出现在",
    GraphEdgeType.SPEAKS_IN: "在...中对白",
    # Phase 3 动态边
    GraphEdgeType.ZONE_CONTAINS: "冲突区包含",
    GraphEdgeType.PART_OF_ZONE: "属于冲突区",
    GraphEdgeType.RHYTHM_FOLLOWS: "节奏后继",
    GraphEdgeType.RHYTHM_OF: "节奏归属",
    GraphEdgeType.ARC_FOLLOWS: "弧线后继",
    GraphEdgeType.ARC_PART_OF_FILM: "弧线归属电影",
    GraphEdgeType.ARC_COVERS_SCENE: "弧线覆盖场景",
    GraphEdgeType.EMOTION_FOLLOWS: "情感后继",
    GraphEdgeType.EMOTION_OF: "情感归属",
}
