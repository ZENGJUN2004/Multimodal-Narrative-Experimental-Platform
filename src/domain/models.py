"""
L2 数据概念层 (Domain Models)
对应本体术语 D-001 ~ D-010

所有数据模型继承自 DomainModel 基类，
通过 ONTOLOGY_ID 类属性与 L1 概念本体建立映射关系，
实现数据模型与理论概念的统一追溯。

每个模型提供 to_dict() / from_dict() 方法用于序列化与反序列化，
支持 JSON 等格式的持久化存储与交换。
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, TypeVar, get_type_hints, get_origin, get_args

from src.ontology import GLOSSARY

T = TypeVar('T', bound='DomainModel')


# ============================================================
# 领域模型基类
# ============================================================

class DomainModel:
    """
    领域模型基类

    提供统一的序列化/反序列化能力，并通过 ONTOLOGY_ID
    与 L1 概念本体（Glossary）建立双向追溯关系。

    子类需：
    1. 使用 @dataclass 装饰
    2. 设置 ONTOLOGY_ID 类属性（如 "D-002"）
    """

    ONTOLOGY_ID = ""

    @property
    def term(self):
        """从本体注册表中获取对应的术语对象"""
        return GLOSSARY.get(self.ONTOLOGY_ID)

    @property
    def term_name(self) -> str:
        """本体术语中文名（用于展示）"""
        t = self.term
        return t.zh_name if t else self.ONTOLOGY_ID

    def to_dict(self) -> dict:
        """
        将模型序列化为字典

        支持嵌套领域模型的递归序列化，
        输出结果可直接转为 JSON 存储。
        """
        result: dict[str, Any] = {"ontology_id": self.ONTOLOGY_ID}
        for f in dataclasses.fields(self):
            val = getattr(self, f.name)
            if isinstance(val, list):
                result[f.name] = [
                    item.to_dict() if isinstance(item, DomainModel) else item
                    for item in val
                ]
            elif isinstance(val, dict):
                result[f.name] = dict(val)
            elif isinstance(val, DomainModel):
                result[f.name] = val.to_dict()
            else:
                result[f.name] = val
        return result

    @classmethod
    def from_dict(cls: type[T], data: dict) -> T:
        """
        从字典反序列化为模型实例

        支持嵌套领域模型的递归反序列化，
        自动跳过 ontology_id 等非字段键。
        """
        hints = get_type_hints(cls)
        field_names = {f.name for f in dataclasses.fields(cls)}
        kwargs: dict[str, Any] = {}
        for key, val in data.items():
            if key not in field_names:
                continue  # 跳过非字段键（如 ontology_id）
            if val is None:
                kwargs[key] = None
                continue
            hint = hints.get(key)
            origin = get_origin(hint)
            args = get_args(hint)
            if origin is list and args:
                item_type = args[0]
                if isinstance(item_type, type) and issubclass(item_type, DomainModel):
                    kwargs[key] = [item_type.from_dict(item) for item in val]
                else:
                    kwargs[key] = list(val)
            else:
                kwargs[key] = val
        return cls(**kwargs)


# ============================================================
# D-001 电影对象 (Film Object)
# ============================================================

@dataclass
class FilmObject(DomainModel):
    """
    电影对象 (D-001)

    一部电影的完整数字对象，包含元数据、音视频数据
    及所有衍生分析数据（镜头、场景、人物、对白等）。
    """

    ONTOLOGY_ID = "D-001"

    film_id: str                                              # 电影唯一标识
    title: str                                                # 电影标题
    director: str                                             # 导演
    year: int                                                 # 上映年份
    duration: float                                           # 电影总时长（秒）
    genre: list[str] = field(default_factory=list)            # 类型（如剧情、科幻）
    country: str = ""                                         # 制片国家
    language: str = ""                                        # 对白语言
    shots: list[Shot] = field(default_factory=list)           # 镜头列表
    scenes: list[Scene] = field(default_factory=list)         # 场景列表
    sequences: list[Sequence] = field(default_factory=list)   # 段落列表
    characters: list[Character] = field(default_factory=list) # 人物列表
    dialogues: list[Dialogue] = field(default_factory=list)   # 对白列表

    def add_shot(self, shot: Shot) -> None:
        """添加镜头到电影对象"""
        self.shots.append(shot)

    def add_scene(self, scene: Scene) -> None:
        """添加场景到电影对象"""
        self.scenes.append(scene)

    def add_character(self, character: Character) -> None:
        """添加人物到电影对象"""
        self.characters.append(character)

    def add_dialogue(self, dialogue: Dialogue) -> None:
        """添加对白到电影对象"""
        self.dialogues.append(dialogue)


# ============================================================
# D-002 镜头 (Shot)
# ============================================================

@dataclass
class Shot(DomainModel):
    """
    镜头 (D-002)

    摄影机从开机到关机所记录的连续画面，
    是电影最基本的构成单元。
    """

    ONTOLOGY_ID = "D-002"

    shot_id: str                                  # 镜头唯一标识
    start_time: float                             # 起始时间码（秒）
    end_time: float                               # 结束时间码（秒）
    frame_count: int                              # 总帧数
    visual_features: dict = field(default_factory=dict)  # 视觉特征字典

    @property
    def duration(self) -> float:
        """镜头时长（秒）= 结束时间 - 起始时间"""
        return self.end_time - self.start_time


# ============================================================
# D-003 场景 (Scene)
# ============================================================

@dataclass
class Scene(DomainModel):
    """
    场景 (D-003)

    由一组连续镜头构成、发生在同一时空内的叙事单元。
    """

    ONTOLOGY_ID = "D-003"

    scene_id: str                                       # 场景唯一标识
    shots: list[Shot] = field(default_factory=list)     # 包含的镜头列表
    location: str = ""                                  # 场景地点
    time_of_day: str = ""                               # 时段（如日景、夜景）
    characters: list[str] = field(default_factory=list) # 出场人物ID列表

    @property
    def shot_count(self) -> int:
        """场景中包含的镜头数量"""
        return len(self.shots)


# ============================================================
# D-004 段落 (Sequence)
# ============================================================

@dataclass
class Sequence(DomainModel):
    """
    段落 (D-004)

    由多个场景构成的、具有完整叙事功能的较大叙事段落。
    """

    ONTOLOGY_ID = "D-004"

    sequence_id: str                                       # 段落唯一标识
    scenes: list[Scene] = field(default_factory=list)      # 包含的场景列表
    narrative_function: str = ""                           # 叙事功能（如铺垫、高潮）
    theme: str = ""                                        # 主题


# ============================================================
# D-005 人物 (Character)
# ============================================================

@dataclass
class Character(DomainModel):
    """
    人物 (D-005)

    电影中出现的角色，包含其身份、关系、行为和叙事功能等信息。
    """

    ONTOLOGY_ID = "D-005"

    character_id: str                                      # 人物唯一标识
    name: str                                              # 人物名称
    role: str = ""                                         # 角色类型（如主角、配角）
    description: str = ""                                  # 人物描述
    appearances: list[str] = field(default_factory=list)   # 出场场景ID列表


# ============================================================
# D-006 对白 (Dialogue)
# ============================================================

@dataclass
class Dialogue(DomainModel):
    """
    对白 (D-006)

    电影中角色所说的台词，包含说话者、内容、时间及情感信息。
    """

    ONTOLOGY_ID = "D-006"

    dialogue_id: str        # 对白唯一标识
    speaker_id: str         # 说话者人物ID
    text: str               # 台词内容
    start_time: float       # 起始时间码（秒）
    end_time: float         # 结束时间码（秒）
    emotion: str = ""       # 情感标签


# ============================================================
# D-007 事件 (Event)
# ============================================================

@dataclass
class Event(DomainModel):
    """
    事件 (D-007)

    电影叙事中发生的有意义的行为或变化，
    是叙事结构的基本构件。
    """

    ONTOLOGY_ID = "D-007"

    event_id: str                                          # 事件唯一标识
    event_type: str                                        # 事件类型（如动作、对话、转折）
    description: str                                       # 事件描述
    participants: list[str] = field(default_factory=list)  # 参与者人物ID列表
    timestamp: float = 0.0                                 # 事件发生时间码（秒）
    cause: str = ""                                        # 事件原因


# ============================================================
# D-008 叙事单元 (Narrative Unit)
# ============================================================

@dataclass
class NarrativeUnit(DomainModel):
    """
    叙事单元 (D-008)

    由一组相关事件构成的、具有相对独立叙事意义的最小分析单元。
    """

    ONTOLOGY_ID = "D-008"

    unit_id: str                                           # 叙事单元唯一标识
    events: list[Event] = field(default_factory=list)      # 包含的事件列表
    narrative_function: str = ""                           # 叙事功能
    location: str = ""                                     # 发生地点


# ============================================================
# D-009 叙事弧 (Narrative Arc)
# ============================================================

@dataclass
class NarrativeArc(DomainModel):
    """
    叙事弧 (D-009)

    贯穿电影或段落的叙事发展轨迹，
    包含张力变化、情感走向和主题演进。
    """

    ONTOLOGY_ID = "D-009"

    arc_id: str                                                  # 叙事弧唯一标识
    units: list[NarrativeUnit] = field(default_factory=list)     # 包含的叙事单元列表
    tension_curve: list[float] = field(default_factory=list)     # 张力曲线（各采样点张力值）
    emotional_trajectory: list[float] = field(default_factory=list)  # 情感轨迹（各采样点情感值）


# ============================================================
# D-010 叙事模式 (Narrative Pattern)
# ============================================================

@dataclass
class NarrativePattern(DomainModel):
    """
    叙事模式 (D-010)

    在多部电影中反复出现的叙事结构或策略，
    可被识别、比较和理论化。
    """

    ONTOLOGY_ID = "D-010"

    pattern_id: str                                              # 模式唯一标识
    pattern_type: str                                            # 模式类型（如三幕式、英雄之旅）
    description: str = ""                                        # 模式描述
    matched_arcs: list[NarrativeArc] = field(default_factory=list)  # 匹配的叙事弧列表


# ============================================================
# 模块导出
# ============================================================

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
