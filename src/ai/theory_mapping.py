"""
理论映射 (Theory Mapping)
=========================

对应本体术语：
  - G-009 Theory Mapping : 将电影数据映射到电影/叙事/风格/文化/认知理论框架

本模块是 Theory-aware AI 的核心桥接组件：
    L2 数据概念 (Shot/Scene/Event/Character/Dialogue...)
        │
        ▼  TheoryMapper.map_*()
    L1 理论框架 (NARRATIVE_THEORY / STYLE_THEORY / CULTURAL_THEORY /
                 COGNITIVE_FILM_THEORY)

映射策略：
  1. 规则映射（register_rule 注册的确定性规则）
  2. 相似度映射（基于概念关键词的词重叠相似度）
两者结果合并后按置信度排序返回 MappingEntry 列表。
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


# ============================================================
# 理论框架枚举
# ============================================================

class TheoryFramework(Enum):
    """理论框架枚举"""
    NARRATIVE_THEORY = "narrative_theory"        # 叙事理论
    STYLE_THEORY = "style_theory"                # 风格理论
    CULTURAL_THEORY = "cultural_theory"          # 文化理论
    COGNITIVE_FILM_THEORY = "cognitive_film_theory"  # 认知电影理论


# ============================================================
# 映射条目
# ============================================================

@dataclass
class MappingEntry:
    """
    理论映射条目：描述一条"数据概念 → 理论概念"的映射。

    Attributes:
        source_concept: 源数据概念标识（如 "Shot:close_up"）
        theory_framework: 目标理论框架
        theory_concept: 目标理论概念（如 "intensified emotion"）
        confidence: 映射置信度 [0,1]
        evidence: 支撑该映射的证据描述列表
    """
    source_concept: str
    theory_framework: TheoryFramework
    theory_concept: str
    confidence: float = 0.5
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_concept": self.source_concept,
            "theory_framework": self.theory_framework.value,
            "theory_concept": self.theory_concept,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
        }


# ============================================================
# 规则类型
# ============================================================

# 规则匹配函数：接收数据对象，返回 MappingEntry 列表
RuleFunc = Callable[[Any], list[MappingEntry]]


@dataclass
class MappingRule:
    """映射规则"""
    name: str                       # 规则名称
    target_type: str                # 适用的数据类型，如 "shot" / "scene" / "event"
    func: RuleFunc                  # 规则匹配函数
    priority: int = 0               # 优先级，数值越大越优先


# ============================================================
# 理论概念词典（用于相似度映射）
# ============================================================

# 每个理论框架下的代表性概念及其关键词
_THEORY_CONCEPTS: dict[TheoryFramework, list[tuple[str, list[str]]]] = {
    TheoryFramework.NARRATIVE_THEORY: [
        ("three_act_structure", ["act", "setup", "confrontation", "resolution", "三幕"]),
        ("hero_journey", ["hero", "journey", "quest", "transformation", "英雄旅程"]),
        ("narrative_arc", ["arc", "tension", "climax", "rising", "falling", "叙事弧"]),
        ("character_function", ["protagonist", "antagonist", "mentor", "character", "人物功能"]),
        ("narrative_causality", ["cause", "effect", "consequence", "因果"]),
    ],
    TheoryFramework.STYLE_THEORY: [
        ("long_take", ["long", "take", "duration", "长镜头"]),
        ("montage", ["montage", "cut", "editing", "rapid", "蒙太奇"]),
        ("close_up", ["close", "up", "intimate", "特写"]),
        ("extreme_wide_shot", ["wide", "establishing", "vast", "远景"]),
        ("chiaroscuro_lighting", ["chiaroscuro", "contrast", "shadow", "明暗"]),
        ("camera_movement", ["dolly", "tracking", "pan", "tilt", "运动镜头"]),
    ],
    TheoryFramework.CULTURAL_THEORY: [
        ("symbol", ["symbol", "metaphor", "allegory", "象征", "隐喻"]),
        ("myth", ["myth", "archetype", "ritual", "神话"]),
        ("ideology", ["ideology", "power", "class", "gender", "意识形态"]),
        ("intertextuality", ["intertext", "reference", "allusion", "互文"]),
        ("cultural_code", ["code", "convention", "culture", "文化代码"]),
    ],
    TheoryFramework.COGNITIVE_FILM_THEORY: [
        ("attention_pacing", ["attention", "pacing", "rhythm", "节奏", "注意"]),
        ("sensory_cue", ["sensory", "cue", "perception", "感官"]),
        ("emotional_arousal", ["arousal", "emotion", "intensity", "唤醒"]),
        ("cognitive_load", ["load", "complexity", "comprehension", "认知负荷"]),
        ("immersion", ["immersion", "presence", "flow", "沉浸"]),
    ],
}


# ============================================================
# G-009: TheoryMapper
# ============================================================

class TheoryMapper:
    """
    理论映射器（G-009）

    将电影数据对象（镜头、场景、事件等）映射到理论框架中的概念。
    采用"规则 + 相似度"双重策略：
      1. 规则映射：通过 register_rule 注册的确定性规则优先匹配
      2. 相似度映射：基于数据对象属性与理论概念关键词的词重叠计算

    用法：
        mapper = TheoryMapper()
        entries = mapper.map_shot({"shot_type": "close_up", "duration": 2.0})
        mapper.register_rule("close_up_rule", "shot", my_rule_func)
    """

    ONTOLOGY_ID = "G-009"

    def __init__(self, similarity_threshold: float = 0.1):
        """
        Args:
            similarity_threshold: 相似度映射的最低置信度阈值，
                                  低于此值的映射将被丢弃
        """
        self._rules: list[MappingRule] = []
        self._similarity_threshold = similarity_threshold
        # 注入默认规则
        self._register_default_rules()

    # ---------- 规则管理 ----------

    def register_rule(
        self,
        name: str,
        target_type: str,
        func: RuleFunc,
        priority: int = 0,
    ) -> None:
        """
        注册自定义映射规则。

        Args:
            name: 规则名称（唯一标识，重复注册将覆盖同名规则）
            target_type: 适用数据类型，如 "shot" / "scene" / "event"
            func: 规则函数，接收数据对象，返回 MappingEntry 列表
            priority: 优先级，数值越大越优先
        """
        # 移除同名规则
        self._rules = [r for r in self._rules if r.name != name]
        self._rules.append(MappingRule(
            name=name, target_type=target_type, func=func, priority=priority
        ))
        # 按优先级降序排序
        self._rules.sort(key=lambda r: r.priority, reverse=True)

    def list_rules(self) -> list[dict[str, Any]]:
        """列出所有已注册规则"""
        return [
            {"name": r.name, "target_type": r.target_type, "priority": r.priority}
            for r in self._rules
        ]

    # ---------- 核心映射方法 ----------

    def map_data_to_theory(
        self, data: Any, data_type: Optional[str] = None
    ) -> list[MappingEntry]:
        """
        通用映射入口：将任意数据对象映射到理论框架。

        Args:
            data: 数据对象（dict 或具备属性的对象）
            data_type: 数据类型提示；为 None 时尝试自动推断
        """
        if data_type is None:
            data_type = self._infer_data_type(data)
        if data_type == "shot":
            return self.map_shot(data)
        if data_type == "scene":
            return self.map_scene(data)
        if data_type == "event":
            return self.map_event(data)
        # 通用兜底：仅做相似度映射
        return self._similarity_mapping(data, data_type)

    def map_shot(self, shot: Any) -> list[MappingEntry]:
        """
        映射镜头数据 → 理论概念。

        Args:
            shot: 镜头对象（dict 或对象），可包含 shot_type, duration,
                  camera_movement, lighting, visual_features 等字段
        """
        entries = self._apply_rules(shot, "shot")
        # 相似度映射补充
        entries.extend(self._similarity_mapping(shot, "shot"))
        return self._deduplicate(entries)

    def map_scene(self, scene: Any) -> list[MappingEntry]:
        """
        映射场景数据 → 理论概念。

        Args:
            scene: 场景对象，可包含 location, mood, num_shots,
                  tension_level, characters 等字段
        """
        entries = self._apply_rules(scene, "scene")
        entries.extend(self._similarity_mapping(scene, "scene"))
        return self._deduplicate(entries)

    def map_event(self, event: Any) -> list[MappingEntry]:
        """
        映射事件数据 → 理论概念。

        Args:
            event: 事件对象，可包含 event_type, participants,
                  cause, effect, narrative_function 等字段
        """
        entries = self._apply_rules(event, "event")
        entries.extend(self._similarity_mapping(event, "event"))
        return self._deduplicate(entries)

    # ---------- 内部：规则应用 ----------

    def _apply_rules(self, data: Any, target_type: str) -> list[MappingEntry]:
        """应用所有匹配 target_type 的规则"""
        entries: list[MappingEntry] = []
        for rule in self._rules:
            if rule.target_type != target_type:
                continue
            try:
                result = rule.func(data)
                if result:
                    entries.extend(result)
            except Exception:
                # 规则异常不应中断整体映射
                continue
        return entries

    # ---------- 内部：相似度映射 ----------

    def _similarity_mapping(
        self, data: Any, data_type: str
    ) -> list[MappingEntry]:
        """基于关键词词重叠的相似度映射"""
        data_text = self._extract_text(data)
        if not data_text:
            return []
        data_tokens = set(_tokenize(data_text.lower()))

        entries: list[MappingEntry] = []
        # 源概念标识
        source_id = self._get_field(data, "id") or f"{data_type}:unknown"

        for framework, concepts in _THEORY_CONCEPTS.items():
            for theory_concept, keywords in concepts:
                kw_tokens = set(_tokenize(" ".join(keywords).lower()))
                if not kw_tokens:
                    continue
                overlap = len(data_tokens & kw_tokens)
                if overlap == 0:
                    continue
                # Jaccard 相似度
                sim = overlap / len(kw_tokens)
                if sim < self._similarity_threshold:
                    continue
                evidence = [f"关键词匹配: {', '.join(data_tokens & kw_tokens)}"]
                entries.append(MappingEntry(
                    source_concept=str(source_id),
                    theory_framework=framework,
                    theory_concept=theory_concept,
                    confidence=round(min(sim, 1.0), 3),
                    evidence=evidence,
                ))
        return entries

    # ---------- 内部：辅助方法 ----------

    @staticmethod
    def _infer_data_type(data: Any) -> str:
        """根据数据特征推断类型"""
        if isinstance(data, dict):
            keys = set(data.keys())
        else:
            keys = set(getattr(data, "__dict__", {}).keys())
        if {"shot_type", "duration", "camera_movement"} & keys:
            return "shot"
        if {"location", "mood", "num_shots", "scene_id"} & keys:
            return "scene"
        if {"event_type", "participants", "cause", "effect"} & keys:
            return "event"
        return "unknown"

    @staticmethod
    def _get_field(data: Any, field_name: str) -> Any:
        """从 dict 或对象中获取字段值"""
        if isinstance(data, dict):
            return data.get(field_name)
        return getattr(data, field_name, None)

    def _extract_text(self, data: Any) -> str:
        """提取数据对象中的文本信息用于相似度匹配"""
        parts: list[str] = []
        if isinstance(data, dict):
            iterable = data.items()
        elif hasattr(data, "__dict__"):
            iterable = vars(data).items()
        else:
            return str(data)
        for k, v in iterable:
            if k.startswith("_"):
                continue
            parts.append(str(k))
            parts.append(str(v))
        return " ".join(parts)

    @staticmethod
    def _deduplicate(entries: list[MappingEntry]) -> list[MappingEntry]:
        """去重：相同 (source, framework, concept) 的条目合并，取最大置信度"""
        merged: dict[tuple, MappingEntry] = {}
        for e in entries:
            key = (e.source_concept, e.theory_framework, e.theory_concept)
            if key not in merged:
                merged[key] = e
            else:
                existing = merged[key]
                # 取较大置信度，合并证据
                if e.confidence > existing.confidence:
                    existing.confidence = e.confidence
                for ev in e.evidence:
                    if ev not in existing.evidence:
                        existing.evidence.append(ev)
        # 按置信度降序排序
        return sorted(merged.values(), key=lambda e: e.confidence, reverse=True)

    # ---------- 内部：默认规则 ----------

    def _register_default_rules(self) -> None:
        """注册一批内置的确定性映射规则"""

        # ---- 镜头规则 ----
        def _shot_type_rule(shot: Any) -> list[MappingEntry]:
            shot_type = TheoryMapper._get_field(shot, "shot_type") or ""
            sid = TheoryMapper._get_field(shot, "id") or "shot:unknown"
            st = str(shot_type).lower()
            entries: list[MappingEntry] = []
            if "close" in st and "up" in st:
                entries.append(MappingEntry(
                    source_concept=str(sid),
                    theory_framework=TheoryFramework.STYLE_THEORY,
                    theory_concept="close_up",
                    confidence=0.95,
                    evidence=[f"shot_type={shot_type}"],
                ))
                entries.append(MappingEntry(
                    source_concept=str(sid),
                    theory_framework=TheoryFramework.COGNITIVE_FILM_THEORY,
                    theory_concept="emotional_arousal",
                    confidence=0.7,
                    evidence=["特写镜头通常强化情感唤醒"],
                ))
            if "wide" in st or "establishing" in st:
                entries.append(MappingEntry(
                    source_concept=str(sid),
                    theory_framework=TheoryFramework.STYLE_THEORY,
                    theory_concept="extreme_wide_shot",
                    confidence=0.9,
                    evidence=[f"shot_type={shot_type}"],
                ))
            return entries

        def _duration_rule(shot: Any) -> list[MappingEntry]:
            duration = TheoryMapper._get_field(shot, "duration")
            sid = TheoryMapper._get_field(shot, "id") or "shot:unknown"
            if duration is None:
                return []
            try:
                d = float(duration)
            except (TypeError, ValueError):
                return []
            entries: list[MappingEntry] = []
            if d >= 15.0:
                entries.append(MappingEntry(
                    source_concept=str(sid),
                    theory_framework=TheoryFramework.STYLE_THEORY,
                    theory_concept="long_take",
                    confidence=0.85,
                    evidence=[f"duration={d}s >= 15s"],
                ))
                entries.append(MappingEntry(
                    source_concept=str(sid),
                    theory_framework=TheoryFramework.COGNITIVE_FILM_THEORY,
                    theory_concept="immersion",
                    confidence=0.65,
                    evidence=["长镜头增强沉浸感"],
                ))
            if d <= 1.0:
                entries.append(MappingEntry(
                    source_concept=str(sid),
                    theory_framework=TheoryFramework.STYLE_THEORY,
                    theory_concept="montage",
                    confidence=0.7,
                    evidence=[f"duration={d}s <= 1s 短促剪辑"],
                ))
            return entries

        # ---- 场景规则 ----
        def _tension_rule(scene: Any) -> list[MappingEntry]:
            tension = TheoryMapper._get_field(scene, "tension_level")
            sid = TheoryMapper._get_field(scene, "id") or "scene:unknown"
            if tension is None:
                return []
            try:
                t = float(tension)
            except (TypeError, ValueError):
                return []
            entries: list[MappingEntry] = []
            if t >= 0.7:
                entries.append(MappingEntry(
                    source_concept=str(sid),
                    theory_framework=TheoryFramework.NARRATIVE_THEORY,
                    theory_concept="narrative_arc",
                    confidence=0.8,
                    evidence=[f"tension_level={t} 高张力，接近高潮"],
                ))
                entries.append(MappingEntry(
                    source_concept=str(sid),
                    theory_framework=TheoryFramework.COGNITIVE_FILM_THEORY,
                    theory_concept="emotional_arousal",
                    confidence=0.75,
                    evidence=[f"tension_level={t} 高唤醒"],
                ))
            return entries

        # ---- 事件规则 ----
        def _causality_rule(event: Any) -> list[MappingEntry]:
            cause = TheoryMapper._get_field(event, "cause")
            effect = TheoryMapper._get_field(event, "effect")
            sid = TheoryMapper._get_field(event, "id") or "event:unknown"
            if cause and effect:
                return [MappingEntry(
                    source_concept=str(sid),
                    theory_framework=TheoryFramework.NARRATIVE_THEORY,
                    theory_concept="narrative_causality",
                    confidence=0.9,
                    evidence=[f"cause={cause} → effect={effect}"],
                )]
            return []

        def _event_function_rule(event: Any) -> list[MappingEntry]:
            func = TheoryMapper._get_field(event, "narrative_function") or ""
            sid = TheoryMapper._get_field(event, "id") or "event:unknown"
            f = str(func).lower()
            entries: list[MappingEntry] = []
            if "climax" in f:
                entries.append(MappingEntry(
                    source_concept=str(sid),
                    theory_framework=TheoryFramework.NARRATIVE_THEORY,
                    theory_concept="narrative_arc",
                    confidence=0.88,
                    evidence=[f"narrative_function={func}"],
                ))
            if any(k in f for k in ("symbol", "metaphor", "allegory")):
                entries.append(MappingEntry(
                    source_concept=str(sid),
                    theory_framework=TheoryFramework.CULTURAL_THEORY,
                    theory_concept="symbol",
                    confidence=0.82,
                    evidence=[f"narrative_function={func} 含符号意味"],
                ))
            return entries

        self.register_rule("shot_type_rule", "shot", _shot_type_rule, priority=10)
        self.register_rule("duration_rule", "shot", _duration_rule, priority=8)
        self.register_rule("tension_rule", "scene", _tension_rule, priority=10)
        self.register_rule("causality_rule", "event", _causality_rule, priority=10)
        self.register_rule("event_function_rule", "event", _event_function_rule, priority=8)

    # ---------- 元信息 ----------

    def describe(self) -> dict[str, Any]:
        """返回映射器元信息"""
        return {
            "ontology_id": self.ONTOLOGY_ID,
            "rule_count": len(self._rules),
            "theory_frameworks": [tf.value for tf in TheoryFramework],
            "similarity_threshold": self._similarity_threshold,
        }


# ============================================================
# 辅助函数
# ============================================================

def _tokenize(text: str) -> list[str]:
    """简易分词：按空格与标点切分，过滤空串"""
    return [t for t in re.split(r"[\s_,，。、;；:：()（）\-]+", text) if t]
