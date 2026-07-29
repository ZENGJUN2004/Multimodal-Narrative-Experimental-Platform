"""
推理引擎 (Reasoning Engine)
===========================

对应本体术语：
  - A-008 Reasoning : 基于已有知识和规则，通过演绎、归纳、因果推断推导新结论

本模块以知识图谱（A-003）为输入，提供三种推理能力：
  - deduce()           : 演绎推理——基于规则与已知事实推出必然结论
  - induce()           : 归纳推理——从多个实例中概括出一般性规律
  - find_causal_chain(): 因果链查找——在图谱中追溯因果关系路径
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

from .knowledge_graph import KnowledgeGraph, KGNode, KGEdge


# ============================================================
# 推理结果
# ============================================================

@dataclass
class ReasoningResult:
    """
    推理结果

    Attributes:
        reasoning_type: 推理类型 ("deduction" / "induction" / "causal_chain")
        conclusions: 结论列表，每项为 dict
        confidence: 整体置信度 [0,1]
        evidence: 证据/推理过程描述
    """
    reasoning_type: str
    conclusions: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.5
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reasoning_type": self.reasoning_type,
            "conclusions": list(self.conclusions),
            "confidence": self.confidence,
            "evidence": list(self.evidence),
        }


# ============================================================
# 演绎规则
# ============================================================

@dataclass
class DeductionRule:
    """
    演绎规则：IF premises THEN conclusion

    Attributes:
        name: 规则名称
        premises: 前提条件列表，每项为 (node_type, property_key, expected_value)
        conclusion: 结论，包含 theory_concept 与描述
        confidence: 规则置信度
    """
    name: str
    premises: list[tuple[str, str, Any]]
    conclusion: dict[str, Any]
    confidence: float = 0.8


# ============================================================
# A-008: ReasoningEngine
# ============================================================

class ReasoningEngine:
    """
    推理引擎（A-008）

    接收知识图谱作为输入，产出推理结果。

    用法：
        engine = ReasoningEngine(kg)
        result = engine.deduce()
        induced = engine.induce(node_type="event", target_property="narrative_function")
        chain = engine.find_causal_chain("event_1", "event_5")
    """

    ONTOLOGY_ID = "A-008"

    # 视为因果关系的边类型
    CAUSAL_EDGE_TYPES = {"causes", "leads_to", "results_in", "trigger"}

    def __init__(self, knowledge_graph: Optional[KnowledgeGraph] = None):
        self._kg = knowledge_graph or KnowledgeGraph()
        self._deduction_rules: list[DeductionRule] = []
        self._register_default_rules()

    # ---------- 图谱管理 ----------

    def set_graph(self, kg: KnowledgeGraph) -> None:
        """设置/替换推理所基于的知识图谱"""
        self._kg = kg

    @property
    def graph(self) -> KnowledgeGraph:
        return self._kg

    # ---------- 演绎推理 ----------

    def register_deduction_rule(self, rule: DeductionRule) -> None:
        """注册一条演绎规则"""
        self._deduction_rules.append(rule)

    def deduce(self, rules: Optional[list[DeductionRule]] = None) -> ReasoningResult:
        """
        演绎推理：遍历图谱节点，对每条规则检查前提是否满足，
        满足则产出结论。

        Args:
            rules: 自定义规则列表；为 None 时使用已注册的默认规则
        """
        rules = rules if rules is not None else self._deduction_rules
        conclusions: list[dict[str, Any]] = []
        evidence: list[str] = []

        for rule in rules:
            matched_nodes: list[KGNode] = []
            # 检查每个节点是否满足所有前提
            for node in self._kg.nodes():
                if self._match_premises(node, rule.premises):
                    matched_nodes.append(node)

            if matched_nodes:
                conclusion = dict(rule.conclusion)
                conclusion["matched_count"] = len(matched_nodes)
                conclusion["rule_name"] = rule.name
                conclusion["matched_node_ids"] = [n.id for n in matched_nodes]
                conclusions.append(conclusion)
                evidence.append(
                    f"规则「{rule.name}」匹配到 {len(matched_nodes)} 个节点，"
                    f"推出结论：{conclusion.get('theory_concept', '')}"
                )

        confidence = (
            max((c.get("confidence", 0.5) for c in conclusions), default=0.0)
            if conclusions else 0.0
        )
        return ReasoningResult(
            reasoning_type="deduction",
            conclusions=conclusions,
            confidence=confidence,
            evidence=evidence,
        )

    # ---------- 归纳推理 ----------

    def induce(
        self,
        node_type: str,
        target_property: str,
        min_support: int = 2,
    ) -> ReasoningResult:
        """
        归纳推理：从同一类型的多个节点中，统计某属性的取值分布，
        概括出一般性规律（频次 >= min_support 的取值视为规律）。

        Args:
            node_type: 目标节点类型，如 "event"
            target_property: 要归纳的属性键，如 "narrative_function"
            min_support: 最小支持度（出现次数）
        """
        nodes = self._kg.query(node_type=node_type)
        value_counts: dict[Any, list[str]] = {}

        for node in nodes:
            val = node.properties.get(target_property)
            if val is None:
                continue
            key = str(val)
            value_counts.setdefault(key, []).append(node.id)

        conclusions: list[dict[str, Any]] = []
        evidence: list[str] = []
        total = sum(len(ids) for ids in value_counts.values())

        for val, ids in sorted(value_counts.items(), key=lambda x: -len(x[1])):
            support = len(ids)
            if support < min_support:
                continue
            confidence = support / total if total else 0.0
            conclusions.append({
                "property": target_property,
                "value": val,
                "support": support,
                "confidence": round(confidence, 3),
                "node_ids": ids,
                "pattern": f"在 {node_type} 中，{target_property}={val} 出现 {support} 次",
            })
            evidence.append(
                f"归纳发现：{target_property}={val} 在 {support}/{total} 个 "
                f"{node_type} 节点中出现（置信度 {confidence:.2f}）"
            )

        overall_conf = max((c["confidence"] for c in conclusions), default=0.0)
        return ReasoningResult(
            reasoning_type="induction",
            conclusions=conclusions,
            confidence=overall_conf,
            evidence=evidence,
        )

    # ---------- 因果链查找 ----------

    def find_causal_chain(
        self,
        source: str,
        target: str,
        max_depth: int = 10,
    ) -> ReasoningResult:
        """
        因果链查找：在图谱中沿因果关系边追溯从 source 到 target 的因果路径。

        Args:
            source: 起因节点 id
            target: 结果节点 id
            max_depth: 最大链长
        Returns:
            ReasoningResult，conclusions 中每项为一条因果路径（节点 id 序列）
        """
        if self._kg.get_node(source) is None or self._kg.get_node(target) is None:
            return ReasoningResult(
                reasoning_type="causal_chain",
                conclusions=[],
                confidence=0.0,
                evidence=["起点或终点节点不存在"],
            )

        paths: list[list[str]] = []
        stack: list[tuple[str, list[str]]] = [(source, [source])]
        visited_global: set[tuple[str, ...]] = set()

        while stack:
            current, path = stack.pop()
            if len(path) - 1 >= max_depth:
                continue
            # 沿因果边扩展
            for neighbor, edge in self._kg.get_neighbors(current, direction="out"):
                if edge.edge_type not in self.CAUSAL_EDGE_TYPES:
                    continue
                if neighbor.id in path:
                    continue  # 避免环路
                new_path = path + [neighbor.id]
                path_key = tuple(new_path)
                if path_key in visited_global:
                    continue
                visited_global.add(path_key)
                if neighbor.id == target:
                    paths.append(new_path)
                else:
                    stack.append((neighbor.id, new_path))

        conclusions: list[dict[str, Any]] = []
        evidence: list[str] = []
        for i, p in enumerate(paths, 1):
            conclusions.append({
                "chain_index": i,
                "path": p,
                "length": len(p) - 1,
                "node_labels": [
                    self._kg.get_node(nid).label if self._kg.get_node(nid) else nid
                    for nid in p
                ],
            })
            evidence.append(f"因果链 {i}: {' → '.join(p)}")

        # 置信度：路径越短越可信；无路径则 0
        if paths:
            min_len = min(len(p) for p in paths)
            confidence = max(0.1, 1.0 - (min_len - 1) / max(max_depth, 1))
        else:
            confidence = 0.0

        return ReasoningResult(
            reasoning_type="causal_chain",
            conclusions=conclusions,
            confidence=round(confidence, 3),
            evidence=evidence or [f"未找到 {source} → {target} 的因果链"],
        )

    # ---------- 内部：前提匹配 ----------

    @staticmethod
    def _match_premises(
        node: KGNode, premises: list[tuple[str, str, Any]]
    ) -> bool:
        """检查节点是否满足所有前提条件"""
        for p_type, p_key, p_val in premises:
            if node.node_type != p_type:
                return False
            if node.properties.get(p_key) != p_val:
                return False
        return True

    # ---------- 内部：默认规则 ----------

    def _register_default_rules(self) -> None:
        """注册一批内置演绎规则"""
        # 规则1：高张力场景 → 接近叙事高潮
        self.register_deduction_rule(DeductionRule(
            name="high_tension_implies_climax",
            premises=[("scene", "tension_level", "high")],
            conclusion={
                "theory_concept": "narrative_climax",
                "description": "高张力场景通常对应叙事高潮",
                "theory_framework": "narrative_theory",
            },
            confidence=0.85,
        ))
        # 规则2：长镜头 → 沉浸式风格
        self.register_deduction_rule(DeductionRule(
            name="long_take_implies_immersion",
            premises=[("shot", "is_long_take", True)],
            conclusion={
                "theory_concept": "immersion_style",
                "description": "长镜头倾向营造沉浸式风格",
                "theory_framework": "style_theory",
            },
            confidence=0.8,
        ))
        # 规则3：含因果的事件 → 叙事因果性
        self.register_deduction_rule(DeductionRule(
            name="causal_event_implies_narrativity",
            premises=[("event", "has_cause", True)],
            conclusion={
                "theory_concept": "narrative_causality",
                "description": "具备因果关系的事件构成叙事因果链",
                "theory_framework": "narrative_theory",
            },
            confidence=0.9,
        ))

    # ---------- 元信息 ----------

    def describe(self) -> dict[str, Any]:
        return {
            "ontology_id": self.ONTOLOGY_ID,
            "graph_nodes": self._kg.node_count,
            "graph_edges": self._kg.edge_count,
            "deduction_rules": len(self._deduction_rules),
            "causal_edge_types": list(self.CAUSAL_EDGE_TYPES),
        }
