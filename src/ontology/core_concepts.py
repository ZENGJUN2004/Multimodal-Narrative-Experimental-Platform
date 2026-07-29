"""
概念图 (Concept Graph)
构建术语间的有向图，支持关系遍历、依赖追踪和层级查询。

这是 DDD + Ontology 建模体系的核心：每个数据字段、API、AI Agent
都可追溯到此处的概念定义，实现理论、数据与工程的一致性。
"""

from __future__ import annotations
from collections import defaultdict, deque
from typing import Optional

from .glossary import (
    GLOSSARY, Term, ConceptLayer, RelationType,
    L1_CORE_TERMS, L2_DATA_TERMS, L3_AI_TERMS, L4_INFRA_TERMS,
)


class ConceptGraph:
    """
    概念关系图

    将 Glossary 中所有术语及其关系构建为有向图，
    支持图遍历、依赖分析、层级查询等操作。
    """

    def __init__(self, glossary: Glossary = None):
        self.glossary = glossary or GLOSSARY
        self._adjacency: dict[str, list[tuple[str, RelationType]]] = defaultdict(list)
        self._reverse: dict[str, list[tuple[str, RelationType]]] = defaultdict(list)
        self._build_graph()

    def _build_graph(self):
        for term in self.glossary.all_terms():
            for target_id, rel_type in term.relations:
                self._adjacency[term.term_id].append((target_id, rel_type))
                # 反向边用逆关系
                reverse_map = {
                    RelationType.CONTAINS: RelationType.PART_OF,
                    RelationType.PART_OF: RelationType.CONTAINS,
                    RelationType.IMPLEMENTS: RelationType.ENABLES,
                    RelationType.ENABLES: RelationType.IMPLEMENTS,
                    RelationType.PRODUCES: RelationType.PRODUCES,
                    RelationType.EXTENDS: RelationType.EXTENDS,
                    RelationType.DEPENDS_ON: RelationType.ENABLES,
                    RelationType.MAPS_TO: RelationType.MAPS_TO,
                    RelationType.REFERENCES: RelationType.REFERENCES,
                }
                rev_rel = reverse_map.get(rel_type, rel_type)
                self._reverse[target_id].append((term.term_id, rev_rel))

    def get_term(self, term_id: str) -> Optional[Term]:
        return self.glossary.get(term_id)

    def get_terms_by_layer(self, layer: ConceptLayer) -> list[Term]:
        return self.glossary.get_by_layer(layer)

    def get_outgoing(self, term_id: str) -> list[tuple[Term, RelationType]]:
        """获取术语的所有出边（它指向哪些术语）"""
        result = []
        for tid, rel in self._adjacency.get(term_id, []):
            t = self.glossary.get(tid)
            if t:
                result.append((t, rel))
        return result

    def get_incoming(self, term_id: str) -> list[tuple[Term, RelationType]]:
        """获取术语的所有入边（哪些术语指向它）"""
        result = []
        for tid, rel in self._reverse.get(term_id, []):
            t = self.glossary.get(tid)
            if t:
                result.append((t, rel))
        return result

    def trace_dependencies(self, term_id: str, max_depth: int = 5) -> dict:
        """
        追踪术语的依赖链（BFS遍历）

        返回从该术语出发可达的所有概念及其路径。
        """
        visited = set()
        queue = deque([(term_id, [])])
        paths = []

        while queue and len(paths) < max_depth * 10:
            current_id, path = queue.popleft()
            if current_id in visited:
                continue
            visited.add(current_id)

            for tid, rel in self._adjacency.get(current_id, []):
                if tid not in visited:
                    new_path = path + [(current_id, rel.value, tid)]
                    paths.append(new_path)
                    queue.append((tid, new_path))

        return {
            "source": term_id,
            "term_name": self.glossary.get(term_id).en_name if self.glossary.get(term_id) else None,
            "dependency_paths": paths,
            "total_reachable": len(set(
                tid for path in paths for _, _, tid in path
            )),
        }

    def get_layer_summary(self) -> dict:
        """获取各层概念概览"""
        return {
            "L1_Core": [
                {"id": t.term_id, "name": t.en_name, "zh": t.zh_name, "abbr": t.abbreviation}
                for t in self.get_terms_by_layer(ConceptLayer.L1_CORE)
            ],
            "L2_Data": [
                {"id": t.term_id, "name": t.en_name, "zh": t.zh_name}
                for t in self.get_terms_by_layer(ConceptLayer.L2_DATA)
            ],
            "L3_AI": [
                {"id": t.term_id, "name": t.en_name, "zh": t.zh_name, "abbr": t.abbreviation}
                for t in self.get_terms_by_layer(ConceptLayer.L3_AI)
            ],
            "L4_Infra": [
                {"id": t.term_id, "name": t.en_name, "zh": t.zh_name}
                for t in self.get_terms_by_layer(ConceptLayer.L4_INFRA)
            ],
        }

    def validate_consistency(self) -> list[str]:
        """验证概念图的一致性（检查悬空引用等）"""
        issues = []
        for term in self.glossary.all_terms():
            for target_id, _ in term.relations:
                if not self.glossary.get(target_id):
                    issues.append(f"{term.term_id} 引用了不存在的术语: {target_id}")
        return issues


# ============================================================
# 全局实例 & 便捷函数
# ============================================================

CONCEPT_GRAPH = ConceptGraph()


def get_concept_by_id(term_id: str) -> Optional[Term]:
    """按ID查询概念"""
    return CONCEPT_GRAPH.get_term(term_id)


def get_concepts_by_layer(layer: ConceptLayer) -> list[Term]:
    """按层级查询概念列表"""
    return CONCEPT_GRAPH.get_terms_by_layer(layer)


def get_related_concepts(term_id: str) -> dict:
    """获取概念的关联信息"""
    term = CONCEPT_GRAPH.get_term(term_id)
    if not term:
        return {}
    return {
        "term": {
            "id": term.term_id,
            "name": term.en_name,
            "zh_name": term.zh_name,
            "layer": term.layer.value,
        },
        "outgoing": [
            {"target_id": t.term_id, "target_name": t.en_name, "relation": rel.value}
            for t, rel in CONCEPT_GRAPH.get_outgoing(term_id)
        ],
        "incoming": [
            {"source_id": t.term_id, "source_name": t.en_name, "relation": rel.value}
            for t, rel in CONCEPT_GRAPH.get_incoming(term_id)
        ],
    }


def trace_concept(term_id: str, max_depth: int = 5) -> dict:
    """追踪概念的依赖链"""
    return CONCEPT_GRAPH.trace_dependencies(term_id, max_depth)
