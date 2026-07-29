"""
知识图谱 (Knowledge Graph)
==========================

对应本体术语：
  - A-003 Knowledge Graph : 以图谱形式组织电影叙事知识的结构化知识库

设计要点：
  - KGNode / KGEdge 使用 dataclass，便于序列化
  - KnowledgeGraph 支持增删改查、图遍历、路径查找
  - to_dict / from_dict 实现完整的序列化与反序列化
  - 节点 id 唯一；边可有方向与权重
"""

from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Optional, Iterator


# ============================================================
# 数据结构
# ============================================================

@dataclass
class KGNode:
    """
    知识图谱节点

    Attributes:
        id: 节点唯一标识
        label: 节点显示名称
        node_type: 节点类型，如 "concept" / "entity" / "event" / "shot"
        properties: 节点附加属性（任意键值对）
    """
    id: str
    label: str
    node_type: str = "concept"
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "node_type": self.node_type,
            "properties": dict(self.properties),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KGNode":
        return cls(
            id=data["id"],
            label=data.get("label", data["id"]),
            node_type=data.get("node_type", "concept"),
            properties=dict(data.get("properties", {})),
        )


@dataclass
class KGEdge:
    """
    知识图谱边

    Attributes:
        source: 起点节点 id
        target: 终点节点 id
        edge_type: 边类型，如 "part_of" / "causes" / "references"
        weight: 边权重，默认 1.0
        properties: 边附加属性
    """
    source: str
    target: str
    edge_type: str = "related_to"
    weight: float = 1.0
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "edge_type": self.edge_type,
            "weight": self.weight,
            "properties": dict(self.properties),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KGEdge":
        return cls(
            source=data["source"],
            target=data["target"],
            edge_type=data.get("edge_type", "related_to"),
            weight=data.get("weight", 1.0),
            properties=dict(data.get("properties", {})),
        )


# ============================================================
# A-003: KnowledgeGraph
# ============================================================

class KnowledgeGraph:
    """
    知识图谱（A-003）

    以邻接表形式存储节点与边，支持：
      - 增删节点/边
      - 按类型、属性查询
      - 图遍历（BFS/DFS）
      - 路径查找
      - 序列化（to_dict）/ 反序列化（from_dict）
    """

    ONTOLOGY_ID = "A-003"

    def __init__(self):
        self._nodes: dict[str, KGNode] = {}
        # 邻接表：source -> [(target, edge)]
        self._out_edges: dict[str, list[tuple[str, KGEdge]]] = defaultdict(list)
        # 反向邻接表：target -> [(source, edge)]
        self._in_edges: dict[str, list[tuple[str, KGEdge]]] = defaultdict(list)

    # ---------- 基本属性 ----------

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        return sum(len(es) for es in self._out_edges.values())

    def nodes(self) -> Iterator[KGNode]:
        return iter(self._nodes.values())

    def edges(self) -> Iterator[KGEdge]:
        for es in self._out_edges.values():
            for _, e in es:
                yield e

    # ---------- 增删 ----------

    def add_node(self, node: KGNode) -> KGNode:
        """添加节点；若 id 已存在则更新其属性"""
        if node.id in self._nodes:
            existing = self._nodes[node.id]
            existing.label = node.label
            existing.node_type = node.node_type
            existing.properties.update(node.properties)
            return existing
        self._nodes[node.id] = node
        return node

    def add_edge(self, edge: KGEdge) -> Optional[KGEdge]:
        """
        添加边；要求两端节点必须已存在，否则返回 None。
        若同源同终同类型的边已存在，则累加权重。
        """
        if edge.source not in self._nodes or edge.target not in self._nodes:
            return None
        # 检查是否已有同类型边
        for tid, existing in self._out_edges[edge.source]:
            if tid == edge.target and existing.edge_type == edge.edge_type:
                existing.weight += edge.weight
                existing.properties.update(edge.properties)
                return existing
        self._out_edges[edge.source].append((edge.target, edge))
        self._in_edges[edge.target].append((edge.source, edge))
        return edge

    def remove_node(self, node_id: str) -> bool:
        """删除节点及其关联的所有边"""
        if node_id not in self._nodes:
            return False
        del self._nodes[node_id]
        # 删除出边
        self._out_edges.pop(node_id, None)
        # 删除入边
        self._in_edges.pop(node_id, None)
        # 清理其他节点指向/被指向的边
        for src in list(self._out_edges.keys()):
            self._out_edges[src] = [
                (t, e) for t, e in self._out_edges[src] if t != node_id
            ]
        for tgt in list(self._in_edges.keys()):
            self._in_edges[tgt] = [
                (s, e) for s, e in self._in_edges[tgt] if s != node_id
            ]
        return True

    def remove_edge(
        self, source: str, target: str, edge_type: Optional[str] = None
    ) -> bool:
        """删除指定边；edge_type 为 None 时删除该 source→target 的所有边"""
        if source not in self._out_edges:
            return False
        before = len(self._out_edges[source])
        self._out_edges[source] = [
            (t, e) for t, e in self._out_edges[source]
            if not (t == target and (edge_type is None or e.edge_type == edge_type))
        ]
        # 同步反向表
        if target in self._in_edges:
            self._in_edges[target] = [
                (s, e) for s, e in self._in_edges[target]
                if not (s == source and (edge_type is None or e.edge_type == edge_type))
            ]
        return len(self._out_edges[source]) < before

    # ---------- 查询 ----------

    def get_node(self, node_id: str) -> Optional[KGNode]:
        return self._nodes.get(node_id)

    def get_neighbors(
        self, node_id: str, direction: str = "out"
    ) -> list[tuple[KGNode, KGEdge]]:
        """
        获取邻居节点及边。

        Args:
            direction: "out" 出边 / "in" 入边 / "both" 双向
        """
        result: list[tuple[KGNode, KGEdge]] = []
        if direction in ("out", "both"):
            for tid, e in self._out_edges.get(node_id, []):
                n = self._nodes.get(tid)
                if n:
                    result.append((n, e))
        if direction in ("in", "both"):
            for sid, e in self._in_edges.get(node_id, []):
                n = self._nodes.get(sid)
                if n:
                    result.append((n, e))
        return result

    def query(
        self,
        node_type: Optional[str] = None,
        properties: Optional[dict[str, Any]] = None,
        label_contains: Optional[str] = None,
    ) -> list[KGNode]:
        """
        按条件查询节点。所有条件取交集（AND）。

        Args:
            node_type: 节点类型过滤
            properties: 属性键值匹配（节点须包含所有给定键值）
            label_contains: 标签子串匹配
        """
        results: list[KGNode] = []
        for node in self._nodes.values():
            if node_type is not None and node.node_type != node_type:
                continue
            if label_contains is not None and label_contains not in node.label:
                continue
            if properties:
                match = all(
                    node.properties.get(k) == v for k, v in properties.items()
                )
                if not match:
                    continue
            results.append(node)
        return results

    # ---------- 遍历 ----------

    def traverse(
        self,
        start_id: str,
        strategy: str = "bfs",
        max_depth: int = 5,
        edge_type: Optional[str] = None,
    ) -> list[tuple[KGNode, int]]:
        """
        图遍历，返回 (节点, 深度) 列表。

        Args:
            start_id: 起始节点 id
            strategy: "bfs" 广度优先 / "dfs" 深度优先
            max_depth: 最大遍历深度
            edge_type: 仅沿该类型边遍历，None 表示所有边
        """
        if start_id not in self._nodes:
            return []
        visited: set[str] = set()
        results: list[tuple[KGNode, int]] = []

        def _filter(tid: str, e: KGEdge) -> bool:
            return edge_type is None or e.edge_type == edge_type

        if strategy == "bfs":
            queue: deque[tuple[str, int]] = deque([(start_id, 0)])
            while queue:
                nid, depth = queue.popleft()
                if nid in visited or depth > max_depth:
                    continue
                visited.add(nid)
                node = self._nodes.get(nid)
                if node:
                    results.append((node, depth))
                if depth == max_depth:
                    continue
                for tid, e in self._out_edges.get(nid, []):
                    if _filter(tid, e) and tid not in visited:
                        queue.append((tid, depth + 1))
        else:  # dfs
            stack: list[tuple[str, int]] = [(start_id, 0)]
            while stack:
                nid, depth = stack.pop()
                if nid in visited or depth > max_depth:
                    continue
                visited.add(nid)
                node = self._nodes.get(nid)
                if node:
                    results.append((node, depth))
                if depth == max_depth:
                    continue
                for tid, e in reversed(self._out_edges.get(nid, [])):
                    if _filter(tid, e) and tid not in visited:
                        stack.append((tid, depth + 1))
        return results

    # ---------- 路径查找 ----------

    def find_paths(
        self,
        source: str,
        target: str,
        max_depth: int = 5,
        edge_type: Optional[str] = None,
    ) -> list[list[str]]:
        """
        查找从 source 到 target 的所有简单路径（无重复节点）。

        Args:
            max_depth: 路径最大长度（边数）
            edge_type: 仅沿该类型边查找
        Returns:
            路径列表，每条路径为节点 id 序列
        """
        if source not in self._nodes or target not in self._nodes:
            return []
        paths: list[list[str]] = []

        def _dfs(current: str, path: list[str], depth: int):
            if current == target:
                paths.append(list(path))
                return
            if depth >= max_depth:
                return
            for tid, e in self._out_edges.get(current, []):
                if edge_type is not None and e.edge_type != edge_type:
                    continue
                if tid in path:
                    continue
                path.append(tid)
                _dfs(tid, path, depth + 1)
                path.pop()

        _dfs(source, [source], 0)
        return paths

    # ---------- 序列化 ----------

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 化的字典"""
        return {
            "ontology_id": self.ONTOLOGY_ID,
            "nodes": [n.to_dict() for n in self._nodes.values()],
            "edges": [e.to_dict() for e in self.edges()],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnowledgeGraph":
        """从字典反序列化构建图谱"""
        kg = cls()
        for n_data in data.get("nodes", []):
            kg.add_node(KGNode.from_dict(n_data))
        for e_data in data.get("edges", []):
            kg.add_edge(KGEdge.from_dict(e_data))
        return kg

    # ---------- 元信息 ----------

    def describe(self) -> dict[str, Any]:
        """返回图谱元信息"""
        type_counts: dict[str, int] = defaultdict(int)
        for n in self._nodes.values():
            type_counts[n.node_type] += 1
        edge_type_counts: dict[str, int] = defaultdict(int)
        for e in self.edges():
            edge_type_counts[e.edge_type] += 1
        return {
            "ontology_id": self.ONTOLOGY_ID,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "node_types": dict(type_counts),
            "edge_types": dict(edge_type_counts),
        }
