"""
叙事图谱查询 API (Narrative Graph Query)
========================================
提供对构建好的叙事知识图谱的多种查询能力：
  - 子图提取：按场景/类型/时间范围提取子图
  - 路径查询：两个节点间的叙事路径查找
  - 中心性分析：识别叙事枢纽
  - 模式匹配：查找特定关系模式（如对位镜头上下文）
"""

from __future__ import annotations
from collections import defaultdict
from typing import Any, Optional

from src.ai.knowledge_graph import KnowledgeGraph, KGNode, KGEdge
from .schema import GraphNodeType, GraphEdgeType


class NarrativeGraphQuery:
    """
    叙事图谱查询引擎

    用法：
        query = NarrativeGraphQuery(kg)
        subgraph = query.extract_scene_subgraph("scene:S-001")
        paths = query.find_narrative_paths("shot:S-001", "shot:S-006")
        hubs = query.compute_centrality()
        counterpoints = query.find_counterpoint_patterns()
    """

    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg

    # ================================================================
    # 1. 子图提取
    # ================================================================

    def extract_node_subgraph(
        self,
        node_ids: list[str],
        expand_depth: int = 1,
        edge_types: Optional[list[GraphEdgeType]] = None,
    ) -> KnowledgeGraph:
        """
        从指定节点集合出发扩展子图

        Args:
            node_ids: 起始节点 ID 列表
            expand_depth: 扩展深度（沿邻居扩展几层）
            edge_types: 仅沿指定边类型扩展，None 表示所有边

        Returns:
            KnowledgeGraph: 提取的子图
        """
        subgraph = KnowledgeGraph()
        visited = set()
        frontier = list(node_ids)

        for _ in range(expand_depth):
            next_frontier = []
            for nid in frontier:
                if nid in visited:
                    continue
                visited.add(nid)
                node = self.kg.get_node(nid)
                if node:
                    subgraph.add_node(KGNode.from_dict(node.to_dict()))
                # 获取邻居
                for nbr, edge in self.kg.get_neighbors(nid, direction="both"):
                    edge_type_val = edge.edge_type
                    if edge_types and edge_type_val not in [et.value for et in edge_types]:
                        continue
                    subgraph.add_node(KGNode.from_dict(nbr.to_dict()))
                    subgraph.add_edge(KGEdge.from_dict(edge.to_dict()))
                    next_frontier.append(nbr.id)
            frontier = next_frontier
            if not frontier:
                break

        return subgraph

    def extract_by_node_type(
        self,
        node_types: list[GraphNodeType],
        expand_depth: int = 1,
    ) -> KnowledgeGraph:
        """按节点类型提取子图"""
        type_vals = [nt.value for nt in node_types]
        target_nodes = [
            n.id for n in self.kg.nodes() if n.node_type in type_vals
        ]
        return self.extract_node_subgraph(target_nodes, expand_depth=expand_depth)

    def extract_scene_subgraph(self, scene_id: str, expand_depth: int = 2) -> KnowledgeGraph:
        """提取某个场景的完整子图（含所属镜头、人物、对白、CPI 结果）"""
        return self.extract_node_subgraph([scene_id], expand_depth=expand_depth)

    # ================================================================
    # 2. 路径查询
    # ================================================================

    def find_narrative_paths(
        self,
        source_id: str,
        target_id: str,
        max_depth: int = 6,
        edge_types: Optional[list[GraphEdgeType]] = None,
    ) -> list[list[str]]:
        """
        查找两个节点间的叙事路径

        Args:
            source_id: 起始节点 ID
            target_id: 目标节点 ID
            max_depth: 最大路径长度
            edge_types: 仅沿指定边类型查找

        Returns:
            路径列表，每条路径为节点 ID 序列
        """
        edge_type_vals = None
        if edge_types:
            edge_type_vals = [et.value for et in edge_types]

        # 使用底层 find_paths
        raw_paths = self.kg.find_paths(
            source=source_id,
            target=target_id,
            max_depth=max_depth,
            edge_type=edge_type_vals[0] if edge_type_vals else None,
        )
        return raw_paths

    def find_shortest_path(
        self,
        source_id: str,
        target_id: str,
    ) -> Optional[list[str]]:
        """查找最短路径（BFS）"""
        if source_id not in self.kg._nodes or target_id not in self.kg._nodes:
            return None

        from collections import deque
        queue = deque([(source_id, [source_id])])
        visited = {source_id}

        while queue:
            current, path = queue.popleft()
            if current == target_id:
                return path

            for nbr, edge in self.kg.get_neighbors(current, direction="both"):
                if nbr.id not in visited:
                    visited.add(nbr.id)
                    queue.append((nbr.id, path + [nbr.id]))

        return None

    # ================================================================
    # 3. 中心性分析
    # ================================================================

    def compute_degree_centrality(self) -> list[dict[str, Any]]:
        """
        计算度中心性（出入度总和）

        返回按中心性降序排列的节点列表
        """
        results = []
        for node in self.kg.nodes():
            neighbors = self.kg.get_neighbors(node.id, direction="both")
            degree = len(neighbors)
            results.append({
                "node_id": node.id,
                "label": node.label,
                "node_type": node.node_type,
                "degree": degree,
            })
        results.sort(key=lambda x: x["degree"], reverse=True)
        return results

    def compute_betweenness_centrality(self) -> list[dict[str, Any]]:
        """
        计算近似介数中心性（基于最短路径计数）

        识别哪些节点是连接不同叙事子图的桥梁
        """
        nodes = list(self.kg.nodes())
        node_ids = [n.id for n in nodes]
        n = len(node_ids)

        # 简化版：每个节点作为"桥梁"的次数
        bridge_count: dict[str, int] = defaultdict(int)

        for i, src_id in enumerate(node_ids):
            for j in range(i + 1, n):
                tgt_id = node_ids[j]
                path = self.find_shortest_path(src_id, tgt_id)
                if path and len(path) > 2:
                    for mid in path[1:-1]:
                        bridge_count[mid] += 1

        results = []
        for node in nodes:
            bc = bridge_count.get(node.id, 0)
            results.append({
                "node_id": node.id,
                "label": node.label,
                "node_type": node.node_type,
                "betweenness": bc,
            })
        results.sort(key=lambda x: x["betweenness"], reverse=True)
        return results

    def get_narrative_hubs(self, top_k: int = 10) -> list[dict[str, Any]]:
        """获取叙事枢纽（度中心性最高的 top_k 个节点）"""
        centrality = self.compute_degree_centrality()
        return centrality[:top_k]

    # ================================================================
    # 4. 模式匹配
    # ================================================================

    def find_counterpoint_patterns(self) -> list[dict[str, Any]]:
        """
        查找所有对位（Counterpoint）镜头及其上下文

        返回每个对位镜头的：
          - 镜头信息
          - CPI 结果
          - 前后镜头
          - 所属场景
          - 关联 NKO
        """
        results = []

        # 找到所有 Counterpoint 结果节点
        cp_nodes = self.kg.query(
            node_type=GraphNodeType.COUNTERPOINT_RESULT.value,
        )

        for cp_node in cp_nodes:
            props = cp_node.properties
            if "Counterpoint" not in props.get("relation", ""):
                continue

            shot_id = f"shot:{props['shot_id']}"

            # 查找前后镜头
            prev_shots = self.kg.get_neighbors(shot_id, direction="in")
            next_shots = self.kg.get_neighbors(shot_id, direction="out")

            prev_shot_ids = []
            for n, e in prev_shots:
                if e.edge_type == GraphEdgeType.TEMPORAL_NEXT.value:
                    prev_shot_ids.append(n.id)

            next_shot_ids = []
            for n, e in next_shots:
                if e.edge_type == GraphEdgeType.TEMPORAL_NEXT.value:
                    next_shot_ids.append(n.id)

            # 查找所属场景
            scene_neighbors = self.kg.get_neighbors(shot_id, direction="in")
            scene_ids = [
                n.id for n, e in scene_neighbors
                if e.edge_type == GraphEdgeType.PART_OF.value
                and n.node_type == GraphNodeType.SCENE.value
            ]

            # 查找关联 NKO
            nko_neighbors = self.kg.get_neighbors(cp_node.id, direction="out")
            nko_ids = [
                n.id for n, e in nko_neighbors
                if e.edge_type == GraphEdgeType.COUNTERPOINT_PAIR.value
            ]

            results.append({
                "counterpoint_node": cp_node.id,
                "shot_id": shot_id,
                "cpi": {
                    "CPI": props.get("CPI", 0),
                    "S_emo": props.get("S_emo", 0),
                    "S_sem": props.get("S_sem", 0),
                    "S_rhy": props.get("S_rhy", 0),
                    "relation": props.get("relation", ""),
                },
                "prev_shots": prev_shot_ids,
                "next_shots": next_shot_ids,
                "scene": scene_ids[0] if scene_ids else None,
                "nko": nko_ids[0] if nko_ids else None,
            })

        return results

    def find_shot_chain(
        self,
        start_shot_id: str,
        direction: str = "forward",
        max_steps: int = 5,
    ) -> list[str]:
        """
        获取镜头链（向前或向后追溯连续镜头）

        Args:
            start_shot_id: 起始镜头 ID
            direction: "forward" 向前 / "backward" 向后
            max_steps: 最大步数

        Returns:
            镜头 ID 链列表
        """
        chain = [start_shot_id]
        current = start_shot_id

        for _ in range(max_steps):
            if direction == "forward":
                neighbors = self.kg.get_neighbors(current, direction="out")
                for n, e in neighbors:
                    if e.edge_type == GraphEdgeType.TEMPORAL_NEXT.value:
                        current = n.id
                        chain.append(current)
                        break
                else:
                    break
            else:
                neighbors = self.kg.get_neighbors(current, direction="in")
                for n, e in neighbors:
                    if e.edge_type == GraphEdgeType.TEMPORAL_NEXT.value:
                        current = n.id
                        chain.append(current)
                        break
                else:
                    break

        return chain

    # ================================================================
    # 5. 图谱统计
    # ================================================================

    def get_statistics(self) -> dict[str, Any]:
        """获取图谱统计信息"""
        type_counts: dict[str, int] = defaultdict(int)
        for node in self.kg.nodes():
            type_counts[node.node_type] += 1

        edge_type_counts: dict[str, int] = defaultdict(int)
        for edge in self.kg.edges():
            edge_type_counts[edge.edge_type] += 1

        return {
            "total_nodes": self.kg.node_count,
            "total_edges": self.kg.edge_count,
            "node_types": dict(type_counts),
            "edge_types": dict(edge_type_counts),
        }

    def get_node_list_by_type(self, node_type: GraphNodeType) -> list[KGNode]:
        """按类型获取节点列表"""
        return self.kg.query(node_type=node_type.value)

    # ================================================================
    # 6. Phase 3 动态叙事图谱：高频冲突区、情感轨迹、节奏演变、叙事弧线
    # ================================================================

    # ----------------------------------------------------------------
    # 6.1 高频冲突区（第六章 6.2 场景：潜台词检索）
    # ----------------------------------------------------------------

    def find_conflict_zones(
        self,
        cpi_threshold: float = 0.65,
        min_shots_in_zone: int = 1,
        merge_if_less_than_gap: float = 2.0,  # 相邻冲突镜头间隔 ≤ 2s 则合并
    ) -> list[dict[str, Any]]:
        """
        查找所有高 CPI 高频冲突区。

        算法：
          1. 收集所有 CPI ≥ cpi_threshold 的 Counterpoint 节点
          2. 按 shot 时间排序，相邻镜头间隔 ≤ merge_if_less_than_gap 则归入同一冲突区
          3. 过滤掉镜头数 < min_shots_in_zone 的区

        返回：
          每个冲突区的：
            - zone_id / time_range(start, end, duration)
            - shot_ids / cpi_stats (mean/max/sum)
            - s_*_dominant (最突出的冲突维度)
            - narrative_risk (潜台词密度评级)
        """
        cp_nodes = self.kg.query(
            node_type=GraphNodeType.COUNTERPOINT_RESULT.value,
        )

        # 先查所有镜头的时间映射
        shot_time_map: dict[str, tuple[float, float]] = {}
        shot_nodes = self.kg.query(node_type=GraphNodeType.SHOT.value)
        for sn in shot_nodes:
            sid_full = sn.id
            sid = sid_full.split(":", 1)[-1] if ":" in sid_full else sid_full
            start = float(sn.properties.get("start_time", 0.0))
            end = float(sn.properties.get("end_time", 0.0))
            shot_time_map[sid] = (start, end)

        # 高 CPI 镜头列表 [(shot_id, cp_node_props, start_time)]
        hits: list[tuple[str, dict, float]] = []
        for cp in cp_nodes:
            cpi_val = float(cp.properties.get("CPI", 0.0))
            if cpi_val < cpi_threshold:
                continue
            sid = cp.properties.get("shot_id", "")
            st = shot_time_map.get(sid, (0.0, 0.0))[0]
            hits.append((sid, cp.properties, st))

        if not hits:
            return []

        # 按时间排序
        hits.sort(key=lambda t: t[2])

        # 贪心合并
        zones: list[list[tuple[str, dict, float]]] = []
        current = [hits[0]]
        for item in hits[1:]:
            last_sid = current[-1][0]
            last_end = shot_time_map.get(last_sid, (0.0, 0.0))[1]
            cur_start = item[2]
            if (cur_start - last_end) <= merge_if_less_than_gap:
                current.append(item)
            else:
                zones.append(current)
                current = [item]
        if current:
            zones.append(current)

        # 过滤
        zones = [z for z in zones if len(z) >= min_shots_in_zone]

        # 组装结果
        results: list[dict[str, Any]] = []
        for idx, z in enumerate(zones):
            sids = [t[0] for t in z]
            starts = [shot_time_map.get(s, (0.0, 0.0))[0] for s in sids]
            ends = [shot_time_map.get(s, (0.0, 0.0))[1] for s in sids]
            cp_list = [t[1] for t in z]
            cpis = [float(c.get("CPI", 0.0)) for c in cp_list]
            s_emos = [float(c.get("S_emo", 0.0)) for c in cp_list]
            s_sems = [float(c.get("S_sem", 0.0)) for c in cp_list]
            s_rhys = [float(c.get("S_rhy", 0.0)) for c in cp_list]

            # 主导冲突维度
            dims = {
                "S_emo": float(sum(s_emos)) / max(1, len(s_emos)),
                "S_sem": float(sum(s_sems)) / max(1, len(s_sems)),
                "S_rhy": float(sum(s_rhys)) / max(1, len(s_rhys)),
            }
            dominant = max(dims.items(), key=lambda kv: kv[1])

            # 潜台词密度评级
            avg_cpi = float(sum(cpis)) / max(1, len(cpis))
            density = (
                "High (丰富潜台词)" if avg_cpi >= 0.80 else
                "Medium (有潜台词)" if avg_cpi >= 0.70 else
                "Low (轻度对位)"
            )

            results.append({
                "zone_id": f"ZONE-{idx+1:03d}",
                "shot_ids": [f"shot:{s}" for s in sids],
                "time_range": {
                    "start": min(starts),
                    "end": max(ends),
                    "duration_seconds": round(max(ends) - min(starts), 4),
                },
                "cpi_stats": {
                    "mean": round(float(sum(cpis)) / max(1, len(cpis)), 4),
                    "max": round(max(cpis), 4),
                    "min": round(min(cpis), 4),
                    "count": len(cpis),
                },
                "dominant_conflict_dimension": dominant[0],
                "dominant_conflict_score": round(dominant[1], 4),
                "narrative_risk": density,
                "top_anchor_pairs": sorted(
                    [
                        (c.get("visual_top_anchor", ""), c.get("audio_top_anchor", ""))
                        for c in cp_list
                    ],
                    key=lambda p: p[0],
                ),
            })

        return results

    # ----------------------------------------------------------------
    # 6.2 情感轨迹采样（逐镜头 VA 坐标）
    # ----------------------------------------------------------------

    def find_emotional_trajectory(
        self,
        level: str = "shot",  # "shot" | "scene"
    ) -> list[dict[str, Any]]:
        """
        提取视觉/音频的情感轨迹（Valence-Arousal 坐标）。
        顺序按时间轴。

        优先读取 EMOTION_SAMPLE 节点，其次回退从 NKO/CPI 节点推断。
        """
        # 1) 优先从专用 emotion_sample 节点读取
        samples = self.kg.query(node_type=GraphNodeType.EMOTION_SAMPLE.value)
        if samples:
            parsed: list[tuple[float, dict]] = []
            for s in samples:
                ts = float(s.properties.get("timestamp", 0.0))
                parsed.append((ts, s.properties))
            parsed.sort(key=lambda t: t[0])
            return [
                {
                    "timestamp": ts,
                    "shot_id": p.get("shot_id"),
                    "scene_id": p.get("scene_id"),
                    "visual_va": p.get("visual_va"),
                    "audio_va": p.get("audio_va"),
                    "divergence_va": p.get("divergence_va"),
                }
                for ts, p in parsed
            ]

        # 2) 回退：从 counterpoint_result + CPI 视觉/音频锚点 VA 推断
        cps = self.kg.query(node_type=GraphNodeType.COUNTERPOINT_RESULT.value)
        if not cps:
            return []

        shot_cp_map: dict[str, dict] = {}
        for c in cps:
            sid = c.properties.get("shot_id", "")
            shot_cp_map[sid] = c.properties

        if level == "scene":
            # 按 scene 聚合平均
            scene_shot_map: dict[str, list[str]] = {}
            scene_t_map: dict[str, float] = {}
            scene_nodes = self.kg.query(node_type=GraphNodeType.SCENE.value)
            for sn in scene_nodes:
                sid_full = sn.id
                sid = sid_full.split(":", 1)[-1] if ":" in sid_full else sid_full
                scene_shot_map[sid] = []
                # 通过 part_of 反向找 shots
                for nb, e in self.kg.get_neighbors(sid_full, direction="both"):
                    if e.edge_type == GraphEdgeType.CONTAINS.value and \
                       nb.node_type == GraphNodeType.SHOT.value:
                        s_id = nb.id.split(":", 1)[-1] if ":" in nb.id else nb.id
                        scene_shot_map[sid].append(s_id)
                        scene_t_map[sid] = min(
                            scene_t_map.get(sid, 1e9),
                            float(nb.properties.get("start_time", 0.0)),
                        )
            out = []
            for scene_id, shot_ids in scene_shot_map.items():
                va_list = []
                for s in shot_ids:
                    if s in shot_cp_map:
                        v_top = shot_cp_map[s].get("visual_top_anchor", "")
                        a_top = shot_cp_map[s].get("audio_top_anchor", "")
                        va_list.append(self._anchor_to_approx_va(v_top, a_top))
                if not va_list:
                    continue
                v_mean = [float(sum(row[i][0] for row in va_list)) / len(va_list) for i in (0,)]
                a_mean = [float(sum(row[1][i] for row in va_list)) / len(va_list) for i in (0,)]
                out.append({
                    "timestamp": scene_t_map.get(scene_id, 0.0),
                    "scene_id": f"scene:{scene_id}",
                    "visual_va": [round(v_mean[0], 4), 0.0],
                    "audio_va": [round(a_mean[0], 4), 0.0],
                })
            out.sort(key=lambda r: r["timestamp"])
            return out

        # shot 级
        out = []
        for sid_full, cp in shot_cp_map.items():
            v_top = cp.get("visual_top_anchor", "")
            a_top = cp.get("audio_top_anchor", "")
            v_va, a_va = self._anchor_to_approx_va(v_top, a_top)
            shot_node = self.kg.get_node(f"shot:{sid_full}")
            ts = 0.0
            if shot_node:
                ts = float(shot_node.properties.get("start_time", 0.0))
            out.append({
                "timestamp": ts,
                "shot_id": f"shot:{sid_full}",
                "visual_va": [round(v, 4) for v in v_va],
                "audio_va": [round(v, 4) for v in a_va],
                "divergence_va": round(
                    0.5 * (abs(v_va[0] - a_va[0]) + abs(v_va[1] - a_va[1])),
                    4,
                ),
            })
        out.sort(key=lambda r: r["timestamp"])
        return out

    # ----------------------------------------------------------------
    # 6.3 节奏演变弧线（ASL / 运动密度 / 音频能量 随时间变化）
    # ----------------------------------------------------------------

    def find_rhythm_evolution(self) -> list[dict[str, Any]]:
        """
        提取逐场景节奏演变曲线。

        每个采样点：
          - scene_id / timestamp / asl_seconds
          - avg_motion_score (视觉运动均值)
          - avg_audio_energy (音频能量均值)
          - rhythm_state (FastCut / LongTake / Balanced)
        """
        # 优先读 RHYTHM_EVOLUTION 节点
        rnodes = self.kg.query(node_type=GraphNodeType.RHYTHM_EVOLUTION.value)
        if rnodes:
            parsed = []
            for r in rnodes:
                ts = float(r.properties.get("timestamp", 0.0))
                parsed.append((ts, r.properties))
            parsed.sort(key=lambda t: t[0])
            return [
                {
                    k: v for k, v in p.items()
                    if k != "timestamp"
                }
                for _, p in parsed
            ]

        # 回退：从 shots 推算 asl + 从 counterpoint 的 S_rhy 反推
        scene_nodes = self.kg.query(node_type=GraphNodeType.SCENE.value)
        if not scene_nodes:
            return []

        shot_to_cp: dict[str, dict] = {}
        for c in self.kg.query(node_type=GraphNodeType.COUNTERPOINT_RESULT.value):
            sid = c.properties.get("shot_id", "")
            shot_to_cp[sid] = c.properties

        results: list[dict[str, Any]] = []
        for sn in scene_nodes:
            sid_full = sn.id
            sid = sid_full.split(":", 1)[-1] if ":" in sid_full else sid_full
            shot_durations: list[float] = []
            s_rhys: list[float] = []
            scene_ts = 1e9
            for nb, e in self.kg.get_neighbors(sid_full, direction="both"):
                if e.edge_type != GraphEdgeType.CONTAINS.value:
                    continue
                if nb.node_type != GraphNodeType.SHOT.value:
                    continue
                dur = float(nb.properties.get("duration", 0.0))
                if dur == 0.0:
                    dur = max(0.001,
                        float(nb.properties.get("end_time", 0.0)) -
                        float(nb.properties.get("start_time", 0.0)))
                shot_durations.append(dur)
                s_id = nb.id.split(":", 1)[-1] if ":" in nb.id else nb.id
                if s_id in shot_to_cp:
                    s_rhys.append(float(shot_to_cp[s_id].get("S_rhy", 0.5)))
                scene_ts = min(scene_ts,
                    float(nb.properties.get("start_time", 0.0)))

            asl = float(sum(shot_durations)) / max(1, len(shot_durations)) if shot_durations else 0.0
            avg_s_rhy = float(sum(s_rhys)) / max(1, len(s_rhys)) if s_rhys else 0.5
            motion = round(min(1.0, avg_s_rhy * 1.5), 4)
            energy = round(0.5 + (avg_s_rhy - 0.5) * 0.8, 4)

            if asl < 1.5:
                state = "FastCut (快剪辑)"
            elif asl > 6.0:
                state = "LongTake (长镜头)"
            else:
                state = "Balanced (均衡)"

            results.append({
                "scene_id": sid_full,
                "timestamp": round(scene_ts if scene_ts != 1e9 else 0.0, 4),
                "asl_seconds": round(asl, 4),
                "avg_motion_score": motion,
                "avg_audio_energy": energy,
                "rhythm_state": state,
                "shot_count": len(shot_durations),
            })
        results.sort(key=lambda r: r["timestamp"])
        return results

    # ----------------------------------------------------------------
    # 6.4 五段式叙事弧线识别
    # ----------------------------------------------------------------

    def find_narrative_arc(self) -> list[dict[str, Any]]:
        """
        将 Scene 序列映射到经典五段式叙事弧线：
          Setup → Rising Action → Climax → Falling Action → Resolution
        按 Conflict Zones + 节奏变化 自动定位 Climax。

        返回：按时间排序的弧线关键点列表，每个点含：
          name, scene_ids, start_timestamp, end_timestamp, intensity_score
        """
        nodes = self.kg.query(node_type=GraphNodeType.NARRATIVE_ARC_POINT.value)
        if nodes:
            return [n.properties for n in sorted(nodes, key=lambda n: float(n.properties.get("start_timestamp", 0)))]

        # 回退：从节奏演变 + 冲突区自动推断
        rhythm = self.find_rhythm_evolution()
        if not rhythm:
            return []

        scenes_in_order = rhythm
        n = len(scenes_in_order)

        # Climax: 以最高 CPI/最大节奏强度的 Scene 为中心
        zones = self.find_conflict_zones()
        zone_scenes = set()
        for z in zones:
            for sid in z["shot_ids"]:
                # 找 shot 所属 scene
                s_node = self.kg.get_node(sid)
                if not s_node:
                    continue
                for nb, e in self.kg.get_neighbors(sid, direction="in"):
                    if e.edge_type == GraphEdgeType.PART_OF.value and \
                       nb.node_type == GraphNodeType.SCENE.value:
                        zone_scenes.add(nb.id)

        climax_idx = min(n - 1, max(2, n * 2 // 3))  # 默认在 2/3 处
        if zone_scenes:
            best_idx = 0
            best_score = -1.0
            for i, r in enumerate(scenes_in_order):
                score = 0.0
                if r["scene_id"] in zone_scenes:
                    score += 2.0
                if r["asl_seconds"] > 0:
                    score += max(0.0, (3.0 - r["asl_seconds"]) / 3.0)
                score += r["avg_motion_score"] + r["avg_audio_energy"]
                if score > best_score:
                    best_score = score
                    best_idx = i
            climax_idx = best_idx

        # 分割比例
        boundaries = [
            ("Setup", 0, max(1, n * 1 // 5)),
            ("Rising Action", max(1, n * 1 // 5), max(climax_idx, 2)),
            ("Climax", max(climax_idx, 2), min(n, climax_idx + max(1, n * 1 // 5))),
            ("Falling Action", min(n, climax_idx + max(1, n * 1 // 5)), max(min(n, climax_idx + max(1, n * 1 // 5)) + 1, n * 4 // 5)),
            ("Resolution", max(n * 4 // 5, n - 1), n),
        ]

        result = []
        for name, s, e in boundaries:
            s = int(max(0, min(n, s)))
            e = int(max(s, min(n, e)))
            if s >= e:
                continue
            items = scenes_in_order[s:e]
            start_ts = items[0]["timestamp"]
            end_ts = items[-1]["timestamp"]
            intensity = round(
                float(sum(1.0 - sc["asl_seconds"] / 8.0 for sc in items)) / max(1, len(items)) +
                float(sum(sc["avg_motion_score"] for sc in items)) / max(1, len(items)) * 0.5,
                4,
            )
            result.append({
                "arc_name": name,
                "scene_ids": [it["scene_id"] for it in items],
                "start_timestamp": round(start_ts, 4),
                "end_timestamp": round(end_ts, 4),
                "intensity_score": intensity,
                "scene_count": len(items),
            })
        return result

    # ================================================================
    # 内部辅助
    # ================================================================

    @staticmethod
    def _anchor_to_approx_va(
        v_anchor: str, a_anchor: str,
    ) -> tuple[list[float], list[float]]:
        """
        根据锚点文本推断近似 VA 坐标（用于无显式 VA 节点时的回退）。
        用 anchor 关键词映射常见情感坐标。
        """
        # Valence (正 ↔ 负) / Arousal (激活 ↔ 平静)
        anchor_map = {
            "happy":     ([0.9, 0.85], [0.9, 0.85]),
            "joyful":    ([0.9, 0.80], [0.9, 0.80]),
            "peaceful":  ([0.7, -0.70], [0.7, -0.70]),
            "calm":      ([0.6, -0.80], [0.6, -0.80]),
            "sad":       ([-0.85, -0.75], [-0.85, -0.75]),
            "depressing": ([-0.90, -0.70], [-0.90, -0.70]),
            "violent":   ([-0.70, 0.90], [-0.70, 0.90]),
            "intense":   ([-0.40, 0.85], [-0.40, 0.85]),
            "scary":     ([-0.80, 0.85], [-0.80, 0.85]),
            "horror":    ([-0.85, 0.90], [-0.85, 0.90]),
            "exciting":  ([0.75, 0.90], [0.75, 0.90]),
            "adventure": ([0.80, 0.85], [0.80, 0.85]),
            "romantic":  ([0.95, 0.40], [0.95, 0.40]),
            "love":      ([0.95, 0.45], [0.95, 0.45]),
            "tragic":    ([-0.95, -0.50], [-0.95, -0.50]),
        }

        def find(a: str) -> list[float]:
            low = (a or "").lower()
            for k, (vv, aa) in anchor_map.items():
                if k in low:
                    return vv
            # 默认：中性
            return [0.0, 0.0]

        return find(v_anchor), find(a_anchor)
