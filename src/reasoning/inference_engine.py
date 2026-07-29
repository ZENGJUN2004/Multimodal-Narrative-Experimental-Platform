"""
叙事推理引擎 (Narrative Inference Engine)
==========================================
面向电影叙事的深度推理能力，基于叙事知识图谱（Phase 3）和 RAG 引擎（Phase 4）。

推理能力：
  1. 多跳推理 (Multi-Hop Reasoning)
     沿着图谱的多种边类型进行多跳遍历，发现隐含关联。

  2. 叙事模式推理 (Narrative Pattern Inference)
     识别典型叙事模式：对位-反讽链、情感弧线、理论映射闭环。

  3. 因果链推理 (Causal Chain Reasoning)
     在图谱中追踪叙事因果路径，生成因果解释。

  4. 理论概念推理 (Theory Concept Inference)
     将图谱结构映射到经典叙事理论概念，生成理论性结论。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from collections import deque, defaultdict
from typing import Any, Optional

from src.ai.knowledge_graph import KnowledgeGraph, KGNode, KGEdge
from src.ai.reasoning import ReasoningEngine, ReasoningResult, DeductionRule
from src.ai.rag import RAGEngine, RetrievalHit
from src.graph.query import NarrativeGraphQuery
from src.graph.schema import GraphNodeType, GraphEdgeType, NODE_LABELS


# ================================================================
# 推理结果
# ================================================================

@dataclass
class InferenceResult:
    """叙事推理结果"""
    inference_type: str                                                # multi_hop / pattern / causal / theory
    query: str                                                         # 原始查询
    findings: list[dict[str, Any]] = field(default_factory=list)       # 发现列表
    conclusions: list[str] = field(default_factory=list)                # 结论文本
    confidence: float = 0.0                                            # 整体置信度
    evidence_paths: list[list[str]] = field(default_factory=list)      # 证据路径
    graph_paths: list[list[str]] = field(default_factory=list)         # 图谱路径
    rag_context: list[dict[str, Any]] = field(default_factory=list)    # RAG 上下文

    def to_dict(self) -> dict[str, Any]:
        return {
            "inference_type": self.inference_type,
            "query": self.query,
            "findings": self.findings,
            "conclusions": self.conclusions,
            "confidence": self.confidence,
            "evidence_paths": self.evidence_paths,
            "graph_paths": self.graph_paths,
            "rag_context": self.rag_context,
        }


# ================================================================
# 叙事推理引擎
# ================================================================

class NarrativeInferenceEngine:
    """
    叙事推理引擎

    用法：
        engine = NarrativeInferenceEngine(graph_query, rag_engine)
        result = engine.multi_hop_reasoning("分析音画对位对叙事的影响")
        result = engine.infer_narrative_patterns()
        result = engine.trace_causal_chain("shot:S-003")
        result = engine.map_to_theory("这部电影的叙事结构")
    """

    def __init__(
        self,
        graph_query: NarrativeGraphQuery,
        rag_engine: Optional[RAGEngine] = None,
    ):
        self.graph_query = graph_query
        self.kg = graph_query.kg
        self.rag = rag_engine or RAGEngine()
        self.base_reasoner = ReasoningEngine(self.kg)

        # 内置叙事理论映射规则
        self._narrative_rules = self._init_narrative_rules()

    # ================================================================
    # 1. 多跳推理
    # ================================================================

    def multi_hop_reasoning(
        self,
        query: str,
        max_hops: int = 3,
        node_types: Optional[list[GraphNodeType]] = None,
    ) -> InferenceResult:
        """
        多跳推理：从问题关键词出发，沿图谱多跳遍历发现隐含关联。

        Args:
            query: 自然语言查询
            max_hops: 最大推理跳数
            node_types: 限制遍历的节点类型

        Returns:
            InferenceResult: 推理结果
        """
        # Step 1: 从 RAG 获取初始锚点
        rag_hits = self.rag.retrieve(query, top_k=3)
        anchor_docs = [h.doc for h in rag_hits]

        # Step 2: 从图谱中获取候选起始节点
        start_nodes = self._find_start_nodes(query, anchor_docs)

        # Step 3: 多跳遍历
        visited = set()
        all_paths = []
        findings = []

        for start_id in start_nodes[:5]:
            paths = self._bfs_traverse(start_id, max_hops, node_types)
            for path in paths:
                path_labels = [
                    self.kg.get_node(nid).label if self.kg.get_node(nid) else nid
                    for nid in path
                ]
                all_paths.append(path)

                # 分析路径语义
                path_semantics = self._analyze_path_semantics(path)
                if path_semantics:
                    findings.append({
                        "start_node": start_id,
                        "path": path,
                        "path_labels": path_labels,
                        "hop_count": len(path) - 1,
                        "semantics": path_semantics,
                    })
                visited.update(path)

        # Step 4: 生成结论
        conclusions = self._generate_multi_hop_conclusions(findings, query)
        confidence = self._compute_multi_hop_confidence(findings, max_hops)

        return InferenceResult(
            inference_type="multi_hop",
            query=query,
            findings=findings,
            conclusions=conclusions,
            confidence=confidence,
            graph_paths=all_paths[:10],
            rag_context=[
                {"doc_id": h.doc.doc_id, "title": h.doc.title, "score": h.score}
                for h in rag_hits
            ],
        )

    def _find_start_nodes(
        self, query: str, anchor_docs: list
    ) -> list[str]:
        """从查询和 RAG 锚点中找到图谱起始节点"""
        start_nodes = set()

        # 直接匹配节点标签
        query_lower = query.lower()
        for node in self.kg.nodes():
            node_label = node.label.lower()
            if node_label and node_label in query_lower:
                start_nodes.add(node.id)

        # 匹配节点属性
        for node in self.kg.nodes():
            props_text = str(node.properties).lower()
            if any(kw in props_text for kw in query_lower.split()):
                start_nodes.add(node.id)

        # 从 RAG 文档匹配
        for doc in anchor_docs:
            doc_lower = (doc.title + doc.content).lower()
            for node in self.kg.nodes():
                if node.label and node.label.lower() in doc_lower:
                    start_nodes.add(node.id)

        # 兜底：从核心节点开始
        if not start_nodes:
            film_nodes = self.kg.query(node_type=GraphNodeType.FILM.value)
            for fn in film_nodes:
                start_nodes.add(fn.id)
            cp_nodes = self.kg.query(node_type=GraphNodeType.COUNTERPOINT_RESULT.value)
            for cn in cp_nodes[:3]:
                start_nodes.add(cn.id)

        return list(start_nodes)

    def _bfs_traverse(
        self,
        start_id: str,
        max_hops: int,
        node_types: Optional[list[GraphNodeType]] = None,
    ) -> list[list[str]]:
        """BFS 遍历生成路径"""
        paths = []
        queue = deque([(start_id, [start_id], 0)])
        visited_global = set()
        type_filter = None
        if node_types:
            type_filter = {nt.value for nt in node_types}

        while queue:
            current, path, depth = queue.popleft()
            if depth >= max_hops:
                if len(path) >= 2:
                    paths.append(path)
                continue

            neighbors = self.kg.get_neighbors(current, direction="both")
            for nbr, edge in neighbors:
                if nbr.id in visited_global:
                    continue
                if type_filter and nbr.node_type not in type_filter:
                    continue
                visited_global.add(nbr.id)
                new_path = path + [nbr.id]
                paths.append(new_path)
                queue.append((nbr.id, new_path, depth + 1))

        return paths

    def _analyze_path_semantics(self, path: list[str]) -> list[str]:
        """分析路径的语义关系"""
        semantics = []
        if len(path) < 2:
            return semantics

        for i in range(len(path) - 1):
            src = self.kg.get_node(path[i])
            tgt = self.kg.get_node(path[i + 1])
            if not src or not tgt:
                continue

            # 查找之间的边
            neighbors = self.kg.get_neighbors(src.id, direction="out")
            for nbr, edge in neighbors:
                if nbr.id == tgt.id:
                    edge_label = NODE_LABELS.get(
                        GraphNodeType(tgt.node_type), tgt.node_type
                    )
                    semantics.append(
                        f"{src.label} —[{edge.edge_type}]→ {tgt.label}({edge_label})"
                    )
                    break
        return semantics

    def _generate_multi_hop_conclusions(
        self, findings: list[dict], query: str
    ) -> list[str]:
        conclusions = []
        if not findings:
            conclusions.append(
                f"针对「{query}」的多跳推理未发现显著的隐含关联。"
                "这可能需要更丰富的图谱数据支持。"
            )
            return conclusions

        # 按跳数排序
        findings.sort(key=lambda f: f["hop_count"], reverse=True)

        max_hop = findings[0]["hop_count"] if findings else 0
        conclusions.append(
            f"多跳推理（最多 {max_hop} 跳）共发现 {len(findings)} 条隐含关联路径。"
        )

        # 语义发现总结
        semantic_counts = defaultdict(int)
        for f in findings:
            for s in f.get("semantics", []):
                semantic_counts[s] += 1

        if semantic_counts:
            top_semantics = sorted(semantic_counts, key=semantic_counts.get, reverse=True)[:3]
            conclusions.append(
                f"最常见的隐含关系模式：{'；'.join(top_semantics)}。"
            )

        # 音画对位发现
        cp_findings = [f for f in findings if any(
            "counterpoint" in " ".join(f.get("semantics", [])).lower()
            for _ in [1]
        )]
        if cp_findings:
            conclusions.append(
                f"其中 {len(cp_findings)} 条路径涉及音画对位关系，"
                f"表明对位手法在叙事结构中扮演关键角色。"
            )

        return conclusions

    def _compute_multi_hop_confidence(
        self, findings: list[dict], max_hops: int
    ) -> float:
        if not findings:
            return 0.0
        avg_hops = sum(f["hop_count"] for f in findings) / len(findings)
        density = min(1.0, len(findings) / 10.0)
        hop_factor = avg_hops / max(max_hops, 1)
        return min(1.0, 0.3 + 0.4 * density + 0.3 * hop_factor)

    # ================================================================
    # 2. 叙事模式推理
    # ================================================================

    def infer_narrative_patterns(self) -> InferenceResult:
        """
        识别图谱中的典型叙事模式：
          - 对位-反讽链 (Counterpoint-Irony Chain)
          - 情感弧线 (Emotional Arc)
          - 理论映射闭环 (Theory Mapping Loop)
          - 镜头节奏模式 (Shot Rhythm Pattern)
        """
        findings = []
        graph_paths = []
        conclusions = []

        # 模式 1：对位-反讽链
        cp_patterns = self.graph_query.find_counterpoint_patterns()
        if len(cp_patterns) >= 2:
            findings.append({
                "pattern": "counterpoint_chain",
                "description": f"发现 {len(cp_patterns)} 个对位镜头构成对位链",
                "shots": [cp["shot_id"] for cp in cp_patterns],
                "cpi_scores": [cp["cpi"]["CPI"] for cp in cp_patterns],
            })
            conclusions.append(
                f"【对位-反讽链】影片包含 {len(cp_patterns)} 个音画对位镜头，"
                f"形成对位-反讽的叙事模式。这些镜头通过音画矛盾制造叙事张力，"
                f"是影片的核心叙事手法之一。"
            )

            # 对位链路径
            for cp in cp_patterns:
                path_nodes = []
                if cp.get("prev_shots"):
                    path_nodes.extend(cp["prev_shots"][-1:])
                path_nodes.append(cp["shot_id"])
                if cp.get("next_shots"):
                    path_nodes.extend(cp["next_shots"][:1])
                if len(path_nodes) >= 2:
                    graph_paths.append(path_nodes)

        # 模式 2：理论映射闭环
        theory_nodes = self.kg.query(node_type=GraphNodeType.THEORY_CONCEPT.value)
        nko_nodes = self.kg.query(node_type=GraphNodeType.NKO.value)

        theory_coverage = {}
        for nko in nko_nodes:
            neighbors = self.kg.get_neighbors(nko.id, direction="out")
            mapped_theories = [
                n.label for n, e in neighbors
                if e.edge_type == GraphEdgeType.MAPS_TO.value
            ]
            for mt in mapped_theories:
                theory_coverage[mt] = theory_coverage.get(mt, 0) + 1

        if theory_coverage:
            findings.append({
                "pattern": "theory_mapping_loop",
                "description": f"NKO 到理论概念的映射闭环",
                "mappings": theory_coverage,
            })
            top_theories = sorted(theory_coverage, key=theory_coverage.get, reverse=True)[:3]
            conclusions.append(
                f"【理论映射闭环】共 {len(nko_nodes)} 个 NKO 映射到 "
                f"{len(theory_coverage)} 个理论概念。"
                f"最常映射的理论包括：{'、'.join(top_theories)}。"
                f"这表明影片的叙事分析可与经典叙事理论形成有效对话。"
            )

        # 模式 3：镜头节奏模式
        shot_nodes = self.kg.query(node_type=GraphNodeType.SHOT.value)
        if len(shot_nodes) >= 3:
            durations = []
            for shot in shot_nodes:
                dur = shot.properties.get("duration", 0)
                if dur:
                    durations.append(float(dur))

            if durations:
                avg_dur = sum(durations) / len(durations)
                pattern_type = "均匀节奏" if all(abs(d - avg_dur) < avg_dur * 0.3 for d in durations) else "变化节奏"
                findings.append({
                    "pattern": "shot_rhythm",
                    "description": f"镜头节奏模式分析",
                    "avg_duration": avg_dur,
                    "pattern_type": pattern_type,
                })
                conclusions.append(
                    f"【镜头节奏模式】全片 {len(shot_nodes)} 个镜头，"
                    f"平均时长 {avg_dur:.1f}s，节奏类型为「{pattern_type}」。"
                )

        # 模式 4：中心性枢纽
        hubs = self.graph_query.get_narrative_hubs(top_k=5)
        if hubs:
            findings.append({
                "pattern": "centrality_hub",
                "description": "叙事枢纽节点分析",
                "hubs": hubs[:3],
            })
            hub_labels = [f"{h['label']}(度={h['degree']})" for h in hubs[:3]]
            conclusions.append(
                f"【叙事枢纽】图谱中度数最高的节点为：{'、'.join(hub_labels)}。"
                f"这些节点在叙事结构中扮演枢纽角色。"
            )

        confidence = self._compute_pattern_confidence(findings)

        return InferenceResult(
            inference_type="narrative_pattern",
            query="识别叙事模式",
            findings=findings,
            conclusions=conclusions,
            confidence=confidence,
            graph_paths=graph_paths,
        )

    # ================================================================
    # 3. 因果链推理
    # ================================================================

    def trace_causal_chain(
        self,
        source_node_id: str,
        max_depth: int = 6,
    ) -> InferenceResult:
        """
        追踪从指定节点出发的叙事因果链。

        Args:
            source_node_id: 起始节点 ID
            max_depth: 最大追踪深度

        Returns:
            InferenceResult: 因果链推理结果
        """
        findings = []
        graph_paths = []
        conclusions = []

        # 类型 1：沿 temporal_next 追踪叙事顺序
        forward_chain = self.graph_query.find_shot_chain(
            source_node_id, direction="forward", max_steps=max_depth
        )
        backward_chain = self.graph_query.find_shot_chain(
            source_node_id, direction="backward", max_steps=3
        )

        if len(forward_chain) >= 2:
            findings.append({
                "chain_type": "temporal_forward",
                "nodes": forward_chain,
                "labels": [
                    self.kg.get_node(nid).label if self.kg.get_node(nid) else nid
                    for nid in forward_chain
                ],
            })
            graph_paths.append(forward_chain)

        if len(backward_chain) >= 2:
            findings.append({
                "chain_type": "temporal_backward",
                "nodes": backward_chain,
                "labels": [
                    self.kg.get_node(nid).label if self.kg.get_node(nid) else nid
                    for nid in backward_chain
                ],
            })
            graph_paths.append(backward_chain)

        # 类型 2：沿 counterpoint_pair + maps_to 追踪理论因果
        cp_neighbors = self.kg.get_neighbors(source_node_id, direction="both")
        for nbr, edge in cp_neighbors:
            if edge.edge_type == GraphEdgeType.COUNTERPOINT_PAIR.value:
                # 找到 NKO 后的理论映射链
                theory_chain = self.kg.get_neighbors(nbr.id, direction="out")
                theory_path = [source_node_id, nbr.id]
                for tn, te in theory_chain:
                    if te.edge_type == GraphEdgeType.MAPS_TO.value:
                        theory_path.append(tn.id)
                if len(theory_path) >= 2:
                    findings.append({
                        "chain_type": "counterpoint_theory",
                        "nodes": theory_path,
                        "labels": [
                            self.kg.get_node(nid).label if self.kg.get_node(nid) else nid
                            for nid in theory_path
                        ],
                    })
                    graph_paths.append(theory_path)

        # 类型 3：使用基础推理引擎的因果链
        if self.kg.get_node(source_node_id):
            causal_result = self.base_reasoner.find_causal_chain(
                source_node_id, "", max_depth=max_depth
            )
            if causal_result.conclusions:
                for conc in causal_result.conclusions:
                    findings.append({
                        "chain_type": "explicit_causal",
                        "nodes": conc.get("path", []),
                        "labels": conc.get("node_labels", []),
                    })

        # 生成结论
        if findings:
            node_label = (
                self.kg.get_node(source_node_id).label
                if self.kg.get_node(source_node_id)
                else source_node_id
            )
            conclusions.append(
                f"【因果链追踪】以「{node_label}」为起点的因果分析："
                f"共发现 {len(findings)} 条因果路径。"
            )
            for f in findings:
                chain_labels = " → ".join(f.get("labels", [])[:6])
                conclusions.append(
                    f"  - {f['chain_type']}: {chain_labels}"
                )
        else:
            conclusions.append(
                f"以「{source_node_id}」为起点未发现显著的因果链。"
            )

        confidence = min(1.0, len(findings) / 3.0)

        return InferenceResult(
            inference_type="causal_chain",
            query=f"因果链追踪: {source_node_id}",
            findings=findings,
            conclusions=conclusions,
            confidence=confidence,
            graph_paths=graph_paths,
        )

    # ================================================================
    # 4. 理论概念推理
    # ================================================================

    def map_to_theory(self, query: str) -> InferenceResult:
        """
        将图谱结构映射到经典叙事理论概念。

        理论框架：
          - 叙事弧线理论 (Narrative Arc)
          - 音画对位理论 (Audio-Visual Counterpoint)
          - 叙事因果性 (Narrative Causality)
          - 叙事节奏 (Narrative Rhythm)
          - 叙事张力 (Narrative Tension)
        """
        findings = []
        conclusions = []

        # 获取图谱统计
        stats = self.graph_query.get_statistics()
        cp_patterns = self.graph_query.find_counterpoint_patterns()
        nko_nodes = self.kg.query(node_type=GraphNodeType.NKO.value)
        theory_nodes = self.kg.query(node_type=GraphNodeType.THEORY_CONCEPT.value)

        # 1. 叙事弧线分析
        shot_count = len(self.kg.query(node_type=GraphNodeType.SHOT.value))
        scene_count = len(self.kg.query(node_type=GraphNodeType.SCENE.value))
        if shot_count >= 3 and scene_count >= 2:
            arc_type = self._classify_narrative_arc(shot_count, scene_count, cp_patterns)
            findings.append({
                "theory": "narrative_arc",
                "type": arc_type,
                "evidence": {
                    "shots": shot_count,
                    "scenes": scene_count,
                    "counterpoints": len(cp_patterns),
                },
            })
            conclusions.append(
                f"【叙事弧线】根据 {shot_count} 个镜头和 {scene_count} 个场景的分布，"
                f"影片呈现「{arc_type}」的叙事弧线。"
            )

        # 2. 音画对位理论分析
        if cp_patterns:
            avg_cpi = sum(cp["cpi"]["CPI"] for cp in cp_patterns) / len(cp_patterns)
            relation_types = {}
            for cp in cp_patterns:
                rel = cp["cpi"].get("relation", "Unknown")
                relation_types[rel] = relation_types.get(rel, 0) + 1

            findings.append({
                "theory": "audio_visual_counterpoint",
                "avg_cpi": avg_cpi,
                "relation_distribution": relation_types,
                "counterpoint_count": len(cp_patterns),
            })

            dominant_rel = max(relation_types, key=relation_types.get)
            conclusions.append(
                f"【音画对位理论】影片包含 {len(cp_patterns)} 个对位镜头，"
                f"平均 CPI 为 {avg_cpi:.3f}。"
                f" dominant 关系类型为「{dominant_rel}」，"
                f"体现了音画对位理论中{'对位' if 'Counterpoint' in dominant_rel else '互补'}手法的运用。"
            )

        # 3. 理论概念映射分析
        if theory_nodes:
            theory_names = [tn.label for tn in theory_nodes]
            nko_by_theory = defaultdict(int)
            for nko in nko_nodes:
                neighbors = self.kg.get_neighbors(nko.id, direction="out")
                for n, e in neighbors:
                    if e.edge_type == GraphEdgeType.MAPS_TO.value:
                        nko_by_theory[n.label] += 1

            findings.append({
                "theory": "theory_mapping",
                "total_theories": len(theory_nodes),
                "theory_distribution": dict(nko_by_theory),
            })

            if nko_by_theory:
                top_theory = max(nko_by_theory, key=nko_by_theory.get)
                conclusions.append(
                    f"【理论映射】共 {len(nko_nodes)} 个 NKO 映射到 "
                    f"{len(theory_nodes)} 个理论概念。"
                    f"其中「{top_theory}」被引用最多（{nko_by_theory[top_theory]} 次），"
                    f"是影片分析的核心理论视角。"
                )

        # 4. RAG 辅助理论分析
        rag_hits = self.rag.retrieve(query, top_k=3)
        if rag_hits:
            findings.append({
                "theory": "rag_support",
                "rag_hits": [
                    {"title": h.doc.title, "score": h.score}
                    for h in rag_hits
                ],
            })
            conclusions.append(
                f"【文本知识支持】RAG 引擎检索到 {len(rag_hits)} 条相关文本证据，"
                f"为理论分析提供了文献支撑。"
            )

        confidence = min(1.0, len(findings) / 4.0)

        return InferenceResult(
            inference_type="theory_mapping",
            query=query,
            findings=findings,
            conclusions=conclusions,
            confidence=confidence,
            rag_context=[
                {"doc_id": h.doc.doc_id, "title": h.doc.title, "score": h.score}
                for h in rag_hits
            ] if rag_hits else [],
        )

    def _classify_narrative_arc(
        self,
        shot_count: int,
        scene_count: int,
        cp_patterns: list,
    ) -> str:
        """分类叙事弧线类型"""
        cp_count = len(cp_patterns)
        cp_ratio = cp_count / max(shot_count, 1)

        if cp_ratio > 0.5:
            return "高张力对位弧线"
        elif cp_ratio > 0.3:
            return "中张力复合弧线"
        elif scene_count >= 4:
            return "多场景线性弧线"
        else:
            return "经典三幕弧线"

    # ================================================================
    # 5. 综合推理
    # ================================================================

    def comprehensive_analysis(self, query: str) -> InferenceResult:
        """
        综合推理：结合多种推理能力进行全面分析。

        Args:
            query: 自然语言分析请求

        Returns:
            InferenceResult: 综合推理结果
        """
        all_findings = []
        all_conclusions = []
        all_paths = []

        # 5.1 多跳推理
        multi_hop = self.multi_hop_reasoning(query, max_hops=3)
        all_findings.extend(multi_hop.findings)
        all_conclusions.extend(multi_hop.conclusions)
        all_paths.extend(multi_hop.graph_paths)

        # 5.2 叙事模式
        patterns = self.infer_narrative_patterns()
        all_findings.extend(patterns.findings)
        all_conclusions.extend(patterns.conclusions)

        # 5.3 理论映射
        theory = self.map_to_theory(query)
        all_findings.extend(theory.findings)
        all_conclusions.extend(theory.conclusions)

        # 5.4 因果链（从电影根节点开始）
        film_nodes = self.kg.query(node_type=GraphNodeType.FILM.value)
        if film_nodes:
            causal = self.trace_causal_chain(film_nodes[0].id, max_depth=3)
            all_findings.extend(causal.findings)
            all_conclusions.extend(causal.conclusions)
            all_paths.extend(causal.graph_paths)

        # 综合结论
        summary = (
            f"本次综合推理共执行 4 类推理任务，"
            f"产生 {len(all_findings)} 条发现和 {len(all_conclusions)} 条结论。"
        )
        all_conclusions.insert(0, summary)

        confidence = min(
            1.0,
            (multi_hop.confidence + patterns.confidence + theory.confidence) / 3.0
        )

        return InferenceResult(
            inference_type="comprehensive",
            query=query,
            findings=all_findings,
            conclusions=all_conclusions,
            confidence=confidence,
            graph_paths=all_paths[:15],
            rag_context=theory.rag_context,
        )

    # ================================================================
    # 辅助方法
    # ================================================================

    def _compute_pattern_confidence(self, findings: list[dict]) -> float:
        if not findings:
            return 0.0
        pattern_types = set(f["pattern"] for f in findings)
        coverage = len(pattern_types) / 4.0  # 4 种模式
        evidence_density = min(1.0, len(findings) / 3.0)
        return min(1.0, 0.4 * coverage + 0.6 * evidence_density)

    def _init_narrative_rules(self) -> list[DeductionRule]:
        """初始化叙事推理规则"""
        return [
            DeductionRule(
                name="counterpoint_implies_irony",
                premises=[("counterpoint_result", "relation", "Counterpoint / Irony (音画对位/反讽)")],
                conclusion={
                    "theory_concept": "counterpoint_irony",
                    "description": "音画对位关系隐含叙事反讽",
                },
                confidence=0.85,
            ),
            DeductionRule(
                name="high_cpi_implies_tension",
                premises=[("counterpoint_result", "CPI", 0.65)],
                conclusion={
                    "theory_concept": "narrative_tension",
                    "description": "高 CPI 值暗示叙事张力",
                },
                confidence=0.8,
            ),
        ]
