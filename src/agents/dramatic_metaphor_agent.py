"""
戏剧隐喻智能体 (Dramatic Metaphor Agent)
==========================================
专业分析电影的戏剧隐喻和主题维度：
  - 叙事知识对象 (NKO) 分析
  - 理论概念映射（英雄旅程/三幕结构/主题编码）
  - 人物关系网络
  - 叙事弧线分析
  - 跨模态符号关联
  - 文化隐喻解码
"""

from __future__ import annotations
from typing import Any, Optional
from collections import defaultdict

from .narrative_agent import NarrativeAgent, AgentReport
from src.graph.schema import GraphNodeType, GraphEdgeType, NODE_LABELS


class DramaticMetaphorAgent(NarrativeAgent):
    """
    戏剧隐喻分析智能体

    用法：
        agent = DramaticMetaphorAgent(kg, rag)
        report = agent.analyze("分析这部电影的戏剧隐喻")
    """

    def __init__(self, knowledge_graph=None, rag_engine=None):
        super().__init__(
            name="DramaticMetaphorAgent",
            role="dramatic_metaphor",
            capabilities=[
                "nko_analysis",
                "theory_mapping",
                "character_network",
                "narrative_arc",
                "metaphor_decoding",
            ],
            knowledge_graph=knowledge_graph,
            rag_engine=rag_engine,
        )

    def analyze(self, question: str) -> AgentReport:
        """执行戏剧隐喻全维度分析"""
        findings = []
        evidence = []
        conclusions = []
        sub_reports = {}

        # 1. 叙事知识对象分析
        nko_analysis = self._analyze_narrative_knowledge_objects()
        findings.extend(nko_analysis["findings"])
        evidence.extend(nko_analysis["evidence"])
        sub_reports["nko_analysis"] = nko_analysis
        conclusions.append(nko_analysis.get("summary", ""))

        # 2. 理论概念映射分析
        theory_analysis = self._analyze_theory_concepts()
        findings.extend(theory_analysis["findings"])
        evidence.extend(theory_analysis["evidence"])
        sub_reports["theory_concepts"] = theory_analysis
        conclusions.append(theory_analysis.get("summary", ""))

        # 3. 人物关系网络分析
        character_analysis = self._analyze_character_network()
        findings.extend(character_analysis["findings"])
        evidence.extend(character_analysis["evidence"])
        sub_reports["character_network"] = character_analysis
        conclusions.append(character_analysis.get("summary", ""))

        # 4. 叙事弧线分析
        arc_analysis = self._analyze_narrative_arc()
        findings.extend(arc_analysis["findings"])
        evidence.extend(arc_analysis["evidence"])
        sub_reports["narrative_arc"] = arc_analysis
        conclusions.append(arc_analysis.get("summary", ""))

        # 5. RAG 辅助隐喻解码
        rag_hits = self._rag_search(question, top_k=3)
        if rag_hits:
            findings.append({
                "type": "rag_metaphor_reference",
                "count": len(rag_hits),
                "titles": [h.doc.title for h in rag_hits],
            })
            conclusions.append(
                f"参考 {len(rag_hits)} 篇叙事学与电影理论文本，"
                f"辅助隐喻解码。"
            )

        # 交叉引用
        cross_refs = []
        cinem_peer = self.get_peer_report("cinematography")
        if cinem_peer:
            cross_refs.append(self._build_cross_reference(
                "cinematography",
                "镜头语言分析",
                f"隐喻表达依赖镜头语言作为载体"
            ))
        av_peer = self.get_peer_report("audio_visual")
        if av_peer:
            cross_refs.append(self._build_cross_reference(
                "audio_visual",
                "音画关系分析",
                f"音画对位是隐喻传达的重要手段"
            ))

        confidence = self._compute_confidence(findings)
        summary = self._compose_summary(conclusions)

        return AgentReport(
            agent_name=self.name,
            agent_role=self.role,
            question=question,
            summary=summary,
            findings=findings,
            evidence=evidence,
            conclusions=conclusions,
            confidence=confidence,
            sub_reports=sub_reports,
            cross_references=cross_refs,
        )

    # ================================================================
    # 子分析方法
    # ================================================================

    def _analyze_narrative_knowledge_objects(self) -> dict:
        """叙事知识对象 (NKO) 分析"""
        nkos = self.kg.query(node_type=GraphNodeType.NKO.value)

        if not nkos:
            return {"findings": [], "evidence": [], "summary": "无 NKO 数据"}

        nko_summaries = []
        for nko in nkos:
            nko_info = {
                "id": nko.id,
                "label": nko.label,
                "title": nko.properties.get("title", ""),
                "description": nko.properties.get("description", "")[:80],
                "nko_type": nko.properties.get("nko_type", ""),
            }
            nko_summaries.append(nko_info)

        # 关联统计
        linked_theories = defaultdict(int)
        for nko in nkos:
            neighbors = self.kg.get_neighbors(nko.id, direction="out")
            for neighbor, edge in neighbors:
                if edge.edge_type == GraphEdgeType.MAPS_TO.value:
                    linked_theories[neighbor.label] += 1

        findings = [{
            "type": "nko_analysis",
            "total_nkos": len(nkos),
            "nko_summaries": nko_summaries,
        }]
        evidence = [{
            "query_type": "nko_list",
            "count": len(nkos),
            "samples": nko_summaries[:3],
        }]

        summary = (
            f"共识别 {len(nkos)} 个叙事知识对象（NKO）。"
            f"{nko_summaries[0]['title'] if nko_summaries else '无'} "
            f"是主要的叙事分析锚点。"
        )

        return {
            "findings": findings,
            "evidence": evidence,
            "summary": summary,
            "details": {"nkos": nko_summaries, "linked_theories": dict(linked_theories)},
        }

    def _analyze_theory_concepts(self) -> dict:
        """理论概念映射分析"""
        theories = self.kg.query(node_type=GraphNodeType.THEORY_CONCEPT.value)

        if not theories:
            return {"findings": [], "evidence": [], "summary": "无理论概念映射"}

        theory_stats = {}
        for theory in theories:
            # 统计被引用次数
            neighbors = self.kg.get_neighbors(theory.id, direction="in")
            ref_count = sum(
                1 for _, edge in neighbors
                if edge.edge_type == GraphEdgeType.MAPS_TO.value
            )
            theory_stats[theory.label] = {
                "refs": ref_count,
                "ontology_id": theory.properties.get("ontology_id", ""),
                "description": theory.properties.get("description", "")[:100],
            }

        sorted_theories = sorted(
            theory_stats.items(), key=lambda x: x[1]["refs"], reverse=True
        )

        findings = [{
            "type": "theory_concept_analysis",
            "total_theories": len(theories),
            "top_theories": [
                {"label": t[0], **t[1]}
                for t in sorted_theories[:5]
            ],
        }]
        evidence = []
        for label, stats in sorted_theories[:5]:
            evidence.append({
                "query_type": "theory_mapping",
                "theory": label,
                "refs": stats["refs"],
                "description": stats["description"],
            })

        if sorted_theories:
            top = sorted_theories[0]
            summary = (
                f"共 {len(theories)} 个理论概念参与映射。"
                f"引用最多的理论是「{top[0]}」"
                f"（{top[1]['refs']} 次引用），"
                f"对应 L1 本体术语 {top[1]['ontology_id']}。"
            )
        else:
            summary = "暂无理论映射数据。"

        return {
            "findings": findings,
            "evidence": evidence,
            "summary": summary,
            "details": {"theories": theory_stats},
        }

    def _analyze_character_network(self) -> dict:
        """人物关系网络分析"""
        characters = self.kg.query(node_type=GraphNodeType.CHARACTER.value)

        if not characters:
            return {"findings": [], "evidence": [], "summary": "无人物数据"}

        char_summaries = []
        for char in characters:
            neighbors_out = self.kg.get_neighbors(char.id, direction="out")
            neighbors_in = self.kg.get_neighbors(char.id, direction="in")
            # 关系数量
            dialogue_count = sum(
                1 for n, e in neighbors_out
                if n.properties.get("nko_type") == "dialogue"
            )
            char_summaries.append({
                "id": char.id,
                "label": char.label,
                "relations_out": len(neighbors_out),
                "relations_in": len(neighbors_in),
                "dialogue_count": dialogue_count,
            })

        # 识别人物关系簇
        clusters = self._detect_character_clusters(characters)

        findings = [{
            "type": "character_network",
            "total_characters": len(characters),
            "clusters": len(clusters),
            "characters": char_summaries,
        }]
        evidence = []
        for cs in char_summaries[:3]:
            evidence.append({
                "query_type": "character_detail",
                "name": cs["label"],
                "relations": cs["relations_out"] + cs["relations_in"],
            })

        summary = (
            f"共 {len(characters)} 个人物，{len(clusters)} 个人物关系簇。"
            f"核心人物：「{char_summaries[0]['label']}」"
            f"（度={char_summaries[0]['relations_out'] + char_summaries[0]['relations_in']}）。"
        )

        return {
            "findings": findings,
            "evidence": evidence,
            "summary": summary,
            "details": {
                "characters": char_summaries,
                "clusters": clusters,
            },
        }

    def _detect_character_clusters(self, characters) -> list[list[str]]:
        """检测人物关系簇"""
        if len(characters) < 2:
            return [[c.id for c in characters]] if characters else []

        # 构建人物关系图
        char_ids = {c.id for c in characters}
        adjacency = defaultdict(set)

        for char in characters:
            neighbors = self.kg.get_neighbors(char.id, direction="out")
            for n, _ in neighbors:
                if n.id in char_ids:
                    adjacency[char.id].add(n.id)
                    adjacency[n.id].add(char.id)

        # BFS 找连通分量
        visited = set()
        clusters = []
        for cid in char_ids:
            if cid not in visited:
                cluster = []
                queue = [cid]
                visited.add(cid)
                while queue:
                    curr = queue.pop(0)
                    cluster.append(curr)
                    for neighbor in adjacency[curr]:
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append(neighbor)
                clusters.append(cluster)

        return clusters

    def _analyze_narrative_arc(self) -> dict:
        """叙事弧线分析"""
        shots = self.kg.query(node_type=GraphNodeType.SHOT.value)
        scenes = self.kg.query(node_type=GraphNodeType.SCENE.value)
        cp_nodes = self.kg.query(node_type=GraphNodeType.COUNTERPOINT_RESULT.value)

        # 基于场景构建叙事阶段
        if not scenes:
            return {"findings": [], "evidence": [], "summary": "无场景数据"}

        # 三幕结构启发式分析
        n_scenes = len(scenes)
        n_shots = len(shots)

        # 获取第一个和最后一个场景
        first_scene = scenes[0].label if scenes else ""
        last_scene = scenes[-1].label if scenes else ""

        # 分析对位镜头在各阶段的分布
        act1_cp, act2_cp, act3_cp = 0, 0, 0
        for cp in cp_nodes:
            scene = cp.properties.get("scene", "")
            scene_idx = 0
            for i, s in enumerate(scenes):
                if s.id == scene or s.label == scene:
                    scene_idx = i
                    break
            if scene_idx < n_scenes // 3:
                act1_cp += 1
            elif scene_idx < 2 * n_scenes // 3:
                act2_cp += 1
            else:
                act3_cp += 1

        arc_data = {
            "act1": {"scenes": n_scenes // 3, "shots": 0, "counterpoints": act1_cp},
            "act2": {"scenes": n_scenes // 3, "shots": 0, "counterpoints": act2_cp},
            "act3": {
                "scenes": n_scenes - 2 * n_scenes // 3,
                "shots": 0,
                "counterpoints": act3_cp,
            },
        }

        # 计算每幕的镜头数
        shots_per_scene = n_shots / max(n_scenes, 1)
        arc_data["act1"]["shots"] = int(shots_per_scene * arc_data["act1"]["scenes"])
        arc_data["act2"]["shots"] = int(shots_per_scene * arc_data["act2"]["scenes"])
        arc_data["act3"]["shots"] = int(shots_per_scene * arc_data["act3"]["scenes"])

        # 叙事弧线类型判断
        if act1_cp + act2_cp + act3_cp == 0:
            arc_type = "平稳弧线"
            arc_desc = "音画关系均衡，缺乏显著叙事张力转折"
        elif act2_cp > act1_cp and act2_cp > act3_cp:
            arc_type = "中部高潮弧线"
            arc_desc = "对位手法集中于中段，呈现经典的三幕式张力结构"
        elif act3_cp > act1_cp and act3_cp > act2_cp:
            arc_type = "收束型弧线"
            arc_desc = "对位手法集中于结尾，呈现渐进式张力收束"
        elif act1_cp > act2_cp and act1_cp > act3_cp:
            arc_type = "开放型弧线"
            arc_desc = "对位手法集中于开篇，建立强叙事基调"
        else:
            arc_type = "分散型弧线"
            arc_desc = "对位手法分散于各幕，叙事张力分布均匀"

        findings = [{
            "type": "narrative_arc",
            "arc_type": arc_type,
            "arc_description": arc_desc,
            "three_act": arc_data,
            "total_shots": n_shots,
            "total_scenes": n_scenes,
        }]
        evidence = [{
            "query_type": "three_act_distribution",
            "act1": arc_data["act1"],
            "act2": arc_data["act2"],
            "act3": arc_data["act3"],
        }]

        summary = (
            f"叙事弧线类型为「{arc_type}」。"
            f"三幕分布：第一幕（开）"
            f"{arc_data['act1']['scenes']} 场景/"
            f"{arc_data['act1']['counterpoints']} 对位，"
            f"第二幕（展）"
            f"{arc_data['act2']['scenes']} 场景/"
            f"{arc_data['act2']['counterpoints']} 对位，"
            f"第三幕（合）"
            f"{arc_data['act3']['scenes']} 场景/"
            f"{arc_data['act3']['counterpoints']} 对位。"
            f"{arc_desc}。"
        )

        return {
            "findings": findings,
            "evidence": evidence,
            "summary": summary,
            "details": {
                "arc_type": arc_type,
                "three_act": arc_data,
            },
        }

    def _compute_confidence(self, findings: list[dict]) -> float:
        if not findings:
            return 0.0
        return min(1.0, len(findings) / 5.0)

    def _compose_summary(self, conclusions: list) -> str:
        if not conclusions:
            return "戏剧隐喻分析完成，但未产生显著发现。"
        return "【戏剧隐喻分析】\n" + "\n".join(f"  • {c}" for c in conclusions if c)
