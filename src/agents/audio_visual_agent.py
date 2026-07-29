"""
音画关系智能体 (Audio-Visual Agent)
====================================
专业分析电影的音画关系维度：
  - 对位模式识别（Counterpoint/Irony）
  - 互补模式识别（Complementarity）
  - 同步模式识别（Parallelism）
  - CPI 统计分析（均值/分布/类型占比）
  - 音画张力分析（对位镜头的叙事张力贡献）
  - 理论映射（音画对位理论）
"""

from __future__ import annotations
from typing import Any, Optional
from collections import defaultdict

from .narrative_agent import NarrativeAgent, AgentReport
from src.graph.schema import GraphNodeType, GraphEdgeType


class AudioVisualAgent(NarrativeAgent):
    """
    音画关系分析智能体

    用法：
        agent = AudioVisualAgent(kg, rag)
        report = agent.analyze("分析这部电影的音画关系")
    """

    def __init__(self, knowledge_graph=None, rag_engine=None):
        super().__init__(
            name="AudioVisualAgent",
            role="audio_visual",
            capabilities=[
                "counterpoint_detection",
                "cpi_analysis",
                "tension_analysis",
                "theory_mapping",
            ],
            knowledge_graph=knowledge_graph,
            rag_engine=rag_engine,
        )

    def analyze(self, question: str) -> AgentReport:
        """执行音画关系全维度分析"""
        findings = []
        evidence = []
        conclusions = []
        sub_reports = {}

        # 1. CPI 统计分析
        cpi_stats = self._analyze_cpi_statistics()
        findings.extend(cpi_stats["findings"])
        evidence.extend(cpi_stats["evidence"])
        sub_reports["cpi_statistics"] = cpi_stats
        conclusions.append(cpi_stats.get("summary", ""))

        # 2. 对位模式识别
        counterpoint = self._detect_counterpoint_patterns()
        findings.extend(counterpoint["findings"])
        evidence.extend(counterpoint["evidence"])
        sub_reports["counterpoint"] = counterpoint
        conclusions.append(counterpoint.get("summary", ""))

        # 3. 关系类型分布
        relation_dist = self._analyze_relation_distribution()
        findings.extend(relation_dist["findings"])
        evidence.extend(relation_dist["evidence"])
        sub_reports["relation_distribution"] = relation_dist
        conclusions.append(relation_dist.get("summary", ""))

        # 4. 理论映射
        theory_map = self._analyze_theory_mapping()
        findings.extend(theory_map["findings"])
        evidence.extend(theory_map["evidence"])
        sub_reports["theory_mapping"] = theory_map
        conclusions.append(theory_map.get("summary", ""))

        # 5. RAG 辅助
        rag_hits = self._rag_search(question, top_k=3)
        if rag_hits:
            findings.append({
                "type": "rag_av_reference",
                "count": len(rag_hits),
                "titles": [h.doc.title for h in rag_hits],
            })

        # 交叉引用
        cross_refs = []
        cinem_peer = self.get_peer_report("cinematography")
        if cinem_peer:
            cross_refs.append(self._build_cross_reference(
                "cinematography",
                "镜头语言分析",
                f"音画关系需结合镜头序列理解"
            ))
        drama_peer = self.get_peer_report("dramatic_metaphor")
        if drama_peer:
            cross_refs.append(self._build_cross_reference(
                "dramatic_metaphor",
                "戏剧隐喻分析",
                f"音画对位常服务于戏剧隐喻表达"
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

    def _analyze_cpi_statistics(self) -> dict:
        """CPI 统计分析"""
        cp_nodes = self.kg.query(node_type=GraphNodeType.COUNTERPOINT_RESULT.value)
        cpi_values = []
        for cp in cp_nodes:
            cpi = cp.properties.get("CPI", 0)
            cpi_values.append(float(cpi))

        if not cpi_values:
            return {"findings": [], "evidence": [], "summary": "无 CPI 数据"}

        avg = sum(cpi_values) / len(cpi_values)
        min_val = min(cpi_values)
        max_val = max(cpi_values)
        variance = sum((c - avg) ** 2 for c in cpi_values) / len(cpi_values)
        std = variance ** 0.5

        findings = [{
            "type": "cpi_statistics",
            "total_shots_analyzed": len(cpi_values),
            "cpi_mean": round(avg, 3),
            "cpi_std": round(std, 3),
            "cpi_min": round(min_val, 3),
            "cpi_max": round(max_val, 3),
        }]
        evidence = [{
            "query_type": "cpi_distribution",
            "values": [round(v, 3) for v in cpi_values[:10]],
        }]

        summary = (
            f"共分析 {len(cpi_values)} 个镜头的 CPI 值，"
            f"均值 {avg:.3f}，标准差 {std:.3f}，"
            f"范围 [{min_val:.3f}, {max_val:.3f}]。"
        )

        return {
            "findings": findings,
            "evidence": evidence,
            "summary": summary,
            "details": {"cpi_values": cpi_values},
        }

    def _detect_counterpoint_patterns(self) -> dict:
        """对位模式识别"""
        cp_patterns = self.kg_query.find_counterpoint_patterns()

        if not cp_patterns:
            return {"findings": [], "evidence": [], "summary": "未发现对位镜头"}

        # 分析对位镜头的上下文
        counterpoint_shots = []
        for cp in cp_patterns:
            cpi = cp["cpi"]
            counterpoint_shots.append({
                "shot": cp["shot_id"],
                "cpi": cpi["CPI"],
                "relation": cpi.get("relation", ""),
                "prev": cp.get("prev_shots", []),
                "next": cp.get("next_shots", []),
                "scene": cp.get("scene"),
                "nko": cp.get("nko"),
            })

        avg_cpi = sum(cp["cpi"]["CPI"] for cp in cp_patterns) / len(cp_patterns)

        findings = [{
            "type": "counterpoint_detection",
            "counterpoint_count": len(cp_patterns),
            "avg_cpi": round(avg_cpi, 3),
            "shots": counterpoint_shots,
        }]
        evidence = []
        for cs in counterpoint_shots:
            evidence.append({
                "query_type": "counterpoint_detail",
                "shot": cs["shot"],
                "cpi": cs["cpi"],
                "relation": cs["relation"],
            })

        # 分析对位在序列中的位置
        if counterpoint_shots:
            first_cp = counterpoint_shots[0]
            position_note = (
                f"对位镜头 {first_cp['shot']} 位于序列中部，"
                f"前接 {len(first_cp['prev'])} 个镜头，后承 {len(first_cp['next'])} 个镜头。"
            )
        else:
            position_note = ""

        summary = (
            f"识别到 {len(cp_patterns)} 个音画对位镜头"
            f"（平均 CPI={avg_cpi:.3f}）。{position_note}"
            f"对位手法通过音画矛盾制造叙事张力。"
        )

        return {
            "findings": findings,
            "evidence": evidence,
            "summary": summary,
            "details": {"counterpoint_shots": counterpoint_shots},
        }

    def _analyze_relation_distribution(self) -> dict:
        """音画关系类型分布"""
        cp_nodes = self.kg.query(node_type=GraphNodeType.COUNTERPOINT_RESULT.value)
        relation_counts = defaultdict(int)
        cpi_by_relation = defaultdict(list)

        for cp in cp_nodes:
            rel = cp.properties.get("relation", "Unknown")
            cpi = cp.properties.get("CPI", 0)
            relation_counts[rel] += 1
            cpi_by_relation[rel].append(float(cpi))

        if not relation_counts:
            return {"findings": [], "evidence": [], "summary": "无关系数据"}

        total = sum(relation_counts.values())
        distribution = {}
        for rel, count in relation_counts.items():
            avg_cpi = sum(cpi_by_relation[rel]) / max(len(cpi_by_relation[rel]), 1)
            distribution[rel] = {
                "count": count,
                "ratio": round(count / total, 3),
                "avg_cpi": round(avg_cpi, 3),
            }

        findings = [{
            "type": "relation_distribution",
            "total": total,
            "distribution": distribution,
        }]
        evidence = [{
            "query_type": "relation_distribution",
            "distribution": distribution,
        }]

        dominant = max(distribution, key=lambda k: distribution[k]["count"])
        summary = (
            f"音画关系分布：共 {total} 个镜头，"
            f"其中「{dominant}」占比最高"
            f"（{distribution[dominant]['count']}/{total}，"
            f"平均 CPI={distribution[dominant]['avg_cpi']:.3f}）。"
        )

        return {
            "findings": findings,
            "evidence": evidence,
            "summary": summary,
            "details": {"distribution": distribution},
        }

    def _analyze_theory_mapping(self) -> dict:
        """音画对位理论映射"""
        nko_nodes = self.kg.query(node_type=GraphNodeType.NKO.value)

        theory_counts = defaultdict(int)
        theory_cpis = defaultdict(list)

        for nko in nko_nodes:
            neighbors = self.kg.get_neighbors(nko.id, direction="out")
            for n, edge in neighbors:
                if edge.edge_type == GraphEdgeType.MAPS_TO.value:
                    theory_counts[n.label] += 1
                    # 查找关联的 CPI
                    cpi_neighbors = self.kg.get_neighbors(nko.id, direction="in")
                    for cn, ce in cpi_neighbors:
                        if ce.edge_type == GraphEdgeType.COUNTERPOINT_PAIR.value:
                            cpi_val = cn.properties.get("CPI", 0)
                            theory_cpis[n.label].append(float(cpi_val))

        if not theory_counts:
            return {"findings": [], "evidence": [], "summary": "无理论映射"}

        findings = [{
            "type": "theory_mapping",
            "total_theories": len(theory_counts),
            "theory_distribution": dict(theory_counts),
        }]
        evidence = []
        for theory, count in sorted(theory_counts.items(), key=lambda x: -x[1])[:5]:
            evidence.append({
                "query_type": "theory_mapping",
                "theory": theory,
                "count": count,
                "avg_cpi": round(
                    sum(theory_cpis.get(theory, [0])) /
                    max(len(theory_cpis.get(theory, [])), 1), 3
                ),
            })

        top_theory = max(theory_counts, key=theory_counts.get)
        summary = (
            f"共 {len(theory_counts)} 个理论概念被映射，"
            f"其中「{top_theory}」引用最多（{theory_counts[top_theory]} 次）。"
            f"音画对位分析与经典叙事理论形成有效对话。"
        )

        return {
            "findings": findings,
            "evidence": evidence,
            "summary": summary,
            "details": {
                "theories": dict(theory_counts),
                "cpi_by_theory": {
                    k: [round(v, 3) for v in vs]
                    for k, vs in theory_cpis.items()
                },
            },
        }

    def _compute_confidence(self, findings: list[dict]) -> float:
        if not findings:
            return 0.0
        return min(1.0, len(findings) / 4.0)

    def _compose_summary(self, conclusions: list) -> str:
        if not conclusions:
            return "音画关系分析完成，但未产生显著发现。"
        return "【音画关系分析】\n" + "\n".join(f"  • {c}" for c in conclusions if c)
