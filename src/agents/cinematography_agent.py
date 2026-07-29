"""
镜头语言智能体 (Cinematography Agent)
======================================
专业分析电影的镜头语言维度：
  - 景别分析（特写/近景/中景/全景/远景）
  - 运镜分析（推拉摇移跟/固定镜头）
  - 剪辑节奏（平均镜头时长/镜头时长分布/剪辑频率）
  - 镜头序列分析（时间链/因果链/对位链）
  - 叙事枢纽识别（度中心性/介数中心性）
  - 风格聚类（均匀节奏/变化节奏/长镜头风格）
"""

from __future__ import annotations
from typing import Any, Optional

from .narrative_agent import NarrativeAgent, AgentReport
from src.graph.schema import GraphNodeType, GraphEdgeType, NODE_LABELS


class CinematographyAgent(NarrativeAgent):
    """
    镜头语言分析智能体

    用法：
        agent = CinematographyAgent(kg, rag)
        report = agent.analyze("分析这部电影的镜头语言")
    """

    def __init__(self, knowledge_graph=None, rag_engine=None):
        super().__init__(
            name="CinematographyAgent",
            role="cinematography",
            capabilities=[
                "shot_analysis",
                "rhythm_analysis",
                "sequence_analysis",
                "hub_identification",
                "style_classification",
            ],
            knowledge_graph=knowledge_graph,
            rag_engine=rag_engine,
        )

    def analyze(self, question: str) -> AgentReport:
        """执行镜头语言全维度分析"""
        findings = []
        evidence = []
        conclusions = []
        sub_reports = {}

        # 1. 镜头基本统计
        shot_stats = self._analyze_shot_statistics()
        findings.extend(shot_stats["findings"])
        evidence.extend(shot_stats["evidence"])
        sub_reports["shot_statistics"] = shot_stats
        conclusions.append(shot_stats.get("summary", ""))

        # 2. 剪辑节奏分析
        rhythm = self._analyze_rhythm()
        findings.extend(rhythm["findings"])
        evidence.extend(rhythm["evidence"])
        sub_reports["rhythm"] = rhythm
        conclusions.append(rhythm.get("summary", ""))

        # 3. 镜头序列分析
        sequence = self._analyze_sequences()
        findings.extend(sequence["findings"])
        evidence.extend(sequence["evidence"])
        sub_reports["sequences"] = sequence
        conclusions.append(sequence.get("summary", ""))

        # 4. 叙事枢纽识别
        hubs = self._identify_hubs()
        findings.extend(hubs["findings"])
        evidence.extend(hubs["evidence"])
        sub_reports["hubs"] = hubs
        conclusions.append(hubs.get("summary", ""))

        # 5. RAG 辅助风格分析
        rag_hits = self._rag_search(question, top_k=3)
        if rag_hits:
            findings.append({
                "type": "rag_style_reference",
                "count": len(rag_hits),
                "titles": [h.doc.title for h in rag_hits],
            })
            conclusions.append(
                f"参考 {len(rag_hits)} 篇相关文本知识，"
                f"辅助镜头语言分析。"
            )

        # 交叉引用：音频关系 Agent
        cross_refs = []
        av_peer = self.get_peer_report("audio_visual")
        if av_peer:
            cross_refs.append(
                self._build_cross_reference(
                    "audio_visual",
                    "音画关系分析",
                    f"镜头语言分析与音画对位结果互补"
                )
            )

        # 计算置信度
        confidence = self._compute_confidence(findings)

        # 综合摘要
        summary = self._compose_summary(findings, conclusions)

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

    def _analyze_shot_statistics(self) -> dict:
        """镜头基本统计分析"""
        shots = self.kg.query(node_type=GraphNodeType.SHOT.value)
        scenes = self.kg.query(node_type=GraphNodeType.SCENE.value)

        durations = []
        for shot in shots:
            dur = shot.properties.get("duration", 0)
            if dur:
                durations.append(float(dur))

        avg_dur = sum(durations) / max(len(durations), 1)
        min_dur = min(durations) if durations else 0
        max_dur = max(durations) if durations else 0

        findings = [{
            "type": "shot_statistics",
            "total_shots": len(shots),
            "total_scenes": len(scenes),
            "avg_duration": round(avg_dur, 2),
            "min_duration": round(min_dur, 2),
            "max_duration": round(max_dur, 2),
        }]
        evidence = [{
            "query_type": "shot_count",
            "node_type": "shot",
            "count": len(shots),
        }]

        summary = (
            f"影片共 {len(shots)} 个镜头，{len(scenes)} 个场景，"
            f"平均时长 {avg_dur:.1f}s（{min_dur:.1f}s-{max_dur:.1f}s）。"
        )

        return {
            "findings": findings,
            "evidence": evidence,
            "summary": summary,
            "details": {
                "shots": len(shots),
                "scenes": len(scenes),
                "avg_duration": avg_dur,
                "min_duration": min_dur,
                "max_duration": max_dur,
            }
        }

    def _analyze_rhythm(self) -> dict:
        """剪辑节奏分析"""
        shots = self.kg.query(node_type=GraphNodeType.SHOT.value)

        durations = []
        for shot in shots:
            dur = shot.properties.get("duration", 0)
            if dur:
                durations.append(float(dur))

        if not durations:
            return {"findings": [], "evidence": [], "summary": "无镜头数据"}

        avg = sum(durations) / len(durations)
        variance = sum((d - avg) ** 2 for d in durations) / len(durations)
        std = variance ** 0.5

        # 节奏分类
        cv = std / avg if avg > 0 else 1.0  # 变异系数
        if cv < 0.15:
            rhythm_type = "均匀节奏"
            desc = "镜头时长高度一致，营造稳定的叙事节奏"
        elif cv < 0.35:
            rhythm_type = "适度变化节奏"
            desc = "镜头时长有一定变化，叙事节奏富于层次"
        else:
            rhythm_type = "剧烈变化节奏"
            desc = "镜头时长变化剧烈，叙事节奏起伏强烈"

        # 剪辑频率
        cuts_per_minute = len(shots) / max(sum(durations) / 60.0, 0.01)

        findings = [{
            "type": "rhythm_analysis",
            "rhythm_type": rhythm_type,
            "cv": round(cv, 3),
            "cuts_per_minute": round(cuts_per_minute, 1),
            "description": desc,
        }]
        evidence = [{
            "query_type": "rhythm_metrics",
            "cv": round(cv, 3),
            "avg_duration": round(avg, 2),
        }]

        summary = (
            f"剪辑节奏为「{rhythm_type}」"
            f"（变异系数 CV={cv:.3f}），"
            f"剪辑频率 {cuts_per_minute:.1f} 次/分钟。"
            f"{desc}。"
        )

        return {
            "findings": findings,
            "evidence": evidence,
            "summary": summary,
            "details": {
                "rhythm_type": rhythm_type,
                "cv": cv,
                "cuts_per_minute": cuts_per_minute,
            }
        }

    def _analyze_sequences(self) -> dict:
        """镜头序列分析"""
        shots = self.kg.query(node_type=GraphNodeType.SHOT.value)
        if len(shots) < 2:
            return {"findings": [], "evidence": [], "summary": "镜头数不足"}

        # 获取时间链
        first_shot = shots[0]
        chain = self.kg_query.find_shot_chain(
            first_shot.id, direction="forward", max_steps=len(shots)
        )
        chain_labels = []
        for nid in chain:
            node = self.kg.get_node(nid)
            if node:
                chain_labels.append(node.label)

        # 分析序列完整性
        expected = len(shots)
        actual = len(chain)
        completeness = actual / max(expected, 1)

        findings = [{
            "type": "sequence_analysis",
            "chain_length": actual,
            "expected_length": expected,
            "completeness": round(completeness, 2),
        }]
        evidence = [{
            "query_type": "temporal_chain",
            "chain_labels": chain_labels,
        }]

        summary = (
            f"镜头时间链完整度 {completeness:.0%}"
            f"（{actual}/{expected}）。"
            f"序列：{' → '.join(chain_labels)}。"
        )

        return {
            "findings": findings,
            "evidence": evidence,
            "summary": summary,
            "details": {
                "chain": chain_labels,
                "completeness": completeness,
            }
        }

    def _identify_hubs(self) -> dict:
        """叙事枢纽识别"""
        hubs = self.kg_query.get_narrative_hubs(top_k=5)
        betweenness = self.kg_query.compute_betweenness_centrality()

        findings = [{
            "type": "hub_analysis",
            "top_hub": hubs[0] if hubs else None,
            "hub_count": len(hubs),
        }]
        evidence = []
        for h in hubs[:3]:
            evidence.append({
                "query_type": "degree_centrality",
                "label": h["label"],
                "degree": h["degree"],
                "node_type": h["node_type"],
            })

        # 介数中心性 Top 3
        top_betweenness = [b for b in betweenness if b["betweenness"] > 0][:3]

        if hubs:
            top = hubs[0]
            node_type = top.get("node_type", "")
            label = NODE_LABELS.get(node_type, node_type)
            summary = (
                f"叙事枢纽 Top 1:「{top['label']}」"
                f"（{label}，度={top['degree']}）。"
            )
            if top_betweenness:
                tb = top_betweenness[0]
                summary += (
                    f"介数中心性最高的节点为「{tb['label']}」"
                    f"（介数={tb['betweenness']}），"
                    f"是连接不同叙事子图的关键桥梁。"
                )
        else:
            summary = "图谱规模较小，暂无显著枢纽。"

        return {
            "findings": findings,
            "evidence": evidence,
            "summary": summary,
            "details": {
                "degree_hubs": hubs,
                "betweenness_hubs": top_betweenness,
            }
        }

    def _compute_confidence(self, findings: list[dict]) -> float:
        if not findings:
            return 0.0
        return min(1.0, len(findings) / 4.0)

    def _compose_summary(self, findings: list, conclusions: list) -> str:
        """综合摘要"""
        if not conclusions:
            return "镜头语言分析完成，但未产生显著发现。"
        intro = "【镜头语言分析】"
        body = "\n".join(f"  • {c}" for c in conclusions if c)
        return f"{intro}\n{body}"
