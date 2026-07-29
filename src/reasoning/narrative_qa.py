"""
叙事问答系统 (Narrative Q&A System)
====================================
融合知识图谱查询 + RAG 检索增强，实现面向电影叙事的智能问答。

问答流程：
  1. 问题理解：解析用户意图，确定问答类型
  2. 图谱查询：从叙事知识图谱中提取结构化证据
  3. RAG 检索：从知识库中检索相关文档段落
  4. 证据融合：整合图谱证据与文本证据
  5. 回答生成：基于融合证据生成结构化回答

问答类型：
  - factual    : 事实型问答（某镜头/场景的属性）
  - relational : 关系型问答（节点间的叙事关系）
  - causal     : 因果型问答（叙事因果链）
  - thematic   : 主题型问答（音画对位、理论映射）
  - comparative: 比较型问答（多镜头/场景对比）
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional
import re

from src.ai.knowledge_graph import KnowledgeGraph, KGNode
from src.ai.rag import RAGEngine, KnowledgeDoc, RetrievalHit
from src.graph.query import NarrativeGraphQuery
from src.graph.schema import GraphNodeType, GraphEdgeType


# ================================================================
# 问答结果
# ================================================================

@dataclass
class QAAnswer:
    """叙事问答结果"""
    question: str
    qa_type: str                                        # factual / relational / causal / thematic / comparative
    answer: str                                         # 生成的回答文本
    confidence: float = 0.0                             # 回答置信度 [0,1]
    graph_evidence: list[dict[str, Any]] = field(default_factory=list)   # 图谱证据
    rag_evidence: list[dict[str, Any]] = field(default_factory=list)     # RAG 证据
    reasoning_steps: list[str] = field(default_factory=list)            # 推理步骤
    suggested_questions: list[str] = field(default_factory=list)        # 建议追问

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "qa_type": self.qa_type,
            "answer": self.answer,
            "confidence": self.confidence,
            "graph_evidence": self.graph_evidence,
            "rag_evidence": self.rag_evidence,
            "reasoning_steps": self.reasoning_steps,
            "suggested_questions": self.suggested_questions,
        }


# ================================================================
# 问题分类器
# ================================================================

class QuestionClassifier:
    """
    将自然语言问题分类为问答类型。
    基于关键词规则 + 启发式判断。
    """

    FACTUAL_KEYWORDS = [
        "什么", "多少", "几个", "哪些", "是谁", "哪个",
        "时长", "数量", "编号", "id", "ID",
        "what", "how many", "which", "who",
    ]

    RELATIONAL_KEYWORDS = [
        "关系", "关联", "连接", "之间", "联系", "链接",
        "path", "between", "connection", "relation",
        "前后", "之后", "之前", "顺序",
    ]

    CAUSAL_KEYWORDS = [
        "原因", "导致", "因为", "所以", "引发", "引起",
        "因果", "造成", "促使", "带来",
        "why", "cause", "reason", "leads to",
    ]

    THEMATIC_KEYWORDS = [
        "主题", "对位", "对位", "反讽", "理论", "概念",
        "映射", "情感", "情绪", "氛围", "基调",
        "counterpoint", "theme", "theory", "concept", "emotion",
        "音画", "音乐", "画面", "对白",
    ]

    COMPARATIVE_KEYWORDS = [
        "比较", "对比", "区别", "差异", "相似", "不同",
        "compare", "vs", "versus", "difference", "similar",
        "哪个更", "更", "最",
    ]

    @classmethod
    def classify(cls, question: str) -> tuple[str, float]:
        """
        分类问题，返回 (类型, 置信度)
        """
        q_lower = question.lower()

        scores: dict[str, float] = {
            "factual": cls._score(q_lower, cls.FACTUAL_KEYWORDS),
            "relational": cls._score(q_lower, cls.RELATIONAL_KEYWORDS),
            "causal": cls._score(q_lower, cls.CAUSAL_KEYWORDS),
            "thematic": cls._score(q_lower, cls.THEMATIC_KEYWORDS),
            "comparative": cls._score(q_lower, cls.COMPARATIVE_KEYWORDS),
        }

        best_type = max(scores, key=scores.get)
        best_score = scores[best_type]

        if best_score == 0:
            return "factual", 0.3

        confidence = min(1.0, best_score / 3.0)
        return best_type, confidence

    @staticmethod
    def _score(text: str, keywords: list[str]) -> float:
        return sum(1 for kw in keywords if kw.lower() in text)


# ================================================================
# 叙事问答系统
# ================================================================

class NarrativeQA:
    """
    叙事问答系统

    用法：
        qa = NarrativeQA(kg_query=graph_query, rag_engine=rag)
        answer = qa.ask("电影中有哪些对位镜头？")
    """

    def __init__(
        self,
        kg_query: NarrativeGraphQuery,
        rag_engine: Optional[RAGEngine] = None,
    ):
        self.kg_query = kg_query
        self.kg = kg_query.kg
        self.rag = rag_engine or RAGEngine()
        self.classifier = QuestionClassifier()
        self._suggestion_templates = self._init_suggestion_templates()

    # ================================================================
    # 主入口
    # ================================================================

    def ask(self, question: str) -> QAAnswer:
        """
        针对叙事知识图谱回答用户问题

        Args:
            question: 自然语言问题

        Returns:
            QAAnswer: 结构化问答结果
        """
        qa_type, type_conf = self.classifier.classify(question)
        reasoning_steps = [f"问题分类 → {qa_type}（置信度 {type_conf:.2f}）"]

        # 图谱证据
        graph_evidence = self._extract_graph_evidence(question, qa_type)
        if graph_evidence:
            reasoning_steps.append(
                f"图谱检索 → 获取 {len(graph_evidence)} 条结构化证据"
            )

        # RAG 证据
        rag_hits = self.rag.retrieve(question, top_k=5)
        rag_evidence = [
            {
                "doc_id": h.doc.doc_id,
                "title": h.doc.title,
                "content": h.doc.content[:200],
                "score": h.score,
                "matched_terms": h.matched_terms,
            }
            for h in rag_hits
        ]
        if rag_evidence:
            reasoning_steps.append(
                f"RAG 检索 → 获取 {len(rag_evidence)} 条文本证据"
            )

        # 生成回答
        answer_text = self._generate_answer(
            question, qa_type, graph_evidence, rag_hits
        )
        reasoning_steps.append(f"回答生成 → 融合图谱+RAG证据")

        # 计算置信度
        confidence = self._compute_confidence(graph_evidence, rag_hits, type_conf)

        # 建议追问
        suggestions = self._generate_suggestions(question, qa_type, graph_evidence)

        return QAAnswer(
            question=question,
            qa_type=qa_type,
            answer=answer_text,
            confidence=confidence,
            graph_evidence=graph_evidence,
            rag_evidence=rag_evidence,
            reasoning_steps=reasoning_steps,
            suggested_questions=suggestions,
        )

    # ================================================================
    # 图谱证据提取
    # ================================================================

    def _extract_graph_evidence(
        self, question: str, qa_type: str
    ) -> list[dict[str, Any]]:
        """根据问题类型从图谱提取结构化证据"""
        evidence: list[dict[str, Any]] = []

        # 提取问题中的实体引用（镜头ID/场景ID）
        entities = self._extract_entities(question)

        if qa_type == "factual":
            evidence.extend(self._factual_query(entities, question))
        elif qa_type == "relational":
            evidence.extend(self._relational_query(entities, question))
        elif qa_type == "causal":
            evidence.extend(self._causal_query(entities, question))
        elif qa_type == "thematic":
            evidence.extend(self._thematic_query(entities, question))
        elif qa_type == "comparative":
            evidence.extend(self._comparative_query(entities, question))

        # 通用兜底：搜索匹配的节点
        if not evidence:
            evidence.extend(self._fallback_query(question))

        return evidence

    def _extract_entities(self, text: str) -> dict[str, list[str]]:
        """从文本中提取实体引用"""
        entities = {
            "shots": [],
            "scenes": [],
            "nodes": [],
        }
        shot_pattern = re.findall(r"S-\d+|shot[_\s]*\d+", text, re.IGNORECASE)
        scene_pattern = re.findall(r"SC-\d+|scene[_\s]*\d+", text, re.IGNORECASE)

        for s in shot_pattern:
            shot_id = s.upper().replace("SHOT_", "S-").replace("SHOT ", "S-")
            entities["shots"].append(shot_id)
            entities["nodes"].append(f"shot:{shot_id}")

        for sc in scene_pattern:
            scene_id = sc.upper().replace("SCENE_", "SC-").replace("SCENE ", "SC-")
            entities["scenes"].append(scene_id)
            entities["nodes"].append(f"scene:{scene_id}")

        return entities

    # ---------- 各类查询 ----------

    def _factual_query(
        self, entities: dict, question: str
    ) -> list[dict[str, Any]]:
        evidence = []
        for node_id in entities.get("nodes", []):
            node = self.kg.get_node(node_id)
            if node:
                evidence.append({
                    "source": "graph",
                    "node_id": node.id,
                    "node_type": node.node_type,
                    "label": node.label,
                    "properties": node.properties,
                })
        # 通用节点搜索
        if not evidence:
            for node in self.kg.nodes():
                if node.label and node.label.lower() in question.lower():
                    evidence.append({
                        "source": "graph",
                        "node_id": node.id,
                        "node_type": node.node_type,
                        "label": node.label,
                        "properties": node.properties,
                    })
        return evidence

    def _relational_query(
        self, entities: dict, question: str
    ) -> list[dict[str, Any]]:
        evidence = []
        node_ids = entities.get("nodes", [])

        if len(node_ids) >= 2:
            path = self.kg_query.find_shortest_path(node_ids[0], node_ids[1])
            if path:
                path_details = []
                for nid in path:
                    node = self.kg.get_node(nid)
                    if node:
                        path_details.append({
                            "id": node.id,
                            "label": node.label,
                            "type": node.node_type,
                        })
                evidence.append({
                    "source": "graph",
                    "query_type": "shortest_path",
                    "path": path_details,
                    "length": len(path),
                })
        elif len(node_ids) == 1:
            neighbors = self.kg.get_neighbors(node_ids[0], direction="both")
            for n, edge in neighbors[:10]:
                evidence.append({
                    "source": "graph",
                    "query_type": "neighbors",
                    "node_id": n.id,
                    "label": n.label,
                    "edge_type": edge.edge_type,
                })

        # 时间顺序查询
        if any(kw in question.lower() for kw in ["前", "后", "顺序", "next", "before", "after"]):
            for node_id in node_ids:
                chain = self.kg_query.find_shot_chain(node_id, direction="forward", max_steps=3)
                if len(chain) > 1:
                    chain_labels = []
                    for nid in chain:
                        node = self.kg.get_node(nid)
                        if node:
                            chain_labels.append(node.label)
                    evidence.append({
                        "source": "graph",
                        "query_type": "temporal_chain",
                        "chain": chain_labels,
                    })
        return evidence

    def _causal_query(
        self, entities: dict, question: str
    ) -> list[dict[str, Any]]:
        evidence = []
        node_ids = entities.get("nodes", [])

        # 查找因果相关的边
        for node_id in node_ids:
            neighbors = self.kg.get_neighbors(node_id, direction="both")
            for n, edge in neighbors:
                if edge.edge_type in ("causal_link", "counterpoint_pair"):
                    evidence.append({
                        "source": "graph",
                        "query_type": "causal",
                        "from": node_id,
                        "to": n.id,
                        "edge_type": edge.edge_type,
                    })

        # 对位镜头 → NKO 因果关联
        cp_patterns = self.kg_query.find_counterpoint_patterns()
        for cp in cp_patterns:
            shot_id = cp["shot_id"]
            if shot_id in node_ids or not node_ids:
                evidence.append({
                    "source": "graph",
                    "query_type": "counterpoint_causal",
                    "shot": shot_id,
                    "nko": cp.get("nko"),
                    "cpi_relation": cp["cpi"].get("relation"),
                })
        return evidence

    def _thematic_query(
        self, entities: dict, question: str
    ) -> list[dict[str, Any]]:
        evidence = []

        # 查找对位模式
        cp_patterns = self.kg_query.find_counterpoint_patterns()
        for cp in cp_patterns:
            evidence.append({
                "source": "graph",
                "query_type": "counterpoint_pattern",
                "shot": cp["shot_id"],
                "cpi": cp["cpi"],
                "scene": cp.get("scene"),
                "nko": cp.get("nko"),
            })

        # 查找理论概念节点
        theory_nodes = self.kg.query(node_type=GraphNodeType.THEORY_CONCEPT.value)
        for tn in theory_nodes:
            evidence.append({
                "source": "graph",
                "query_type": "theory_concept",
                "concept": tn.label,
                "properties": tn.properties,
            })

        # 查找 NKO 节点
        nko_nodes = self.kg.query(node_type=GraphNodeType.NKO.value)
        for nko in nko_nodes:
            evidence.append({
                "source": "graph",
                "query_type": "nko",
                "title": nko.label,
                "analysis_type": nko.properties.get("analysis_type"),
                "conclusion": nko.properties.get("conclusion", "")[:200],
            })
        return evidence

    def _comparative_query(
        self, entities: dict, question: str
    ) -> list[dict[str, Any]]:
        evidence = []
        node_ids = entities.get("nodes", [])

        # 多节点属性对比
        comparison_nodes = []
        for node_id in node_ids:
            node = self.kg.get_node(node_id)
            if node:
                comparison_nodes.append({
                    "id": node.id,
                    "label": node.label,
                    "type": node.node_type,
                    "properties": node.properties,
                })

        if len(comparison_nodes) >= 2:
            evidence.append({
                "source": "graph",
                "query_type": "comparison",
                "nodes": comparison_nodes,
            })

        # 中心性对比
        hubs = self.kg_query.get_narrative_hubs(top_k=5)
        evidence.append({
            "source": "graph",
            "query_type": "centrality_ranking",
            "hubs": hubs,
        })
        return evidence

    def _fallback_query(self, question: str) -> list[dict[str, Any]]:
        """兜底：尝试从图谱中找到与问题关键词匹配的节点"""
        evidence = []
        keywords = re.findall(r"[\u4e00-\u9fa5]+|[a-zA-Z]+", question)

        for node in self.kg.nodes():
            node_text = f"{node.label} {node.node_type} {str(node.properties)}".lower()
            if any(kw.lower() in node_text for kw in keywords if len(kw) >= 2):
                evidence.append({
                    "source": "graph",
                    "query_type": "keyword_match",
                    "node_id": node.id,
                    "label": node.label,
                    "type": node.node_type,
                })

        # 图谱统计作为兜底
        if not evidence:
            stats = self.kg_query.get_statistics()
            evidence.append({
                "source": "graph",
                "query_type": "statistics",
                "stats": stats,
            })
        return evidence

    # ================================================================
    # 回答生成
    # ================================================================

    def _generate_answer(
        self,
        question: str,
        qa_type: str,
        graph_evidence: list[dict],
        rag_hits: list[RetrievalHit],
    ) -> str:
        """基于融合证据生成回答"""
        parts: list[str] = []

        # 图谱证据部分
        if graph_evidence:
            graph_text = self._format_graph_evidence(graph_evidence, qa_type)
            if graph_text:
                parts.append("【图谱证据】\n" + graph_text)

        # RAG 证据部分
        if rag_hits:
            rag_text = self._format_rag_evidence(rag_hits)
            if rag_text:
                parts.append("【文本知识】\n" + rag_text)

        # 生成结论
        conclusion = self._compose_conclusion(question, qa_type, graph_evidence, rag_hits)
        if conclusion:
            parts.append("【回答】\n" + conclusion)

        if not parts:
            return (
                f"关于「{question}」，当前知识库中暂未找到足够的证据。"
                f"建议先构建更完整的叙事图谱或注入更多领域知识。"
            )

        return "\n\n".join(parts)

    def _format_graph_evidence(
        self, evidence: list[dict], qa_type: str
    ) -> str:
        lines = []
        for i, ev in enumerate(evidence[:5], 1):
            src_type = ev.get("query_type", ev.get("source", "unknown"))
            if "node_id" in ev:
                lines.append(
                    f"  [{i}] 节点 {ev['node_id']}：{ev.get('label', '')}"
                    f"（类型：{ev.get('node_type', '')}）"
                )
            elif "path" in ev:
                path_str = " → ".join(p.get("label", p.get("id", "")) for p in ev["path"])
                lines.append(f"  [{i}] 最短路径：{path_str}（{ev['length']} 跳）")
            elif "chain" in ev:
                lines.append(f"  [{i}] 时间链：{' → '.join(ev['chain'])}")
            elif "concept" in ev:
                lines.append(f"  [{i}] 理论概念：{ev['concept']}")
            elif "title" in ev:
                lines.append(f"  [{i}] NKO：{ev['title']}（{ev.get('analysis_type', '')}）")
            elif "nodes" in ev:
                lines.append(f"  [{i}] 对比 {len(ev['nodes'])} 个节点")
            elif "stats" in ev:
                stats = ev["stats"]
                lines.append(
                    f"  [{i}] 图谱统计：{stats['total_nodes']} 节点 + {stats['total_edges']} 边"
                )
            elif "hubs" in ev:
                for j, h in enumerate(ev["hubs"][:3], 1):
                    lines.append(f"  [{i}.{j}] {h['label']}（度={h['degree']}）")
            else:
                lines.append(f"  [{i}] {src_type}: {str(ev)[:100]}")

        return "\n".join(lines)

    def _format_rag_evidence(self, hits: list[RetrievalHit]) -> str:
        lines = []
        for i, hit in enumerate(hits[:3], 1):
            doc = hit.doc
            excerpt = doc.content[:150].replace("\n", " ")
            lines.append(
                f"  [{i}] 《{doc.title}》"
                f"（相关度 {hit.score:.3f}）\n"
                f"      {excerpt}"
            )
        return "\n".join(lines)

    def _compose_conclusion(
        self,
        question: str,
        qa_type: str,
        graph_evidence: list[dict],
        rag_hits: list[RetrievalHit],
    ) -> str:
        """根据问答类型生成结论"""
        if qa_type == "factual":
            return self._conclude_factual(question, graph_evidence)
        elif qa_type == "relational":
            return self._conclude_relational(question, graph_evidence)
        elif qa_type == "causal":
            return self._conclude_causal(question, graph_evidence)
        elif qa_type == "thematic":
            return self._conclude_thematic(question, graph_evidence)
        elif qa_type == "comparative":
            return self._conclude_comparative(question, graph_evidence)
        return ""

    def _conclude_factual(self, question: str, evidence: list[dict]) -> str:
        if not evidence:
            return f"未找到与「{question}」相关的事实信息。"
        node_evs = [e for e in evidence if "properties" in e]
        if node_evs:
            parts = []
            for ne in node_evs[:3]:
                props = ne["properties"]
                summary = f"节点 {ne['label']}："
                key_props = {k: v for k, v in props.items() if k != "node_type"}
                summary += ", ".join(f"{k}={v}" for k, v in list(key_props.items())[:5])
                parts.append(summary)
            return "根据图谱中的事实信息：\n" + "\n".join(parts)
        return f"关于「{question}」的事实，请参见上方图谱证据。"

    def _conclude_relational(self, question: str, evidence: list[dict]) -> str:
        path_evs = [e for e in evidence if e.get("query_type") == "shortest_path"]
        chain_evs = [e for e in evidence if e.get("query_type") == "temporal_chain"]
        if path_evs:
            pe = path_evs[0]
            path_labels = [p.get("label", p.get("id", "")) for p in pe["path"]]
            return (
                f"在叙事图谱中，两个节点之间的最短路径为："
                f"{' → '.join(path_labels)}（共 {pe['length']} 跳）。"
            )
        if chain_evs:
            ce = chain_evs[0]
            return (
                f"镜头时间链为：{' → '.join(ce['chain'])}。"
                f"这反映了叙事的线性推进顺序。"
            )
        return f"关于「{question}」的关系，请参见上方图谱证据。"

    def _conclude_causal(self, question: str, evidence: list[dict]) -> str:
        cp_evs = [e for e in evidence if e.get("query_type") == "counterpoint_causal"]
        if cp_evs:
            parts = []
            for ce in cp_evs:
                parts.append(
                    f"镜头 {ce['shot']} 被识别为「{ce['cpi_relation']}」，"
                    f"关联 NKO：{ce.get('nko', '无')}"
                )
            return (
                "从音画对位的因果关系来看：\n"
                + "\n".join(parts)
                + "\n\n这些对位镜头通过音画矛盾制造叙事张力，是推动叙事发展的重要手法。"
            )
        return f"关于「{question}」的因果关系，请参见上方图谱证据。"

    def _conclude_thematic(self, question: str, evidence: list[dict]) -> str:
        cp_evs = [e for e in evidence if e.get("query_type") == "counterpoint_pattern"]
        nko_evs = [e for e in evidence if e.get("query_type") == "nko"]
        theory_evs = [e for e in evidence if e.get("query_type") == "theory_concept"]

        parts = []
        if cp_evs:
            parts.append(
                f"当前图谱中识别出 {len(cp_evs)} 个音画对位（Counterpoint）镜头，"
                f"这些镜头的音画关系制造了叙事张力。"
            )
        if nko_evs:
            types = set(e.get("analysis_type", "") for e in nko_evs)
            parts.append(
                f"共生成 {len(nko_evs)} 个叙事知识对象（NKO），"
                f"分析类型包括：{', '.join(t for t in types if t)}。"
            )
        if theory_evs:
            concepts = [e["concept"] for e in theory_evs]
            parts.append(
                f"映射到的理论概念包括：{', '.join(concepts)}。"
            )

        if parts:
            return "综合图谱中的主题分析：\n" + "\n".join(parts)
        return f"关于「{question}」的主题分析，请参见上方图谱证据。"

    def _conclude_comparative(self, question: str, evidence: list[dict]) -> str:
        comp_evs = [e for e in evidence if e.get("query_type") == "comparison"]
        if comp_evs:
            ce = comp_evs[0]
            nodes = ce["nodes"]
            if len(nodes) >= 2:
                labels = [n["label"] for n in nodes]
                return f"对比 {len(nodes)} 个节点：{', '.join(labels)}。请参见上方证据详情。"
        return f"关于「{question}」的比较，请参见上方图谱证据。"

    # ================================================================
    # 置信度计算
    # ================================================================

    def _compute_confidence(
        self,
        graph_evidence: list[dict],
        rag_hits: list[RetrievalHit],
        type_conf: float,
    ) -> float:
        graph_score = min(1.0, len(graph_evidence) / 5.0) * 0.5
        rag_score = 0.0
        if rag_hits:
            top3 = rag_hits[:3]
            avg = sum(h.score for h in top3) / max(len(top3), 1)
            rag_score = min(1.0, avg) * 0.3
        type_score = type_conf * 0.2
        return min(1.0, graph_score + rag_score + type_score)

    # ================================================================
    # 建议追问
    # ================================================================

    def _generate_suggestions(
        self, question: str, qa_type: str, evidence: list[dict]
    ) -> list[str]:
        templates = self._suggestion_templates.get(qa_type, [])
        suggestions = []

        # 基于证据动态生成
        cp_evs = [e for e in evidence if e.get("query_type") == "counterpoint_pattern"]
        if cp_evs:
            shot_ids = [e["shot"] for e in cp_evs[:2]]
            for sid in shot_ids:
                shot_label = sid.replace("shot:", "")
                suggestions.append(f"镜头 {shot_label} 的前后镜头是什么？")
                suggestions.append(f"分析镜头 {shot_label} 的音画关系")

        # 通用建议
        for t in templates[:2]:
            suggestions.append(t)

        return suggestions[:4]

    def _init_suggestion_templates(self) -> dict[str, list[str]]:
        return {
            "factual": [
                "电影中一共有多少个镜头？",
                "列出所有场景的基本信息",
            ],
            "relational": [
                "镜头之间的时间顺序是怎样的？",
                "哪些镜头在叙事上是相连的？",
            ],
            "causal": [
                "音画对位如何推动叙事？",
                "哪些事件存在因果关系？",
            ],
            "thematic": [
                "影片的整体音画风格是什么？",
                "有哪些叙事理论可以映射到这部电影？",
            ],
            "comparative": [
                "对比不同场景的时长与节奏",
                "比较各镜头的音画关系差异",
            ],
        }
