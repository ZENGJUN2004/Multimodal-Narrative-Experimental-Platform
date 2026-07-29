"""
叙事智能体基类 (Narrative Agent Base)
======================================
继承通用 Agent 基类，提供叙事分析专用的共享能力：
  - 知识图谱访问
  - RAG 检索
  - 图谱查询
  - 报告格式化
  - 跨 Agent 通信协议

三大专业 Agent 均继承此类。
"""

from __future__ import annotations
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from src.ai.agent import Agent
from src.ai.knowledge_graph import KnowledgeGraph
from src.ai.rag import RAGEngine
from src.graph.query import NarrativeGraphQuery


# ================================================================
# Agent 分析报告
# ================================================================

@dataclass
class AgentReport:
    """单个 Agent 的分析报告"""
    agent_name: str
    agent_role: str                                    # cinematography / audio_visual / dramatic_metaphor
    question: str
    summary: str = ""
    findings: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    conclusions: list[str] = field(default_factory=list)
    confidence: float = 0.0
    sub_reports: dict[str, Any] = field(default_factory=dict)  # 子分析结果
    cross_references: list[str] = field(default_factory=list)  # 对其他 Agent 结果的引用

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "agent_role": self.agent_role,
            "question": self.question,
            "summary": self.summary,
            "findings": self.findings,
            "evidence": self.evidence,
            "conclusions": self.conclusions,
            "confidence": self.confidence,
            "sub_reports": self.sub_reports,
            "cross_references": self.cross_references,
        }


# ================================================================
# 叙事智能体基类
# ================================================================

class NarrativeAgent(Agent):
    """
    叙事分析智能体基类

    继承 Agent 生命周期，注入知识图谱和 RAG 能力，
    为三大专业 Agent 提供共享的叙事分析工具集。
    """

    def __init__(
        self,
        name: str,
        role: str,
        capabilities: Optional[list[str]] = None,
        knowledge_graph: Optional[KnowledgeGraph] = None,
        rag_engine: Optional[RAGEngine] = None,
    ):
        default_caps = capabilities or self._default_capabilities()
        super().__init__(name=name, capabilities=default_caps)
        self.role = role  # cinematography / audio_visual / dramatic_metaphor
        self.kg = knowledge_graph or KnowledgeGraph()
        self.kg_query = NarrativeGraphQuery(self.kg)
        self.rag = rag_engine or RAGEngine()

        # 跨 Agent 通信：存储其他 Agent 的报告供引用
        self._peer_reports: dict[str, AgentReport] = {}

    def _default_capabilities(self) -> list[str]:
        """子类可覆盖以提供默认能力列表"""
        return ["graph_query", "rag_retrieval", "pattern_analysis"]

    # ================================================================
    # 跨 Agent 通信
    # ================================================================

    def receive_peer_report(self, report: AgentReport) -> None:
        """接收其他 Agent 的分析报告，用于交叉引用"""
        self._peer_reports[report.agent_role] = report

    def get_peer_report(self, role: str) -> Optional[AgentReport]:
        """获取指定角色的 peer 报告"""
        return self._peer_reports.get(role)

    # ================================================================
    # Agent 生命周期实现
    # ================================================================

    def perceive(self, observation: Any) -> dict[str, Any]:
        """感知：缓存观察数据到上下文"""
        if isinstance(observation, dict):
            self._context = dict(observation)
        else:
            self._context = {"raw": observation}
        self._context["_graph_stats"] = self.kg_query.get_statistics()
        return self._context

    def understand_task(self, instruction: str) -> dict[str, Any]:
        """理解任务：解析查询意图和目标"""
        return {
            "instruction": instruction,
            "role": self.role,
            "graph_available": self.kg.node_count > 0,
            "rag_docs": self.rag.describe().get("doc_count", 0),
        }

    @abstractmethod
    def analyze(self, question: str) -> AgentReport:
        """
        核心分析方法——子类必须实现。
        接收问题，返回结构化的 AgentReport。
        """
        ...

    def execute(self, task: dict[str, Any]) -> AgentReport:
        """执行：调用 analyze 方法"""
        return self.analyze(task.get("instruction", ""))

    def produce_result(self, intermediate: AgentReport) -> AgentReport:
        """产出：添加元数据后返回"""
        report = intermediate
        if not report.agent_name:
            report.agent_name = self.name
        if not report.agent_role:
            report.agent_role = self.role
        return report

    def run(self, observation: Any, instruction: str) -> AgentReport:
        """完整运行：感知 → 理解 → 分析 → 产出"""
        self.perceive(observation)
        task = self.understand_task(instruction)
        report = self.execute(task)
        return self.produce_result(report)

    # ================================================================
    # 共享工具方法
    # ================================================================

    def _rag_search(self, query: str, top_k: int = 3) -> list:
        """RAG 检索"""
        return self.rag.retrieve(query, top_k=top_k)

    def _get_graph_stats(self) -> dict:
        """获取图谱统计"""
        return self.kg_query.get_statistics()

    def _get_node_count_by_type(self, node_type: str) -> int:
        """按类型统计节点"""
        nodes = self.kg.query(node_type=node_type)
        return len(nodes)

    def _get_rag_hits(self, query: str, top_k: int = 3) -> list:
        """获取 RAG 检索结果，容错处理"""
        try:
            return self.rag.retrieve(query, top_k=top_k)
        except Exception:
            return []

    def _format_evidence(self, evidence_list: list[dict]) -> list[str]:
        """格式化证据列表为可读文本"""
        formatted = []
        for ev in evidence_list[:5]:
            src_type = ev.get("query_type", "unknown")
            if "label" in ev:
                formatted.append(f"  - [{src_type}] {ev['label']}")
            elif "path_labels" in ev:
                path_str = " → ".join(ev["path_labels"])
                formatted.append(f"  - [{src_type}] {path_str}")
            elif "concept" in ev:
                formatted.append(f"  - [{src_type}] 理论概念: {ev['concept']}")
            elif "title" in ev:
                formatted.append(f"  - [{src_type}] NKO: {ev['title']}")
            else:
                formatted.append(f"  - [{src_type}] {str(ev)[:100]}")
        return formatted

    def _build_cross_reference(
        self, peer_role: str, topic: str, detail: str = ""
    ) -> str:
        """构建对 peer Agent 的交叉引用"""
        return f"[引用 {peer_role} Agent] {topic}: {detail}".strip()
