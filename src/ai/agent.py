"""
AI Agent 与 Research Copilot
============================

对应本体术语：
  - A-001 AI Agent        : 能够自主感知、理解任务、调用工具并产出结果的智能代理
  - A-002 Research Copilot: 与研究者协同工作的 AI 智能体

设计要点：
  - Agent 为抽象基类（ABC），定义智能体的标准生命周期接口
  - ResearchCopilot 继承 Agent，实现研究场景下的具体协同能力
  - 不绑定具体大模型，方法返回结构化结果，便于上层编排
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


# ============================================================
# A-001: Agent 抽象基类
# ============================================================

class Agent(ABC):
    """
    AI 智能体基类（A-001）

    定义智能体的标准生命周期：
        感知 (perceive) → 理解任务 (understand_task)
        → 执行 (execute) → 产出结果 (produce_result)

    子类必须实现上述四个抽象方法。本类不持有具体模型，
    仅规定接口契约，便于不同实现（规则型 / LLM 型 / 混合型）互换。
    """

    ONTOLOGY_ID = "A-001"

    def __init__(self, name: str = "Agent", capabilities: Optional[list[str]] = None):
        self.name = name
        # 智能体具备的能力清单，如 ["shot_analysis", "scene_segmentation"]
        self.capabilities: list[str] = list(capabilities or [])
        # 感知到的环境上下文（由 perceive 填充）
        self._context: dict[str, Any] = {}

    # ---------- 生命周期接口 ----------

    @abstractmethod
    def perceive(self, observation: Any) -> dict[str, Any]:
        """
        感知环境：接收原始观察（数据、事件、用户输入等），
        返回结构化的感知结果并存入内部上下文。
        """
        ...

    @abstractmethod
    def understand_task(self, instruction: str) -> dict[str, Any]:
        """
        理解任务：将自然语言或结构化指令解析为可执行的任务描述，
        包含目标、约束、所需工具等。
        """
        ...

    @abstractmethod
    def execute(self, task: dict[str, Any]) -> Any:
        """
        执行任务：依据任务描述调用工具或推理，产生中间产物。
        """
        ...

    @abstractmethod
    def produce_result(self, intermediate: Any) -> Any:
        """
        产出结果：将中间产物整理为最终可交付的分析结果。
        """
        ...

    # ---------- 便捷方法 ----------

    def run(self, observation: Any, instruction: str) -> Any:
        """
        完整运行生命周期：感知 → 理解 → 执行 → 产出。
        子类可覆盖以插入自定义编排逻辑。
        """
        self.perceive(observation)
        task = self.understand_task(instruction)
        intermediate = self.execute(task)
        return self.produce_result(intermediate)

    def describe(self) -> dict[str, Any]:
        """返回智能体的元信息（用于注册、展示、路由）"""
        return {
            "ontology_id": self.ONTOLOGY_ID,
            "name": self.name,
            "capabilities": list(self.capabilities),
        }


# ============================================================
# A-002: Research Copilot
# ============================================================

@dataclass
class MethodSuggestion:
    """方法建议结果"""
    method_name: str                       # 建议的方法名称
    rationale: str                         # 建议理由（理论依据）
    applicable_theory: Optional[str] = None  # 关联的理论框架
    expected_output: Optional[str] = None    # 预期产出类型
    confidence: float = 0.5                  # 建议置信度 [0,1]


@dataclass
class AnalysisReport:
    """分析执行报告"""
    topic: str                             # 分析主题
    method: str                            # 实际采用的方法
    findings: list[dict[str, Any]] = field(default_factory=list)  # 发现列表
    evidence: list[dict[str, Any]] = field(default_factory=list)  # 证据链
    theory_mapping: list[dict[str, Any]] = field(default_factory=list)  # 理论映射
    summary: str = ""                      # 总结


@dataclass
class KnowledgeArtifact:
    """知识生产产物（对应 G-008 叙事知识对象的雏形）"""
    title: str
    content: str
    artifact_type: str = "note"            # note / claim / citation / outline
    citations: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


class ResearchCopilot(Agent):
    """
    研究副驾驶（A-002）

    与研究者协同工作的 AI 智能体，能够：
      - 理解研究意图并建议分析方法（suggest_method）
      - 执行分析并产出带证据的报告（execute_analysis）
      - 辅助知识生产，生成可引用的知识产物（assist_knowledge_production）

    本实现为"规则 + 模板"版本，不依赖外部大模型；
    后续可注入 LLM / RAG / KnowledgeGraph 以增强能力。
    """

    ONTOLOGY_ID = "A-002"

    def __init__(
        self,
        name: str = "ResearchCopilot",
        capabilities: Optional[list[str]] = None,
        knowledge_graph: Any = None,
        theory_mapper: Any = None,
    ):
        default_caps = [
            "method_suggestion",
            "analysis_execution",
            "knowledge_production",
        ]
        super().__init__(name=name, capabilities=capabilities or default_caps)
        # 可选的外部能力组件（避免循环导入，使用 Any 类型）
        self._kg = knowledge_graph
        self._theory_mapper = theory_mapper
        # 方法库：方法名 → 方法元信息
        self._method_library: dict[str, dict[str, Any]] = {
            "narrative_structure_analysis": {
                "description": "叙事结构分析（三幕/五幕/英雄旅程）",
                "applicable_theory": "NARRATIVE_THEORY",
                "requires": ["events", "narrative_units"],
            },
            "shot_style_clustering": {
                "description": "镜头风格聚类分析",
                "applicable_theory": "STYLE_THEORY",
                "requires": ["shots", "visual_features"],
            },
            "character_network_analysis": {
                "description": "人物关系网络分析",
                "applicable_theory": "NARRATIVE_THEORY",
                "requires": ["characters", "dialogues"],
            },
            "cultural_symbol_decoding": {
                "description": "文化符号解码",
                "applicable_theory": "CULTURAL_THEORY",
                "requires": ["symbols", "events"],
            },
            "cognitive_pacing_analysis": {
                "description": "认知节奏分析（注意力/剪辑节奏）",
                "applicable_theory": "COGNITIVE_FILM_THEORY",
                "requires": ["shots", "scenes"],
            },
        }

    # ---------- Agent 生命周期实现 ----------

    def perceive(self, observation: Any) -> dict[str, Any]:
        """感知：将观察对象解析为可用的数据上下文"""
        if isinstance(observation, dict):
            self._context = dict(observation)
        else:
            self._context = {"raw": observation}
        # 探测可用的数据维度
        available = []
        for key in ["shots", "scenes", "events", "characters",
                    "dialogues", "visual_features", "symbols",
                    "narrative_units"]:
            if key in self._context and self._context[key]:
                available.append(key)
        self._context["_available_data"] = available
        return self._context

    def understand_task(self, instruction: str) -> dict[str, Any]:
        """理解任务：通过关键词匹配解析研究意图"""
        instruction_lower = instruction.lower()
        intent_map = {
            "叙事结构": "narrative_structure_analysis",
            "narrative": "narrative_structure_analysis",
            "风格": "shot_style_clustering",
            "style": "shot_style_clustering",
            "人物": "character_network_analysis",
            "character": "character_network_analysis",
            "文化": "cultural_symbol_decoding",
            "cultural": "cultural_symbol_decoding",
            "节奏": "cognitive_pacing_analysis",
            "cognitive": "cognitive_pacing_analysis",
        }
        matched_method = None
        for keyword, method in intent_map.items():
            if keyword in instruction_lower:
                matched_method = method
                break
        return {
            "instruction": instruction,
            "matched_method": matched_method,
            "available_data": self._context.get("_available_data", []),
        }

    def execute(self, task: dict[str, Any]) -> Any:
        """执行：依据匹配到的方法运行分析"""
        method = task.get("matched_method")
        if method and method in self._method_library:
            return self.execute_analysis(
                topic=task["instruction"],
                method=method,
                data=self._context,
            )
        # 未匹配时返回空报告
        return AnalysisReport(
            topic=task["instruction"],
            method="unknown",
            summary="未能匹配到合适的分析方法，请明确研究意图。",
        )

    def produce_result(self, intermediate: Any) -> Any:
        """产出：直接返回分析报告"""
        return intermediate

    # ---------- A-002 核心方法 ----------

    def suggest_method(
        self, research_question: str, available_data: Optional[list[str]] = None
    ) -> list[MethodSuggestion]:
        """
        建议分析方法：根据研究问题与可用数据，推荐适配的方法。

        Args:
            research_question: 研究问题（自然语言）
            available_data: 可用数据维度列表，如 ["shots", "events"]

        Returns:
            按置信度排序的方法建议列表
        """
        available_data = available_data or self._context.get("_available_data", [])
        question_lower = research_question.lower()
        suggestions: list[MethodSuggestion] = []

        for method_name, meta in self._method_library.items():
            # 基于关键词与描述的相似度匹配
            keywords = [method_name, meta["description"],
                        meta["applicable_theory"].lower()]
            text = " ".join(keywords).lower()
            # 简单的词重叠相似度
            q_tokens = set(_tokenize(question_lower))
            t_tokens = set(_tokenize(text))
            overlap = len(q_tokens & t_tokens)
            sim = overlap / max(len(q_tokens | t_tokens), 1)

            # 数据可用性加分
            requires = meta["requires"]
            data_score = sum(1 for r in requires if r in available_data) / max(len(requires), 1)

            confidence = 0.4 * sim + 0.6 * data_score
            if confidence > 0:
                suggestions.append(MethodSuggestion(
                    method_name=method_name,
                    rationale=meta["description"],
                    applicable_theory=meta["applicable_theory"],
                    expected_output="AnalysisReport",
                    confidence=round(confidence, 3),
                ))

        suggestions.sort(key=lambda s: s.confidence, reverse=True)
        return suggestions

    def execute_analysis(
        self,
        topic: str,
        method: str,
        data: Optional[dict[str, Any]] = None,
    ) -> AnalysisReport:
        """
        执行分析：依据指定方法对数据进行分析，产出带证据的报告。

        Args:
            topic: 分析主题
            method: 方法名称（须在方法库中）
            data: 分析数据，缺省时使用已感知的上下文
        """
        data = data if data is not None else self._context
        meta = self._method_library.get(method)
        if meta is None:
            return AnalysisReport(topic=topic, method=method,
                                  summary=f"未知方法: {method}")

        report = AnalysisReport(
            topic=topic,
            method=method,
            summary=f"已基于「{meta['description']}」完成分析。",
        )

        # 依据方法类型提取发现与证据
        if method == "narrative_structure_analysis":
            events = data.get("events", [])
            report.findings.append({
                "finding": f"识别到 {len(events)} 个叙事事件",
                "theory": "NARRATIVE_THEORY",
            })
            if events:
                report.evidence.append({"source": "events", "count": len(events)})
        elif method == "shot_style_clustering":
            shots = data.get("shots", [])
            report.findings.append({
                "finding": f"对 {len(shots)} 个镜头进行风格聚类",
                "theory": "STYLE_THEORY",
            })
            if shots:
                report.evidence.append({"source": "shots", "count": len(shots)})
        elif method == "character_network_analysis":
            chars = data.get("characters", [])
            report.findings.append({
                "finding": f"构建包含 {len(chars)} 个人物的关系网络",
                "theory": "NARRATIVE_THEORY",
            })
            if chars:
                report.evidence.append({"source": "characters", "count": len(chars)})
        elif method == "cultural_symbol_decoding":
            symbols = data.get("symbols", [])
            report.findings.append({
                "finding": f"解码 {len(symbols)} 个文化符号",
                "theory": "CULTURAL_THEORY",
            })
            if symbols:
                report.evidence.append({"source": "symbols", "count": len(symbols)})
        elif method == "cognitive_pacing_analysis":
            shots = data.get("shots", [])
            scenes = data.get("scenes", [])
            avg_shot_len = (sum(len(s) for s in shots) / len(shots)) if shots else 0
            report.findings.append({
                "finding": f"平均镜头时长 {avg_shot_len:.2f}，场景数 {len(scenes)}",
                "theory": "COGNITIVE_FILM_THEORY",
            })
            report.evidence.append({"source": "shots", "count": len(shots)})

        # 若注入了理论映射器，补充理论映射
        if self._theory_mapper is not None:
            try:
                mappings = []
                for ev in data.get("events", []):
                    mappings.extend(self._theory_mapper.map_event(ev))
                report.theory_mapping = [m.__dict__ for m in mappings]
            except Exception:
                pass

        return report

    def assist_knowledge_production(
        self,
        report: AnalysisReport,
        artifact_type: str = "note",
    ) -> KnowledgeArtifact:
        """
        辅助知识生产：将分析报告整理为可引用的知识产物。

        Args:
            report: 分析执行报告
            artifact_type: 产物类型 (note / claim / citation / outline)
        """
        findings_text = "; ".join(
            f.get("finding", "") for f in report.findings
        )
        citations = [
            e.get("source", "") for e in report.evidence if e.get("source")
        ]
        tags = [report.method]
        for f in report.findings:
            if f.get("theory"):
                tags.append(f["theory"])

        content = (
            f"【主题】{report.topic}\n"
            f"【方法】{report.method}\n"
            f"【发现】{findings_text}\n"
            f"【总结】{report.summary}\n"
        )
        if report.evidence:
            content += "【证据】" + ", ".join(
                f"{e.get('source')}({e.get('count','')})" for e in report.evidence
            ) + "\n"

        return KnowledgeArtifact(
            title=f"{report.topic} - 知识笔记",
            content=content,
            artifact_type=artifact_type,
            citations=citations,
            tags=tags,
        )


# ============================================================
# 辅助函数
# ============================================================

def _tokenize(text: str) -> list[str]:
    """简易分词：按空格与标点切分，过滤空串"""
    import re
    return [t for t in re.split(r"[\s_,，。、;；:：()（）\-]+", text) if t]
