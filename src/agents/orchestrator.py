"""
多智能体编排器 (Multi-Agent Orchestrator)
===========================================
协调三大专业 Agent 完成协同分析：
  1. 镜头语言 Agent (CinematographyAgent)
  2. 音画关系 Agent (AudioVisualAgent)
  3. 戏剧隐喻 Agent (DramaticMetaphorAgent)
  4. MLLM 大模型增强 (OpenAI / Anthropic / Google / Ollama 接入)

支持的分析模式：
  - 单 Agent 分析：路由到指定专业 Agent
  - 多 Agent 并行分析：所有 Agent 同时分析，交叉引用
  - 综合报告生成：聚合各 Agent 结果为最终叙事分析报告
  - mllm 增强：关键帧 + Scoreboard JSON 送入多模态大模型
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional

from src.ai.agent import Agent
from src.ai.knowledge_graph import KnowledgeGraph
from src.ai.rag import RAGEngine
from src.reasoning.inference_engine import NarrativeInferenceEngine
from src.graph.query import NarrativeGraphQuery

from .narrative_agent import NarrativeAgent, AgentReport
from .cinematography_agent import CinematographyAgent
from .audio_visual_agent import AudioVisualAgent
from .dramatic_metaphor_agent import DramaticMetaphorAgent
from .mllm_adapter import (
    MLLMConfig, MLLMClient, MLLMAnalysisResult,
    select_critical_frames,
)


# ================================================================
# 编排器报告
# ================================================================

@dataclass
class OrchestratorReport:
    """多智能体综合分析报告"""
    question: str
    mode: str  # single / parallel / comprehensive / mllm
    agent_reports: list[AgentReport] = field(default_factory=list)
    cross_references: list[dict[str, Any]] = field(default_factory=list)
    final_summary: str = ""
    theory_implications: list[dict[str, Any]] = field(default_factory=list)
    narrative_evaluation: dict[str, Any] = field(default_factory=dict)
    # Phase 4 新增: MLLM 大模型深度分析（可选）
    mllm_result: Optional[MLLMAnalysisResult] = None
    # 动态图谱洞察（冲突区/叙事弧线/节奏演变/情感轨迹）
    graph_insights: dict[str, Any] = field(default_factory=dict)
    # 关键帧 shot id 列表
    critical_frames_shot_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "mode": self.mode,
            "agent_reports": [r.to_dict() for r in self.agent_reports],
            "cross_references": self.cross_references,
            "final_summary": self.final_summary,
            "theory_implications": self.theory_implications,
            "narrative_evaluation": self.narrative_evaluation,
            "mllm_result": (
                self.mllm_result.to_dict() if self.mllm_result else None
            ),
            "graph_insights": self.graph_insights,
            "critical_frames_shot_ids": self.critical_frames_shot_ids,
        }

    def format_text(self) -> str:
        """格式化为可读文本报告"""
        lines = []
        lines.append("=" * 70)
        lines.append("  多智能体叙事分析报告 (Multi-Agent Narrative Analysis)")
        lines.append("=" * 70)
        lines.append("")
        lines.append(f"问题：{self.question}")
        lines.append(f"模式：{self.mode}")
        lines.append(f"参与 Agent 数：{len(self.agent_reports)}")
        lines.append("")

        # 各 Agent 报告
        for report in self.agent_reports:
            lines.append("-" * 60)
            lines.append(f"  [{report.agent_name}] (置信度: {report.confidence:.0%})")
            lines.append("-" * 60)
            lines.append(f"  {report.summary}")
            if report.findings:
                lines.append("")
                lines.append("  关键发现：")
                for f in report.findings[:5]:
                    ftype = f.get("type", "")
                    if "total" in f:
                        lines.append(f"    • {ftype}: {f.get('total', '')}")
                    elif "cpi" in ftype:
                        lines.append(f"    • {ftype}: CPI={f.get('cpi_mean', f.get('avg_cpi', 'N/A'))}")
                    elif "count" in f:
                        lines.append(f"    • {ftype}: {f.get('count', '')}")
                    else:
                        lines.append(f"    • {ftype}: {str(f)[:100]}")
            if report.cross_references:
                lines.append("")
                lines.append("  交叉引用：")
                for cr in report.cross_references:
                    lines.append(f"    ↔ {cr}")
            lines.append("")

        # 交叉引用汇总
        if self.cross_references:
            lines.append("=" * 70)
            lines.append("  跨 Agent 交叉引用")
            lines.append("=" * 70)
            for cr in self.cross_references:
                lines.append(f"  [{cr['from']} ↔ {cr['to']}] {cr['detail']}")
            lines.append("")

        # 理论含义
        if self.theory_implications:
            lines.append("=" * 70)
            lines.append("  理论含义 (Theory Implications)")
            lines.append("=" * 70)
            for ti in self.theory_implications:
                lines.append(f"  • {ti['implication']}")
                lines.append(f"    证据来源: {ti.get('evidence', 'N/A')}")
            lines.append("")

        # 叙事学评价
        if self.narrative_evaluation:
            lines.append("=" * 70)
            lines.append("  叙事学综合评价 (Narrative Evaluation)")
            lines.append("=" * 70)
            for k, v in self.narrative_evaluation.items():
                lines.append(f"  • {k}: {str(v)[:150]}")
            lines.append("")

        # 动态图谱洞察
        if self.graph_insights:
            lines.append("=" * 70)
            lines.append("  动态叙事图谱洞察 (Graph Insights)")
            lines.append("=" * 70)
            zones = self.graph_insights.get("conflict_zones", [])
            lines.append(f"  • 高频冲突区（潜台词最丰富区）: {len(zones)} 个")
            for z in zones[:3]:
                tr = z.get("time_range", {})
                lines.append(
                    f"    - {z.get('zone_id')}: "
                    f"{tr.get('start', '?')}s → {tr.get('end', '?')}s"
                    f" (CPI 均值 {z.get('cpi_stats', {}).get('mean', '?')}, "
                    f"{z.get('dominant_conflict_dimension', '')} / "
                    f"{z.get('narrative_risk', '')})"
                )
            arcs = self.graph_insights.get("narrative_arc", [])
            lines.append(f"  • 叙事弧线关键点: {[a.get('arc_name','?') for a in arcs]}")
            for a in arcs:
                lines.append(
                    f"    - {a.get('arc_name')}: {a.get('start_timestamp')}s→{a.get('end_timestamp')}s "
                    f"(强度 {a.get('intensity_score')}, {a.get('scene_count')} 场景)"
                )
            rhythm = self.graph_insights.get("rhythm_evolution", [])
            if rhythm:
                lines.append(f"  • 节奏演变采样点: {len(rhythm)}")
            if self.critical_frames_shot_ids:
                lines.append(
                    f"  • 已自动挑选关键帧 {len(self.critical_frames_shot_ids)} 个: "
                    f"{self.critical_frames_shot_ids[:5]}"
                    f"{'...' if len(self.critical_frames_shot_ids) > 5 else ''}"
                )
            lines.append("")

        # MLLM 大模型深度分析
        if self.mllm_result is not None:
            lines.append("=" * 70)
            lines.append(
                f"  MLLM 深度叙事分析 ({self.mllm_result.provider} / "
                f"{self.mllm_result.model})"
            )
            lines.append("=" * 70)
            if self.mllm_result.error:
                lines.append(f"  ⚠ 错误: {self.mllm_result.error}")
            if self.mllm_result.warnings:
                for w in self.mllm_result.warnings:
                    lines.append(f"  ℹ {w}")
                lines.append("")
            lines.append(f"  [执行摘要] {self.mllm_result.structured.get('executive_summary', '')}")
            lines.append("")
            for block_key in (
                "counterpoint_deep_dive", "theory_mapping",
                "director_style_signature", "uncertainties",
            ):
                val = self.mllm_result.structured.get(block_key)
                if not val:
                    continue
                label_map = {
                    "counterpoint_deep_dive": "  [音画对位深度分析]",
                    "theory_mapping": "  [理论框架映射]",
                    "director_style_signature": "  [导演视听风格指纹]",
                    "uncertainties": "  [不确定判断与置信度]",
                }
                lines.append(f"{label_map.get(block_key, '  ['+block_key+']')}")
                if isinstance(val, list):
                    for i, item in enumerate(val[:6]):
                        if isinstance(item, dict):
                            short = " | ".join(
                                f"{k}={str(v)[:60]}" for k, v in list(item.items())[:3]
                            )
                        else:
                            short = str(item)[:200]
                        lines.append(f"    {i+1}. {short}")
                elif isinstance(val, dict):
                    for k, v in list(val.items())[:5]:
                        lines.append(f"    • {k}: {str(v)[:150]}")
                else:
                    # 长文本分行
                    text = str(val)
                    for i in range(0, len(text), 120):
                        lines.append(f"    {text[i:i+120]}")
                lines.append("")

        # 综合结论
        lines.append("=" * 70)
        lines.append("  综合结论")
        lines.append("=" * 70)
        lines.append(f"  {self.final_summary}")
        lines.append("")

        return "\n".join(lines)


# ================================================================
# 多智能体编排器
# ================================================================

class MultiAgentOrchestrator(Agent):
    """
    多智能体叙事分析编排器

    协调三大专业 Agent 进行协同分析，产出综合报告。
    支持路由到特定 Agent、并行分析、交叉引用等模式。

    用法：
        orchestrator = MultiAgentOrchestrator(kg, rag)
        report = orchestrator.analyze("这部电影的叙事结构如何？", mode="comprehensive")
        print(report.format_text())
    """

    ROUTE_RULES: dict[str, list[str]] = {
        "cinematography": [
            "镜头", "景别", "运镜", "剪辑", "节奏", "镜头语言",
            "shot", "cinematography", "camera", "editing", "rhythm",
            "特写", "近景", "中景", "全景", "远景", "固定镜头",
            "推拉", "摇移", "跟", "特写镜头", "空镜", "长镜头",
            "镜头风格", "影像风格", "视觉语言",
        ],
        "audio_visual": [
            "音画", "对位", "音画关系", "音画对位", "同步", "互补",
            "audio", "visual", "counterpoint", "cpi", "sound",
            "配乐", "音效", "背景音乐", "对白音乐", "音乐",
            "音画同步", "音画对比", "声画",
        ],
        "dramatic_metaphor": [
            "隐喻", "象征", "主题", "叙事", "人物", "角色",
            "metaphor", "theme", "narrative", "character", "symbol",
            "理论", "本体", "英雄旅程", "三幕", "叙事结构",
            "戏剧", "情节", "故事", "原型", "编码", "解码",
            "文化", "意识形态", "叙事弧线",
        ],
    }

    def __init__(
        self,
        knowledge_graph: Optional[KnowledgeGraph] = None,
        rag_engine: Optional[RAGEngine] = None,
        inference_engine: Optional[NarrativeInferenceEngine] = None,
        mllm_config: Optional[MLLMConfig] = None,
    ):
        self.kg = knowledge_graph or KnowledgeGraph()
        self.rag = rag_engine or RAGEngine()
        self.graph_query = NarrativeGraphQuery(self.kg)
        self.inference = inference_engine or NarrativeInferenceEngine(
            graph_query=self.graph_query,
            rag_engine=self.rag,
        )
        self.name = "MultiAgentOrchestrator"
        self.capabilities = [
            "multi_agent_orchestration",
            "agent_routing",
            "cross_referencing",
            "comprehensive_analysis",
            "mllm_cinematic_analysis",  # Phase 4 大模型深度分析
        ]
        self._context: dict[str, Any] = {}

        # 初始化三大专业 Agent
        self.agents: dict[str, NarrativeAgent] = {
            "cinematography": CinematographyAgent(
                knowledge_graph=self.kg, rag_engine=self.rag
            ),
            "audio_visual": AudioVisualAgent(
                knowledge_graph=self.kg, rag_engine=self.rag
            ),
            "dramatic_metaphor": DramaticMetaphorAgent(
                knowledge_graph=self.kg, rag_engine=self.rag
            ),
        }

        # MLLM 多模态大模型客户端 (可选)
        self.mllm_config = mllm_config or MLLMConfig(provider="mock")
        self.mllm_client = MLLMClient(self.mllm_config)

    # ================================================================
    # Agent 生命周期实现
    # ================================================================

    def perceive(self, observation: Any) -> dict[str, Any]:
        """感知：将观察数据传递给所有子 Agent"""
        if isinstance(observation, dict):
            self._context = dict(observation)
        else:
            self._context = {"raw": observation}
        # 传递给所有 Agent
        for agent in self.agents.values():
            agent.perceive(self._context)
        return self._context

    def understand_task(self, instruction: str) -> dict[str, Any]:
        """理解任务：解析问题意图并路由"""
        target_agents = self._route_to_agents(instruction)
        return {
            "instruction": instruction,
            "target_agents": target_agents,
            "mode": "parallel" if len(target_agents) > 1 else "single",
        }

    def execute(self, task: dict[str, Any]) -> OrchestratorReport:
        """执行：调度目标 Agent 执行分析"""
        instruction = task["instruction"]
        target_roles = task["target_agents"]
        mode = task["mode"]

        # 1. 执行目标 Agent
        agent_reports: list[AgentReport] = []
        for role in target_roles:
            agent = self.agents.get(role)
            if agent:
                report = agent.run(self._context, instruction)
                agent_reports.append(report)

        # 2. 交叉引用：将各 Agent 报告互相传递
        self._exchange_reports(agent_reports)

        # 3. 生成交叉引用关系
        cross_refs = self._build_cross_references(agent_reports)

        # 4. 理论含义分析
        theory_implications = self._analyze_theory_implications(agent_reports)

        # 5. 叙事学综合评价
        evaluation = self._evaluate_narrative_quality(agent_reports)

        # 6. 生成最终摘要
        final_summary = self._compose_final_summary(
            instruction, agent_reports, evaluation, theory_implications
        )

        return OrchestratorReport(
            question=instruction,
            mode=mode,
            agent_reports=agent_reports,
            cross_references=cross_refs,
            final_summary=final_summary,
            theory_implications=theory_implications,
            narrative_evaluation=evaluation,
        )

    def produce_result(self, intermediate: OrchestratorReport) -> OrchestratorReport:
        return intermediate

    def run(self, observation: Any, instruction: str) -> OrchestratorReport:
        self.perceive(observation)
        task = self.understand_task(instruction)
        return self.execute(task)

    # ================================================================
    # 核心编排方法
    # ================================================================

    def analyze(
        self,
        question: str,
        mode: str = "comprehensive",
        *,
        film_scoreboard: Optional[dict[str, Any]] = None,
        cpi_results_per_shot: Optional[dict[str, dict]] = None,
        shot_frames: Optional[dict[str, Any]] = None,
    ) -> OrchestratorReport:
        """
        执行多智能体协同分析

        Args:
            question: 叙事分析问题
            mode: 分析模式
                - "cinematography": 仅镜头语言 Agent
                - "audio_visual": 仅音画关系 Agent
                - "dramatic_metaphor": 仅戏剧隐喻 Agent
                - "parallel": 所有 Agent 并行分析，交叉引用
                - "comprehensive": 综合分析（默认）
                - "mllm": 多模态大模型增强（关键帧 + Scoreboard JSON）
            film_scoreboard: (仅 mllm 模式) 符合 TABLE_2_v1 规范的完整评分板
            cpi_results_per_shot: (仅 mllm 模式) 每镜头 CPI 结果字典
            shot_frames: (仅 mllm 模式) 关键帧 {shot_id: PIL.Image.Image | path}

        Returns:
            OrchestratorReport: 多智能体综合报告
        """
        if mode == "mllm":
            return self.analyze_mllm(
                question=question,
                film_scoreboard=film_scoreboard or {},
                cpi_results_per_shot=cpi_results_per_shot or {},
                shot_frames=shot_frames,
            )

        self.perceive({})

        if mode == "cinematography":
            target_roles = ["cinematography"]
        elif mode == "audio_visual":
            target_roles = ["audio_visual"]
        elif mode == "dramatic_metaphor":
            target_roles = ["dramatic_metaphor"]
        elif mode == "parallel":
            target_roles = ["cinematography", "audio_visual", "dramatic_metaphor"]
        elif mode == "comprehensive":
            target_roles = self._route_to_agents(question)
            if len(target_roles) < 2:
                target_roles = ["cinematography", "audio_visual", "dramatic_metaphor"]
        else:
            target_roles = ["cinematography", "audio_visual", "dramatic_metaphor"]

        task = {
            "instruction": question,
            "target_agents": target_roles,
            "mode": mode if mode != "comprehensive" else (
                "parallel" if len(target_roles) > 1 else "single"
            ),
        }

        report = self.execute(task)
        # 附加动态图谱洞察
        report.graph_insights = self._collect_graph_insights()
        return report

    # ----------------------------------------------------------------
    # MLLM 多模态大模型深度分析
    # ----------------------------------------------------------------

    def analyze_mllm(
        self,
        question: str,
        film_scoreboard: dict[str, Any],
        cpi_results_per_shot: dict[str, dict],
        shot_frames: Optional[dict[str, Any]] = None,
    ) -> OrchestratorReport:
        """
        关键帧 + Scoreboard JSON 入模分析模式
        """
        # (0) 图谱洞察准备
        graph_insights = self._collect_graph_insights()

        # (1) 自动挑选关键帧（若用户未显式指定全部帧）
        #     a. 若无真实图像，仍可让 MLLM 使用 mock 分析（prompt 有文本信息）
        cpi_for_selection: dict[str, dict] = dict(cpi_results_per_shot)
        if not cpi_for_selection and film_scoreboard:
            # 从 Scoreboard 反向构造 CPI 均值
            for scene in film_scoreboard.get("scene_scoreboards", []):
                for tl in scene.get("timeline_tracks", {}).get("shots", []):
                    sid = tl.get("shot_id")
                    cpi_val = tl.get("cpi", tl.get("cpi_score"))
                    if not sid or cpi_val is None:
                        continue
                    cpi_for_selection[sid] = {
                        "cpi_mean": cpi_val,
                        "shot_id": sid,
                    }
        critical = select_critical_frames(
            film_scoreboard=film_scoreboard,
            cpi_results_per_shot=cpi_for_selection,
            max_frames=self.mllm_config.max_frames,
        )
        critical_ids = critical if isinstance(critical, list) else list(critical)

        # 只保留关键帧的真实图像
        frames_selected: dict[str, Any] = {}
        if shot_frames:
            for sid in critical_ids:
                if sid in shot_frames:
                    frames_selected[sid] = shot_frames[sid]

        # (2) 先运行三专业 Agent 的分析
        self.perceive({})
        task = {
            "instruction": question,
            "target_agents": ["cinematography", "audio_visual", "dramatic_metaphor"],
            "mode": "parallel",
        }
        base_report = self.execute(task)

        # (3) 调用 MLLM 客户端（会自动 fallback 到 mock 模式）
        mllm_result = self.mllm_client.analyze_scoreboard(
            film_scoreboard=film_scoreboard,
            cpi_results_per_shot=cpi_for_selection,
            graph_insights=graph_insights or None,
            shot_frames=frames_selected or None,
        )

        # (4) 汇总最终摘要
        final_lines = [base_report.final_summary, ""]
        if mllm_result.error:
            final_lines.append(f"(MLLM 错误: {mllm_result.error})")
        exec_sum = mllm_result.structured.get("executive_summary", "")
        if exec_sum:
            final_lines.append("MLLM 深度摘要：")
            for i in range(0, len(exec_sum), 120):
                final_lines.append(f"  {exec_sum[i:i+120]}")
        if mllm_result.warnings:
            for w in mllm_result.warnings:
                final_lines.append(f"- {w}")

        return OrchestratorReport(
            question=question,
            mode="mllm",
            agent_reports=base_report.agent_reports,
            cross_references=base_report.cross_references,
            final_summary="\n".join(final_lines).strip(),
            theory_implications=base_report.theory_implications,
            narrative_evaluation=base_report.narrative_evaluation,
            mllm_result=mllm_result,
            graph_insights=graph_insights,
            critical_frames_shot_ids=critical_ids,
        )

    # ----------------------------------------------------------------
    # 辅助：动态图谱洞察汇总
    # ----------------------------------------------------------------

    def _collect_graph_insights(self) -> dict[str, Any]:
        """将 Phase 3 动态叙事图谱查询结果打包成 insights"""
        insights: dict[str, Any] = {}
        try:
            insights["conflict_zones"] = self.graph_query.find_conflict_zones(
                min_cpi_mean=0.3, min_risk="medium"
            )
        except Exception as e:  # noqa
            insights["conflict_zones"] = []
        try:
            insights["narrative_arc"] = self.graph_query.find_narrative_arc()
        except Exception:
            insights["narrative_arc"] = []
        try:
            insights["rhythm_evolution"] = self.graph_query.find_rhythm_evolution()
        except Exception:
            insights["rhythm_evolution"] = []
        try:
            traj = self.graph_query.find_emotional_trajectory()
            insights["emotional_trajectory"] = (
                traj if isinstance(traj, list) else list(traj)
            )
        except Exception:
            insights["emotional_trajectory"] = []
        return insights

    def describe(self) -> dict[str, Any]:
        """返回编排器元信息"""
        kg_stats = {
            "node_count": self.kg.node_count,
            "edge_count": self.kg.edge_count,
        }
        return {
            "name": self.name,
            "agents": {
                role: agent.describe()
                for role, agent in self.agents.items()
            },
            "route_rules": self.ROUTE_RULES,
            "kg_stats": kg_stats,
            "rag_stats": self.rag.describe(),
        }

    # ================================================================
    # 内部方法
    # ================================================================

    def _route_to_agents(self, question: str) -> list[str]:
        """基于关键词路由到对应的 Agent"""
        question_lower = question.lower()
        scores: dict[str, int] = {}
        for role, keywords in self.ROUTE_RULES.items():
            score = 0
            for kw in keywords:
                if kw.lower() in question_lower:
                    score += 1
            scores[role] = score

        # 选择得分最高的 Agent（至少 1 个）
        max_score = max(scores.values()) if scores else 0
        if max_score == 0:
            # 无匹配时默认全部
            return list(self.agents.keys())

        return [role for role, score in scores.items() if score == max_score]

    def _exchange_reports(self, agent_reports: list[AgentReport]) -> None:
        """交叉传递 Agent 报告"""
        for report in agent_reports:
            role = report.agent_role
            for agent_role, agent in self.agents.items():
                if agent_role != role:
                    agent.receive_peer_report(report)

    def _build_cross_references(
        self, agent_reports: list[AgentReport]
    ) -> list[dict[str, Any]]:
        """构建跨 Agent 交叉引用"""
        cross_refs = []
        roles = [r.agent_role for r in agent_reports]

        # 分析不同 Agent 发现之间的关联
        if "cinematography" in roles and "audio_visual" in roles:
            cinem = next(r for r in agent_reports if r.agent_role == "cinematography")
            av = next(r for r in agent_reports if r.agent_role == "audio_visual")

            # 检查节奏与 CPI 的关联
            for cinem_f in cinem.findings:
                if "rhythm" in cinem_f.get("type", ""):
                    for av_f in av.findings:
                        if "cpi" in av_f.get("type", ""):
                            cross_refs.append({
                                "from": "cinematography",
                                "to": "audio_visual",
                                "detail": (
                                    f"剪辑节奏（{cinem_f.get('rhythm_type', '')}）"
                                    f"与 CPI 分布形成音画叙事张力"
                                ),
                            })

        if "audio_visual" in roles and "dramatic_metaphor" in roles:
            av = next(r for r in agent_reports if r.agent_role == "audio_visual")
            drama = next(
                r for r in agent_reports if r.agent_role == "dramatic_metaphor"
            )

            for av_f in av.findings:
                if "counterpoint" in av_f.get("type", ""):
                    for d_f in drama.findings:
                        if "narrative_arc" in d_f.get("type", ""):
                            cross_refs.append({
                                "from": "audio_visual",
                                "to": "dramatic_metaphor",
                                "detail": (
                                    f"音画对位（{av_f.get('counterpoint_count', 0)} 个）"
                                    f"服务于「{d_f.get('arc_type', '')}」叙事弧线"
                                ),
                            })

        if "cinematography" in roles and "dramatic_metaphor" in roles:
            cinem = next(r for r in agent_reports if r.agent_role == "cinematography")
            drama = next(
                r for r in agent_reports if r.agent_role == "dramatic_metaphor"
            )

            for cinem_f in cinem.findings:
                if "hub" in cinem_f.get("type", ""):
                    for d_f in drama.findings:
                        if "character" in d_f.get("type", ""):
                            cross_refs.append({
                                "from": "cinematography",
                                "to": "dramatic_metaphor",
                                "detail": (
                                    f"叙事枢纽与人物网络的对应关系："
                                    f"{cinem_f.get('top_hub', {}).get('label', '')} "
                                    f"与核心人物形成叙事共振"
                                ),
                            })

        return cross_refs

    def _analyze_theory_implications(
        self, agent_reports: list[AgentReport]
    ) -> list[dict[str, Any]]:
        """分析理论含义"""
        implications = []

        # 从各 Agent 发现中提取理论关联
        all_findings = []
        for r in agent_reports:
            all_findings.extend(r.findings)

        # 1. 音画对位理论
        for f in all_findings:
            if "counterpoint" in f.get("type", ""):
                cp_count = f.get("counterpoint_count", 0)
                if cp_count > 0:
                    implications.append({
                        "implication": (
                            f"影片运用了 {cp_count} 次音画对位手法，"
                            f"这在经典对位理论（Eisenstein/Bazin）中被视为"
                            f"制造叙事张力和深层含义的关键手段。"
                        ),
                        "evidence": f"音画关系 Agent 发现 {cp_count} 个对位镜头",
                        "theory": "SOUND_IMAGE_THEORY",
                    })

        # 2. 叙事结构理论
        for f in all_findings:
            if "narrative_arc" in f.get("type", ""):
                arc_type = f.get("arc_type", "")
                if arc_type:
                    implications.append({
                        "implication": (
                            f"影片叙事弧线类型为「{arc_type}」，"
                            f"符合经典三幕结构或英雄旅程模型。"
                        ),
                        "evidence": f"戏剧隐喻 Agent 识别到 {arc_type} 弧线",
                        "theory": "NARRATIVE_THEORY",
                    })

        # 3. 镜头风格理论
        for f in all_findings:
            if "rhythm" in f.get("type", ""):
                rhythm_type = f.get("rhythm_type", "")
                if rhythm_type:
                    implications.append({
                        "implication": (
                            f"剪辑节奏为「{rhythm_type}」，"
                            f"在认知电影理论中，这直接影响观众的注意力分配"
                            f"和情绪卷入程度。"
                        ),
                        "evidence": f"镜头语言 Agent 识别到 {rhythm_type}",
                        "theory": "COGNITIVE_FILM_THEORY",
                    })

        # 4. 英雄旅程映射
        drama_report = next(
            (r for r in agent_reports if r.agent_role == "dramatic_metaphor"),
            None,
        )
        if drama_report:
            for f in drama_report.findings:
                if "theory_concept_analysis" in f.get("type", ""):
                    top_theories = f.get("top_theories", [])
                    if top_theories:
                        implications.append({
                            "implication": (
                                f"影片涉及 {len(top_theories)} 个叙事理论概念，"
                                f"其中最核心的理论框架与 {top_theories[0].get('label', '')} 相关。"
                            ),
                            "evidence": "戏剧隐喻 Agent 的理论映射分析",
                            "theory": "NARRATIVE_THEORY",
                        })

        return implications

    def _evaluate_narrative_quality(
        self, agent_reports: list[AgentReport]
    ) -> dict[str, Any]:
        """叙事学综合评价"""
        scores = {}

        # 镜头语言评分
        cinem = next(
            (r for r in agent_reports if r.agent_role == "cinematography"),
            None,
        )
        if cinem:
            scores["cinematography_richness"] = self._score_cinematic_richness(cinem)

        # 音画关系评分
        av = next(
            (r for r in agent_reports if r.agent_role == "audio_visual"),
            None,
        )
        if av:
            scores["audio_visual_richness"] = self._score_av_richness(av)

        # 戏剧隐喻评分
        drama = next(
            (r for r in agent_reports if r.agent_role == "dramatic_metaphor"),
            None,
        )
        if drama:
            scores["dramatic_richness"] = self._score_dramatic_richness(drama)

        # 综合评分
        if scores:
            overall = sum(scores.values()) / len(scores)
            scores["overall_narrative_richness"] = round(overall, 2)

        scores["evaluation_dimensions"] = [
            "镜头语言丰富度",
            "音画关系复杂度",
            "戏剧隐喻深度",
        ]

        return scores

    def _score_cinematic_richness(self, report: AgentReport) -> float:
        """评价镜头语言丰富度"""
        score = 0.5  # 基础分
        for f in report.findings:
            ftype = f.get("type", "")
            if ftype == "rhythm_analysis":
                cv = f.get("cv", 0.5)
                score += min(0.2, cv * 0.4)  # 变异系数越高越丰富
            elif ftype == "shot_statistics":
                n_shots = f.get("total_shots", 0)
                score += min(0.15, n_shots / 100)
            elif ftype == "hub_analysis":
                if f.get("top_hub"):
                    score += 0.15
        return min(1.0, round(score, 2))

    def _score_av_richness(self, report: AgentReport) -> float:
        """评价音画关系丰富度"""
        score = 0.5
        for f in report.findings:
            ftype = f.get("type", "")
            if ftype == "counterpoint_detection":
                count = f.get("counterpoint_count", 0)
                score += min(0.25, count * 0.03)
            elif ftype == "relation_distribution":
                n_relations = len(f.get("distribution", {}))
                score += min(0.15, n_relations * 0.05)
            elif ftype == "theory_mapping":
                score += 0.1
        return min(1.0, round(score, 2))

    def _score_dramatic_richness(self, report: AgentReport) -> float:
        """评价戏剧隐喻丰富度"""
        score = 0.5
        for f in report.findings:
            ftype = f.get("type", "")
            if ftype == "theory_concept_analysis":
                n_theories = f.get("total_theories", 0)
                score += min(0.2, n_theories * 0.05)
            elif ftype == "character_network":
                n_chars = f.get("total_characters", 0)
                score += min(0.15, n_chars * 0.03)
            elif ftype == "narrative_arc":
                if f.get("arc_type"):
                    score += 0.15
        return min(1.0, round(score, 2))

    def _compose_final_summary(
        self,
        question: str,
        agent_reports: list[AgentReport],
        evaluation: dict[str, Any],
        theory_implications: list[dict[str, Any]],
    ) -> str:
        """生成最终摘要"""
        parts = []
        parts.append(f"针对问题「{question}」的多智能体协同分析结果如下：")

        # 各 Agent 摘要
        for r in agent_reports:
            parts.append(f"  {r.summary}")

        # 交叉发现
        cross_count = sum(1 for r in agent_reports if r.cross_references)
        if cross_count > 0:
            parts.append("")
            parts.append(f"  共 {cross_count} 个 Agent 存在交叉引用，")
            parts.append("  各维度分析形成了互补的叙事学视角。")

        # 理论含义
        if theory_implications:
            parts.append("")
            parts.append(f"  发现 {len(theory_implications)} 个理论含义：")
            for ti in theory_implications:
                parts.append(f"    • {ti['implication']}")

        # 评分
        overall = evaluation.get("overall_narrative_richness", 0)
        parts.append("")
        parts.append(f"  叙事学综合评价：")
        for key, val in evaluation.items():
            if key not in ("evaluation_dimensions", "overall_narrative_richness"):
                parts.append(f"    {key}: {val:.0%}")
        parts.append(f"    综合丰富度: {overall:.0%}")

        return "\n".join(parts)
