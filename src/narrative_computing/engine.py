"""
Narrative Computing Engine — 叙事计算引擎 (G-010)
================================================
原创术语：利用计算方法、AI、多模态分析和知识组织技术，
对叙事结构、叙事事件、叙事逻辑及其理论意义进行建模、分析和知识生产。

本引擎是 OpenFilmDH 四层架构的集成中枢：
  L1 本体提供概念定义
  L2 数据提供分析对象
  L3 AI 提供智能能力（理论映射、知识图谱、推理、RAG）
  L4 基础设施提供工程支撑（工作流、仓库、服务）

引擎按 KPL 生命周期运行，产出 NKO 知识对象。
"""

from __future__ import annotations
from datetime import datetime
from typing import Any, Optional
import uuid

from src.ontology import GLOSSARY, get_concept_by_id
from src.domain.models import FilmObject, Shot, Scene, Event, NarrativeUnit
from src.ai.theory_mapping import TheoryMapper, TheoryFramework, MappingEntry
from src.ai.knowledge_graph import KnowledgeGraph, KGNode, KGEdge
from src.ai.reasoning import ReasoningEngine
from src.ai.rag import RAGEngine
from src.infrastructure.repository import Repository
from src.infrastructure.workflow import Workflow, WorkflowStep, WorkflowEngine
from .nko import NarrativeKnowledgeObject, NKOBuilder
from .kpl import KPLStage, KnowledgeProductionLifecycle


class NarrativeComputingEngine:
    """
    叙事计算引擎 (G-010)

    统一调度四层架构，执行完整的叙事分析流程：
      数据 → 信息抽取 → 知识建模 → 理论推理 → 成果生成 → 共享 → 反馈

    每次分析产出一个或多个 NKO（叙事知识对象），
    NKO 被存入知识图谱，支撑后续推理和报告生成。
    """

    ONTOLOGY_ID = "G-010"

    def __init__(self):
        # L3 AI 组件
        self.theory_mapper = TheoryMapper()
        self.knowledge_graph = KnowledgeGraph()
        self.reasoning_engine = ReasoningEngine(self.knowledge_graph)
        self.rag_engine = RAGEngine()

        # L4 基础设施
        self.repository = Repository()
        self.workflow_engine = WorkflowEngine()

        # KPL 生命周期管理
        self.kpl = KnowledgeProductionLifecycle()

        # 产出存储
        self.nkos: list[NarrativeKnowledgeObject] = []
        self._analysis_count = 0

    # ============================================================
    # 核心：完整电影分析
    # ============================================================

    def analyze_film(self, film: FilmObject) -> list[NarrativeKnowledgeObject]:
        """
        完整分析一部电影

        按 KPL 七阶段执行：
        1. 数据获取 — 接收 FilmObject
        2. 信息抽取 — 提取镜头、场景、对白、事件
        3. 知识建模 — 构建叙事单元和叙事弧
        4. 理论推理 — 理论映射 + 推理
        5. 成果生成 — 产出 NKO
        6. 开放共享 — 存入仓库和知识图谱
        7. 知识反馈 — 更新索引
        """
        print(f"\n{'='*60}")
        print(f"Narrative Computing Engine — 开始分析电影: {film.title}")
        print(f"{'='*60}")

        produced_nkos = []

        # ---- 阶段1: 数据获取 ----
        self.kpl.start_stage(KPLStage.DATA_ACQUISITION, {"film_id": film.film_id})
        print(f"\n[1/7] {KPLStage.DATA_ACQUISITION.zh_name}...")
        film_data = {
            "title": film.title,
            "director": film.director,
            "year": film.year,
            "duration": film.duration,
            "shot_count": len(film.shots),
            "scene_count": len(film.scenes),
            "character_count": len(film.characters),
            "dialogue_count": len(film.dialogues),
        }
        self.kpl.complete_stage(
            KPLStage.DATA_ACQUISITION,
            outputs=film_data,
        )
        print(f"  镜头: {film_data['shot_count']}, 场景: {film_data['scene_count']}, "
              f"人物: {film_data['character_count']}")

        # ---- 阶段2: 信息抽取 ----
        self.kpl.start_stage(KPLStage.INFORMATION_EXTRACTION)
        print(f"\n[2/7] {KPLStage.INFORMATION_EXTRACTION.zh_name}...")
        extracted = self._extract_information(film)
        self.kpl.complete_stage(
            KPLStage.INFORMATION_EXTRACTION,
            outputs={"events": len(extracted["events"]), "units": len(extracted["units"])},
        )
        print(f"  事件: {len(extracted['events'])}, 叙事单元: {len(extracted['units'])}")

        # ---- 阶段3: 知识建模 ----
        self.kpl.start_stage(KPLStage.KNOWLEDGE_MODELING)
        print(f"\n[3/7] {KPLStage.KNOWLEDGE_MODELING.zh_name}...")
        modeled_nkos = self._model_knowledge(film, extracted)
        self.kpl.complete_stage(
            KPLStage.KNOWLEDGE_MODELING,
            outputs={"nko_count": len(modeled_nkos)},
            artifacts=[n.nko_id for n in modeled_nkos],
        )
        print(f"  生成 NKO: {len(modeled_nkos)} 个")

        # ---- 阶段4: 理论推理 ----
        self.kpl.start_stage(KPLStage.THEORY_REASONING)
        print(f"\n[4/7] {KPLStage.THEORY_REASONING.zh_name}...")
        self._apply_theory_and_reasoning(modeled_nkos, film)
        self.kpl.complete_stage(
            KPLStage.THEORY_REASONING,
            outputs={"theory_mappings": sum(len(n.theory_mappings) for n in modeled_nkos)},
        )
        print(f"  理论映射已应用")

        # ---- 阶段5: 成果生成 ----
        self.kpl.start_stage(KPLStage.RESULT_GENERATION)
        print(f"\n[5/7] {KPLStage.RESULT_GENERATION.zh_name}...")
        # 计算每个NKO的置信度
        for nko in modeled_nkos:
            nko.set_confidence(self._compute_confidence(nko))
        produced_nkos = modeled_nkos
        self.kpl.complete_stage(
            KPLStage.RESULT_GENERATION,
            outputs={"final_nko_count": len(produced_nkos)},
            artifacts=[n.nko_id for n in produced_nkos],
        )
        print(f"  最终 NKO: {len(produced_nkos)} 个（含置信度）")

        # ---- 阶段6: 开放共享 ----
        self.kpl.start_stage(KPLStage.OPEN_SHARING)
        print(f"\n[6/7] {KPLStage.OPEN_SHARING.zh_name}...")
        self._share_to_graph_and_repository(produced_nkos)
        self.kpl.complete_stage(KPLStage.OPEN_SHARING)
        print(f"  知识图谱节点: {self.knowledge_graph.node_count}, "
              f"仓库条目: {len(self.repository.list_items())}")

        # ---- 阶段7: 知识反馈 ----
        self.kpl.start_stage(KPLStage.KNOWLEDGE_FEEDBACK)
        print(f"\n[7/7] {KPLStage.KNOWLEDGE_FEEDBACK.zh_name}...")
        self._update_indices(produced_nkos)
        self.kpl.complete_stage(KPLStage.KNOWLEDGE_FEEDBACK)
        rag_info = self.rag_engine.describe() if hasattr(self.rag_engine, 'describe') else {}
        print(f"  RAG 索引文档: {rag_info.get('doc_count', 'N/A')}")

        # 存储产出
        self.nkos.extend(produced_nkos)
        self._analysis_count += 1

        print(f"\n{'='*60}")
        print(f"分析完成！共产出 {len(produced_nkos)} 个 NKO")
        print(f"KPL 进度: {self.kpl.get_progress()['progress_pct']}%")
        print(f"{'='*60}")

        return produced_nkos

    # ============================================================
    # 音画对位分析（集成现有 CPI 算法）
    # ============================================================

    def analyze_counterpoint(
        self,
        film_id: str,
        shot_id: str,
        cpi_result: dict,
        v_anchor: str = "",
        a_anchor: str = "",
    ) -> NarrativeKnowledgeObject:
        """
        将 CPI 分析结果转为 NKO

        Args:
            film_id: 电影ID
            shot_id: 镜头ID
            cpi_result: CPI 分析结果字典（含 CPI, S_emo, S_sem, S_rhy, relation）
            v_anchor: 视觉最匹配锚点
            a_anchor: 音频最匹配锚点

        Returns:
            NarrativeKnowledgeObject: 包含完整分析结论的NKO
        """
        cpi = cpi_result.get("CPI", 0.0)
        relation = cpi_result.get("relation", "Unknown")
        s_emo = cpi_result.get("S_emo", 0.0)
        s_sem = cpi_result.get("S_sem", 0.0)
        s_rhy = cpi_result.get("S_rhy", 0.0)

        # 确定对位类型
        if "Parallelism" in relation:
            analysis_type = "counterpoint_parallelism"
            conclusion = (
                f"镜头 {shot_id} 呈现音画同步（Parallelism）关系，"
                f"视听情感方向一致，CPI={cpi:.3f}。"
            )
            theory_concept = "Audio-Visual Parallelism"
        elif "Complementarity" in relation:
            analysis_type = "counterpoint_complementarity"
            conclusion = (
                f"镜头 {shot_id} 呈现音画互补（Complementarity）关系，"
                f"视听提供不同视角的叙事信息，CPI={cpi:.3f}。"
            )
            theory_concept = "Audio-Visual Complementarity"
        elif "Counterpoint" in relation:
            analysis_type = "counterpoint_irony"
            conclusion = (
                f"镜头 {shot_id} 呈现音画对位/反讽（Counterpoint/Irony）关系，"
                f"视听情感方向对抗，产生叙事张力，CPI={cpi:.3f}。"
            )
            theory_concept = "Audio-Visual Counterpoint / Irony"
        else:
            analysis_type = "counterpoint_unknown"
            conclusion = f"镜头 {shot_id} 音画关系未确定，CPI={cpi:.3f}。"
            theory_concept = "Audio-Visual Relationship"

        # 构建 NKO
        builder = NKOBuilder(
            title=f"音画对位分析: {shot_id}",
            analysis_type=analysis_type,
            film_id=film_id,
        )

        # 分析结论
        builder.conclusion(conclusion)

        # 证据链
        builder.evidence(
            source_type="metric",
            source_id=shot_id,
            description=f"CPI 综合指数 = {cpi:.4f}",
            value=cpi,
        )
        builder.evidence(
            source_type="metric",
            source_id=shot_id,
            description=f"S_emo 情感极性反向度 = {s_emo:.4f}",
            value=s_emo,
        )
        builder.evidence(
            source_type="metric",
            source_id=shot_id,
            description=f"S_sem 跨模态语义分散度 = {s_sem:.4f}",
            value=s_sem,
        )
        builder.evidence(
            source_type="metric",
            source_id=shot_id,
            description=f"S_rhy 动态节奏失配度 = {s_rhy:.4f}",
            value=s_rhy,
        )
        if v_anchor:
            builder.evidence(
                source_type="shot",
                source_id=shot_id,
                description=f"视觉最匹配锚点: {v_anchor}",
            )
        if a_anchor:
            builder.evidence(
                source_type="audio",
                source_id=shot_id,
                description=f"音频最匹配锚点: {a_anchor}",
            )

        # 理论映射
        builder.theory(
            framework="Narrative Theory",
            source_concept="Audio-Visual Relationship",
            theory_concept=theory_concept,
            confidence=min(cpi + 0.3, 1.0) if "Counterpoint" in relation else 0.8,
            explanation=f"CPI={cpi:.3f} 映射到 {theory_concept} 理论概念",
        )
        builder.theory(
            framework="Cognitive Film Theory",
            source_concept="Emotional Valence Difference",
            theory_concept="Emotional Counterpoint",
            confidence=s_emo,
            explanation=f"S_emo={s_emo:.3f} 反映情感极性反向程度",
        )

        # 数据引用
        builder.reference("shot", shot_id, f"镜头 {shot_id}")
        if film_id:
            builder.reference("film", film_id, f"电影 {film_id}")

        # 标签和置信度
        builder.tag("counterpoint", "audio-visual", analysis_type)
        builder.confidence(min(0.5 + cpi * 0.5, 1.0))

        # 权重元数据
        weights = cpi_result.get("weights", {})
        if weights:
            builder.metadata("weights", weights)

        nko = builder.build()
        self.nkos.append(nko)
        return nko

    # ============================================================
    # 知识图谱构建
    # ============================================================

    def build_knowledge_graph(self) -> KnowledgeGraph:
        """从已产出的NKO构建知识图谱"""
        for nko in self.nkos:
            # 添加NKO为节点
            self.knowledge_graph.add_node(KGNode(
                id=nko.nko_id,
                label=nko.title,
                node_type="NKO",
                properties={
                    "analysis_type": nko.analysis_type,
                    "conclusion": nko.conclusion,
                    "confidence": nko.confidence,
                    "film_id": nko.film_id,
                    "tags": nko.tags,
                },
            ))

            # 添加数据引用为节点和边
            for ref in nko.data_references:
                ref_node_id = f"{ref.ref_type}:{ref.ref_id}"
                if not self.knowledge_graph.get_node(ref_node_id):
                    self.knowledge_graph.add_node(KGNode(
                        id=ref_node_id,
                        label=ref.ref_label,
                        node_type=ref.ref_type,
                        properties={},
                    ))
                self.knowledge_graph.add_edge(KGEdge(
                    source=nko.nko_id,
                    target=ref_node_id,
                    edge_type="references",
                    weight=1.0,
                ))

            # 添加NKO间引用关系
            for cited_id in nko.citations:
                self.knowledge_graph.add_edge(KGEdge(
                    source=nko.nko_id,
                    target=cited_id,
                    edge_type="cites",
                    weight=1.0,
                ))

            # 添加理论映射为边
            for tm in nko.theory_mappings:
                theory_node_id = f"theory:{tm.theory_concept}"
                if not self.knowledge_graph.get_node(theory_node_id):
                    self.knowledge_graph.add_node(KGNode(
                        id=theory_node_id,
                        label=tm.theory_concept,
                        node_type="theory_concept",
                        properties={"framework": tm.framework},
                    ))
                self.knowledge_graph.add_edge(KGEdge(
                    source=nko.nko_id,
                    target=theory_node_id,
                    edge_type="maps_to",
                    weight=tm.confidence,
                ))

        return self.knowledge_graph

    # ============================================================
    # 报告生成
    # ============================================================

    def generate_report(self, query: str) -> str:
        """使用 RAG 生成分析报告"""
        # 确保知识图谱已构建
        if self.knowledge_graph.node_count == 0 and self.nkos:
            self.build_knowledge_graph()

        # 批量索引NKO到RAG引擎
        docs = [
            {
                "id": nko.nko_id,
                "title": nko.title,
                "content": nko.conclusion,
                "metadata": {
                    "analysis_type": nko.analysis_type,
                    "film_id": nko.film_id,
                    "confidence": nko.confidence,
                },
            }
            for nko in self.nkos
        ]
        if docs:
            self.rag_engine.index(docs)

        return self.rag_engine.generate(query)

    # ============================================================
    # 查询与推理
    # ============================================================

    def query_knowledge(self, query: str) -> list:
        """查询知识图谱"""
        hits = self.rag_engine.retrieve(query)
        return [
            {
                "id": getattr(getattr(h, 'doc', h), 'doc_id', ''),
                "title": getattr(getattr(h, 'doc', h), 'title', ''),
                "content": getattr(getattr(h, 'doc', h), 'content', ''),
                "score": getattr(h, 'score', 0.0),
            }
            for h in hits
        ]

    def reason(self, query: str = "") -> dict:
        """基于知识图谱进行推理"""
        if self.knowledge_graph.node_count == 0 and self.nkos:
            self.build_knowledge_graph()
        result = self.reasoning_engine.deduce()
        return {
            "query": query,
            "conclusions": result.conclusions if hasattr(result, 'conclusions') else [],
            "rule_count": len(result.rules_applied) if hasattr(result, 'rules_applied') else 0,
        }

    # ============================================================
    # 状态与序列化
    # ============================================================

    def get_status(self) -> dict:
        """获取引擎状态"""
        return {
            "ontology_id": self.ONTOLOGY_ID,
            "concept_name": get_concept_by_id(self.ONTOLOGY_ID).zh_name if get_concept_by_id(self.ONTOLOGY_ID) else None,
            "analysis_count": self._analysis_count,
            "nko_count": len(self.nkos),
            "kg_nodes": self.knowledge_graph.node_count,
            "kg_edges": self.knowledge_graph.edge_count,
            "kpl_progress": self.kpl.get_progress(),
        }

    def export_all(self) -> dict:
        """导出全部数据"""
        return {
            "engine_status": self.get_status(),
            "nkos": [nko.to_dict() for nko in self.nkos],
            "knowledge_graph": self.knowledge_graph.to_dict(),
            "kpl": self.kpl.to_dict(),
        }

    # ============================================================
    # 内部方法
    # ============================================================

    def _extract_information(self, film: FilmObject) -> dict:
        """信息抽取：从电影对象中提取事件和叙事单元"""
        events = []
        units = []

        # 从场景中提取事件
        for scene in film.scenes:
            mappings = self.theory_mapper.map_scene(scene)
            for m in mappings:
                events.append({
                    "source": f"scene:{scene.scene_id}",
                    "event_type": "scene_level",
                    "description": f"场景 {scene.scene_id} 的叙事事件",
                    "theory_mapping": {
                        "framework": m.theory_framework.value if hasattr(m.theory_framework, 'value') else str(m.theory_framework),
                        "theory_concept": m.theory_concept,
                        "confidence": m.confidence,
                    },
                })

        # 从对白中提取事件
        for dialogue in film.dialogues:
            events.append({
                "source": f"dialogue:{dialogue.dialogue_id}",
                "event_type": "dialogue",
                "description": f"{dialogue.speaker_id}: {dialogue.text[:50]}",
                "emotion": dialogue.emotion,
            })

        # 构建叙事单元（简化：每个场景为一个叙事单元）
        for scene in film.scenes:
            unit = NarrativeUnit(
                unit_id=f"NU-{scene.scene_id}",
                events=[],
                narrative_function="scene_narrative",
                location=scene.location,
            )
            units.append(unit)

        return {"events": events, "units": units}

    def _model_knowledge(self, film: FilmObject, extracted: dict) -> list[NarrativeKnowledgeObject]:
        """知识建模：将抽取的信息构建为NKO"""
        nkos = []

        # 为每个场景创建NKO
        for scene in film.scenes:
            mappings = self.theory_mapper.map_scene(scene)

            builder = NKOBuilder(
                title=f"场景叙事分析: {scene.scene_id}",
                analysis_type="scene_narrative",
                film_id=film.film_id,
            )

            # 结论
            location_desc = f"场景发生在{scene.location}" if scene.location else "场景"
            time_desc = f"，时间：{scene.time_of_day}" if scene.time_of_day else ""
            builder.conclusion(
                f"{location_desc}{time_desc}。"
                f"包含 {scene.shot_count} 个镜头，"
                f"涉及 {len(scene.characters)} 个人物。"
            )

            # 证据
            builder.evidence(
                source_type="scene",
                source_id=scene.scene_id,
                description=f"场景包含 {scene.shot_count} 个镜头",
                value=scene.shot_count,
            )

            # 理论映射
            for m in mappings:
                builder.theory(
                    framework=m.theory_framework.value if hasattr(m.theory_framework, 'value') else str(m.theory_framework),
                    source_concept=m.source_concept,
                    theory_concept=m.theory_concept,
                    confidence=m.confidence,
                    explanation="; ".join(m.evidence) if m.evidence else "",
                )

            # 数据引用
            builder.reference("scene", scene.scene_id, f"场景 {scene.scene_id}")
            builder.reference("film", film.film_id, f"电影 {film.title}")

            # 标签
            builder.tag("scene_analysis", "narrative")
            builder.confidence(0.7)

            nkos.append(builder.build())

        return nkos

    def _apply_theory_and_reasoning(
        self, nkos: list[NarrativeKnowledgeObject], film: FilmObject
    ) -> None:
        """应用理论映射和推理"""
        for nko in nkos:
            # 如果NKO没有理论映射，补充默认映射
            if not nko.theory_mappings:
                nko.add_theory_mapping_simple(
                    framework="Narrative Theory",
                    source_concept="Scene Structure",
                    theory_concept="Narrative Unit",
                    confidence=0.6,
                    explanation="场景作为基本叙事单元",
                )

    def _compute_confidence(self, nko: NarrativeKnowledgeObject) -> float:
        """计算NKO的置信度"""
        # 基于证据数量和理论映射数量
        evidence_score = min(len(nko.evidence_chain) / 5.0, 1.0) * 0.4
        theory_score = min(len(nko.theory_mappings) / 3.0, 1.0) * 0.3
        base_score = 0.3  # 基础置信度
        return min(evidence_score + theory_score + base_score, 1.0)

    def _share_to_graph_and_repository(
        self, nkos: list[NarrativeKnowledgeObject]
    ) -> None:
        """共享：存入知识图谱和仓库"""
        for nko in nkos:
            # 存入仓库
            self.repository.store(nko.nko_id, nko.to_dict())

            # 存入知识图谱
            self.knowledge_graph.add_node(KGNode(
                id=nko.nko_id,
                label=nko.title,
                node_type="NKO",
                properties={
                    "analysis_type": nko.analysis_type,
                    "conclusion": nko.conclusion,
                    "confidence": nko.confidence,
                },
            ))

    def _update_indices(self, nkos: list[NarrativeKnowledgeObject]) -> None:
        """更新RAG索引"""
        docs = [
            {
                "id": nko.nko_id,
                "title": nko.title,
                "content": nko.conclusion,
                "metadata": {
                    "analysis_type": nko.analysis_type,
                    "film_id": nko.film_id,
                    "confidence": nko.confidence,
                },
            }
            for nko in nkos
        ]
        if docs:
            self.rag_engine.index(docs)
