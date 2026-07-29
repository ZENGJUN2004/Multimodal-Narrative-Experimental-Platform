"""
完整缺失项补齐端到端联调验证 (run_full_audit_demo.py)
========================================================
联调目标：
  1. Phase 1 增强：真实数据流水线（ExtendedDataPipeline）+ 声学精细特征（Librosa/OpenSMILE/AST）
  2. Phase 2：CPI 逐镜头 & 逐场景 & 全局
  3. Phase 3：动态叙事图谱（冲突区/情感轨迹/节奏演变/叙事弧线）查询 + CPI 推理模式
  4. Phase 4：Multi-Agent 编排器 comprehensive 模式 + MLLM 模式（含关键帧挑选与 Scoreboard JSON 入模）
  5. Cinematic Scoreboard (TABLE_2_v1) + 声学特征注入
输出：
  outputs/audit_demo_full_report.txt
  outputs/audit_demo_full_scoreboard.json
  outputs/audit_demo_orchestrator.json
"""

from __future__ import annotations
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from src.integration.cpi_pipeline_runner import (
    CPIPipelineRunner, ShotCPIResult, ShotCPIInput,
)
from src.data_pipeline.adapters import (
    ExtendedDataPipeline,
    LibrosaAdapter, OpenSMILEAdapter, ASTAdapter,
    enrich_scoreboard_with_acoustics,
)
from src.graph.builder import NarrativeGraphBuilder
from src.graph.query import NarrativeGraphQuery
from src.ai.knowledge_graph import KnowledgeGraph
from src.ai.rag import RAGEngine, KnowledgeDoc
from src.reporting.scoreboard import ScoreboardGenerator
from src.agents import (
    MultiAgentOrchestrator, OrchestratorReport, MLLMConfig,
)


OUT_DIR = os.path.join(HERE, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


@dataclass
class AuditEntry:
    module: str
    item: str
    ok: bool
    detail: str = ""
    elapsed: float = 0.0

    def to_row(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        return (
            f"[{status}] [{self.module:10s}] {self.item:45s} "
            f"{self.elapsed:>6.2f}s" + (f" | {self.detail}" if self.detail else "")
        )


def main() -> int:
    log_lines: list[str] = []
    entries: list[AuditEntry] = []

    def audit(module: str, item: str, fn):
        t0 = time.time()
        try:
            detail = fn() or ""
            entries.append(AuditEntry(module, item, True, detail, time.time() - t0))
        except Exception as e:  # noqa
            import traceback
            detail = f"EXC: {type(e).__name__}: {e}\n{traceback.format_exc(limit=2)}"
            entries.append(AuditEntry(module, item, False, detail, time.time() - t0))
        print(entries[-1].to_row())
        log_lines.append(entries[-1].to_row())
        if entries[-1].detail:
            for line in str(entries[-1].detail).splitlines()[:6]:
                log_lines.append(f"       | {line[:180]}")

    # ================================================================
    # Phase 1/2 共用半真实 CPI 管道：一次性产出 film/shots/scenes/cpi
    # ================================================================
    print("\n=== Phase 1/2 : CPIPipelineRunner.run_semi_real() 基础数据 ===")
    scene_preset = ["peaceful", "exciting", "violent", "sad"]
    runner_container: dict[str, Any] = {}
    run_result: dict[str, Any] = {}
    cpi_results: list[ShotCPIResult] = []
    film: Any = None
    pipeline_result: Any = None

    def _p_init() -> str:
        runner_container["runner"] = CPIPipelineRunner(mode="simulated")
        return "CPIPipelineRunner(mode=simulated)"
    audit("P2", "CPIPipelineRunner 初始化", _p_init)
    runner = runner_container.get("runner")

    def _p_run() -> str:
        nonlocal run_result, cpi_results, film, pipeline_result
        r = runner_container["runner"]
        run_result = r.run_semi_real(scenes=scene_preset, frames_per_scene=5)
        pipeline_result = run_result["pr"]
        film = pipeline_result.film
        cpi_results = run_result["cpi_results"]
        summary = run_result.get("summary", {}) or run_result.get("cpi_summary", {})
        return (
            f"shots={len(film.shots)} scenes={len(film.scenes)} "
            f"cpi_count={len(cpi_results)} CPI_mean={summary.get('CPI_mean','?')}"
        )
    audit("P1-2", "run_semi_real() 产生 film+shorts+scenes+cpi_results", _p_run)

    # CPI 逐镜头结果字典（用于 Scoreboard + MLLM）
    cpi_per_shot: dict[str, dict] = {}
    va_per_shot: dict[str, dict] = {}
    motion_per_shot: dict[str, float] = {}
    for sc in cpi_results:
        cpi_per_shot[sc.shot_id] = sc.cpi_result
        snap = sc.input_snapshot
        if snap:
            va_per_shot[sc.shot_id] = {
                "v_va": [float(snap.v_va[0]), float(snap.v_va[1])],
                "a_va": [float(snap.a_va[0]), float(snap.a_va[1])],
            }
            motion_per_shot[sc.shot_id] = float(snap.motion_score)

    # 取出 shots / scenes / dialogues
    from src.domain.models import Dialogue, FilmObject, Shot, Scene, Character
    assert isinstance(film, FilmObject)
    shots = list(film.shots)
    scenes = list(film.scenes)
    characters = list(film.characters)

    # 对白：模拟注入，按场景情感标签
    dialogue_text_map = {
        "peaceful": ("narrator", "The morning light gently fills the quiet room."),
        "exciting": ("heroine", "We have to move NOW! There's no time to lose!"),
        "violent": ("antagonist", "You should have stayed out of this..."),
        "sad": ("protagonist", "I... I never thought it would end like this."),
        "happy": ("friend", "This is amazing! I'm so happy for you!"),
    }
    emotion_map = {
        "peaceful": "calm",
        "exciting": "happy",
        "violent": "angry",
        "sad": "sad",
        "happy": "happy",
    }
    dialogues: list[Dialogue] = []
    for shot in shots:
        # 按 shot_start_time 映射场景
        idx = int(shot.start_time // 5.0) % len(scene_preset)
        scene_name = scene_preset[idx]
        speaker, text = dialogue_text_map.get(
            scene_name, ("narrator", "Something is happening.")
        )
        dialogues.append(Dialogue(
            dialogue_id=f"dlg_{shot.shot_id}",
            speaker_id="CHAR_" + speaker,
            text=text,
            start_time=shot.start_time,
            end_time=shot.end_time,
            emotion=emotion_map.get(scene_name, "neutral"),
        ))

    # ================================================================
    # Phase 1b. 声学精细特征适配器
    # ================================================================
    print("\n=== Phase 1b : 声学精细特征适配器 ===")
    for name, Cls, mode in [
        ("Librosa", LibrosaAdapter, "合成 MFCC/Chroma/ZCR/RMS/BPM"),
        ("OpenSMILE", OpenSMILEAdapter, "合成 f0/jitter/shimmer/语速"),
        ("AST", ASTAdapter, "合成 AudioSet Top5 场景标签"),
    ]:
        def _p1b(cls=Cls, n=name, m=mode):
            adp = cls()
            r = adp.process(source="vocals", emotion_hint="happy")
            data = r.data if isinstance(r.data, dict) else {}
            keys = sorted(list(data.keys()))
            status = str(r.status)
            av = adp.is_available()
            return (
                f"is_available={av} status={status} "
                f"keys(len={len(keys)}): {keys[:7]}; {m}"
            )
        audit("P1Acoustic", f"{name}Adapter.process() → dict shape", _p1b)

    # ================================================================
    # Phase 3 : 动态叙事图谱 + 查询
    # ================================================================
    print("\n=== Phase 3 : 动态叙事图谱构建 + 查询 ===")
    graph_container: dict[str, Any] = {
        "kg": None,
        "builder": None,
        "graph_query": None,
    }

    # 把 cpi_results 组装成 builder 需要的 "CPI 模拟对象"：提供 film_cpi / per_shot_cpi / per_scene_cpi
    class _CPIStub:
        def __init__(self):
            import statistics
            self.film_cpi = 0.0
            self.per_shot_cpi: list[dict] = []
            self.per_scene_cpi: list[dict] = []
            cpis = []
            # shot
            for sc in cpi_results:
                cpi_v = float(sc.cpi_result.get("CPI", 0.0))
                cpis.append(cpi_v)
                self.per_shot_cpi.append({
                    "shot_id": sc.shot_id,
                    "cpi_mean": cpi_v,
                    "S_emo": float(sc.cpi_result.get("S_emo", 0.0)),
                    "S_sem": float(sc.cpi_result.get("S_sem", 0.0)),
                    "S_rhy": float(sc.cpi_result.get("S_rhy", 0.0)),
                    "counterpoint_total": 1 if cpi_v >= 0.6 else (0 if cpi_v < 0.3 else 0.5),
                    "relation": sc.cpi_result.get("relation", "unknown"),
                })
            if cpis:
                self.film_cpi = float(statistics.mean(cpis))
            # scene
            # Scene.start_time / Shot.start_time 近似匹配（scene 时长 ≈ 5s 每场景）
            def _scene_of_shot(shot_start: float) -> str:
                # 使用 scene 开始时间区间匹配，找不到则按桶
                for s in scenes:
                    s_start = float(getattr(s, "start_time", -1.0))
                    s_end = float(getattr(s, "end_time", -1.0))
                    if s_start <= shot_start < s_end:
                        return s.scene_id
                # 兜底：按时间 / 5 桶
                idx = min(int(shot_start // 5.0), len(scenes) - 1)
                return scenes[idx].scene_id
            for s in scenes:
                shot_ids = {
                    sh.shot_id for sh in shots
                    if _scene_of_shot(float(sh.start_time)) == s.scene_id
                }
                cs = [d for d in self.per_shot_cpi if d["shot_id"] in shot_ids]
                if cs:
                    mean = float(statistics.mean(d["cpi_mean"] for d in cs))
                else:
                    mean = 0.0
                self.per_scene_cpi.append({
                    "scene_id": s.scene_id,
                    "scene_cpi_score": mean,
                    "cpi_mean": mean,
                    "counterpoint_count": sum(1 for d in cs if d.get("counterpoint_total", 0) > 0),
                    "shot_count": len(cs),
                    "dominant_relation": (
                        cs[0].get("relation", "unknown") if cs else "unknown"
                    ),
                })
    cpi_stub = _CPIStub()

    def _p3_build() -> str:
        builder = NarrativeGraphBuilder()
        # 1. 先构建基础图谱（shot/scene/character/dialogue/时间边）
        builder.build_from_pipeline(
            film=film,
            pipeline_result=pipeline_result,
            cpi_results=cpi_results,  # list[ShotCPIResult]
        )
        # 2. 再动态构建冲突区/情感采样/节奏演变/叙事弧线
        builder.build_dynamic_from_pipeline(
            pipeline_result=pipeline_result,
            cpi_results=cpi_stub.per_shot_cpi,  # list[dict] 包含 shot_id/cpi_mean
            shot_va_coords=va_per_shot,
            shot_motion_scores=motion_per_shot,
        )
        graph_container["kg"] = builder.kg
        graph_container["builder"] = builder
        graph_container["graph_query"] = NarrativeGraphQuery(builder.kg)
        return (
            f"nodes={builder.kg.node_count} edges={builder.kg.edge_count}"
        )
    audit("P3Graph", "build_dynamic_from_pipeline() 构建动态图谱", _p3_build)
    kg = graph_container["kg"]

    for fn_name, fn_args in [
        ("find_conflict_zones", {"cpi_threshold": 0.3, "min_shots_in_zone": 1}),
        ("find_emotional_trajectory", {}),
        ("find_rhythm_evolution", {}),
        ("find_narrative_arc", {}),
    ]:
        def _p3q(n=fn_name, a=fn_args) -> str:
            gq = graph_container["graph_query"]
            assert gq is not None
            f = getattr(gq, n)
            out = f(**a)
            size = len(out) if isinstance(out, (list, dict)) else 0
            if isinstance(out, list):
                preview = str(out[0])[:150] if out else "empty"
            else:
                preview = str(out)[:150]
            return f"size={size} {preview}"
        audit("P3Query", f"graph_query.{fn_name}()", _p3q)
    graph_query = graph_container["graph_query"]

    def _p3reasoning() -> str:
        from src.reasoning.inference_engine import NarrativeInferenceEngine
        rag = RAGEngine()
        for scene in scenes:
            title = getattr(scene, "title", None) or scene.scene_id
            rag.add_document(KnowledgeDoc(
                doc_id="scene_" + scene.scene_id,
                title="Scene: " + title,
                content=str(scene),
                metadata={"type": "scene", "scene_id": scene.scene_id},
            ))
        gq = graph_container.get("graph_query") or graph_query
        if gq is None:
            gq = NarrativeGraphQuery(KnowledgeGraph())
        engine = NarrativeInferenceEngine(graph_query=gq, rag_engine=rag)
        r = engine.infer_narrative_patterns()
        findings = getattr(r, "findings", None) or []
        keys = sorted(list((r.to_dict().keys() if hasattr(r, "to_dict") else {})))
        return f"infer_narrative_patterns → findings={len(findings)} keys={keys[:6]}"
    audit("P3", "NarrativeInferenceEngine.infer_narrative_patterns()", _p3reasoning)

    # ================================================================
    # Cinematic Scoreboard + 声学特征注入
    # ================================================================
    print("\n=== Reporting : Cinematic Scoreboard (TABLE_2_v1) + Acoustics ===")
    scoreboard_container: dict[str, Any] = {"value": {}}

    def _sb_gen() -> str:
        sb = ScoreboardGenerator(
            film=film,
            cpi_results=cpi_per_shot,
            dialogues=dialogues,
            shot_va_coords=va_per_shot,
            shot_motion_scores=motion_per_shot,
        )
        scoreboard_container["value"] = sb.generate_film_level()
        scoreboard = scoreboard_container["value"]  # noqa: F841
        return (
            f"schema={scoreboard.get('schema_version')} "
            f"scenes={len(scoreboard.get('scene_scoreboards', []))} "
            f"overall_keys={list(scoreboard.get('overall_film_metrics', {}).keys())[:6]}"
        )
    audit("Report", "ScoreboardGenerator.generate_film_level()", _sb_gen)

    def _sb_validate() -> str:
        scoreboard = scoreboard_container["value"]
        required_top = ["schema_version", "film_metadata", "overall_film_metrics", "scene_scoreboards"]
        missing = [k for k in required_top if k not in scoreboard]
        if missing:
            raise AssertionError(f"Scoreboard 顶层缺字段：{missing}; 实际: {list(scoreboard.keys())}")
        scenes_sb = scoreboard["scene_scoreboards"]
        if not scenes_sb:
            raise AssertionError("scene_scoreboards 为空")
        first = scenes_sb[0]
        for req in [
            "scene_metadata", "overall_scene_metrics", "timeline_tracks",
        ]:
            if req not in first:
                raise AssertionError(f"scene_scoreboards[0] 缺字段 {req}; 实际: {list(first.keys())}")
        tl = first.get("timeline_tracks")
        if not isinstance(tl, list) or len(tl) == 0:
            raise AssertionError(f"timeline_tracks 必须是非空 list，实际 {type(tl).__name__}")
        first_track = tl[0]
        track_req = ["shot_id", "time_range", "visual_track", "audio_track", "cross_modal_counterpoint"]
        for t_req in track_req:
            if t_req not in first_track:
                raise AssertionError(f"timeline_tracks[0] 缺字段 {t_req}; 实际: {list(first_track.keys())[:10]}")
        cmc = first_track.get("cross_modal_counterpoint", {})
        if "cpi_score" not in cmc:
            raise AssertionError(f"cross_modal_counterpoint 缺 cpi_score; 实际: {list(cmc.keys())}")
        vt = first_track.get("visual_track", {})
        md = vt.get("motion_dynamics", {})
        if "visual_valence" not in md:
            raise AssertionError(f"visual_track.motion_dynamics 缺 visual_valence; 实际: {list(md.keys())}")
        if "cinematography" not in vt:
            raise AssertionError(f"visual_track 缺 cinematography; 实际: {list(vt.keys())}")
        at = first_track.get("audio_track", {})
        msfx = at.get("music_and_sfx", {})
        if "audio_valence" not in msfx:
            raise AssertionError(f"audio_track.music_and_sfx 缺 audio_valence; 实际: {list(msfx.keys())}")
        return (
            f"TABLE_2_v1 结构校验通过; 第一个scene: {first['scene_metadata']['scene_id']} "
            f"shots={len(tl)} tracks[0].CPI={cmc['cpi_score']}"
        )
    audit("Report", "Scoreboard TABLE_2_v1 schema 校验", _sb_validate)

    def _sb_acoustics() -> str:
        scoreboard = scoreboard_container["value"]
        scene_emo_map = {}
        for s in scoreboard.get("scene_scoreboards", []):
            sid = s.get("scene_metadata", {}).get("scene_id", "")
            for tag in ["happy", "sad", "violent", "peaceful", "scary", "exciting"]:
                if tag in (sid or "").lower():
                    scene_emo_map[sid] = tag
                    break
        enriched = enrich_scoreboard_with_acoustics(
            scoreboard,
            scene_emotion_labels=scene_emo_map,
            use_librosa=True,
            use_opensmile=True,
            use_ast=True,
        )
        scoreboard_container["value"] = enriched
        first = enriched["scene_scoreboards"][0]
        audio_analysis = first.get("audio_analysis", {})
        vocals_features = audio_analysis.get("vocals_features") or first.get("overall_scene_metrics", {}).get("vocals_features") or {}
        inst_features = audio_analysis.get("instrumental_features") or first.get("overall_scene_metrics", {}).get("instrumental_features") or {}
        v_emo = (vocals_features.get("emotion_from_acoustic") or {}).get("label", "?")
        i_scene = (inst_features.get("audio_scene") or {}).get("top1", "?")
        v_prosody = list((vocals_features.get("prosody") or {}).keys())
        return (
            f"vocals.emo={v_emo} inst.top1_audio_scene={i_scene} "
            f"vocals.prosody_keys={v_prosody[:5]}"
        )
    audit("Report", "enrich_scoreboard_with_acoustics() 注入 prosody/music/emotion", _sb_acoustics)

    scoreboard = scoreboard_container["value"]

    # ================================================================
    # Phase 4 : Multi-Agent Orchestrator (comprehensive + mllm)
    # ================================================================
    print("\n=== Phase 4 : Multi-Agent Orchestrator comprehensive + MLLM ===")
    orchestrator_container: dict[str, Any] = {"orchestrator": None}
    report_comp_container: dict[str, Any] = {"value": None}
    report_mllm_container: dict[str, Any] = {"value": None}

    def _p4a_init() -> str:
        kg_for_orch = kg
        if kg_for_orch is None:
            kg_for_orch = KnowledgeGraph()
        rag = RAGEngine()
        for scene in scenes:
            title = getattr(scene, "title", None) or scene.scene_id
            rag.add_document(KnowledgeDoc(
                doc_id="scene_"+scene.scene_id,
                title=f"Scene {scene.scene_id}: {title}",
                content=str(scene),
                metadata={"type": "scene", "scene_id": scene.scene_id},
            ))
        for shot in shots:
            rag.add_document(KnowledgeDoc(
                doc_id="shot_"+shot.shot_id,
                title=f"Shot {shot.shot_id}",
                content=str(shot),
                metadata={"type": "shot", "shot_id": shot.shot_id},
            ))
        orchestrator_container["orchestrator"] = MultiAgentOrchestrator(
            knowledge_graph=kg_for_orch,
            rag_engine=rag,
            mllm_config=MLLMConfig(provider="mock", max_frames=5),
        )
        orch = orchestrator_container["orchestrator"]
        return (
            f"agents={list(orch.agents.keys())} "
            f"kg_nodes={orch.kg.node_count} "
            f"rag_docs={orch.rag.describe().get('doc_count','?')}"
        )
    audit("P4", "MultiAgentOrchestrator 初始化 (3Agent + MLLM mock)", _p4a_init)

    def _p4b_comp() -> str:
        orch = orchestrator_container["orchestrator"]
        assert orch is not None
        rep = orch.analyze(
            question="结合镜头语言、音画对位和叙事隐喻，分析这部电影的主题表达与风格特征？",
            mode="comprehensive",
        )
        report_comp_container["value"] = rep
        r = rep
        return (
            f"agents={len(r.agent_reports)} cross_refs={len(r.cross_references)} "
            f"graph_insights_zones={len(r.graph_insights.get('conflict_zones', []))} "
            f"arcs={len(r.graph_insights.get('narrative_arc', []))}"
        )
    audit("P4", "orchestrator.analyze(mode=comprehensive)", _p4b_comp)

    def _p4c_mllm() -> str:
        orch = orchestrator_container["orchestrator"]
        assert orch is not None
        cpi_mllm_fmt = {}
        for sid, d in cpi_per_shot.items():
            cpi_mllm_fmt[sid] = {
                "shot_id": sid,
                "cpi_mean": float(d.get("CPI", 0.0)),
                "S_emo": float(d.get("S_emo", 0.0)),
                "S_sem": float(d.get("S_sem", 0.0)),
                "S_rhy": float(d.get("S_rhy", 0.0)),
            }
        rep = orch.analyze(
            question="请进行音画对位深度分析与导演视听风格指纹总结",
            mode="mllm",
            film_scoreboard=scoreboard,
            cpi_results_per_shot=cpi_mllm_fmt,
            shot_frames=None,
        )
        report_mllm_container["value"] = rep
        r = rep
        assert r.mllm_result is not None
        return (
            f"critical_frames={len(r.critical_frames_shot_ids)} "
            f"mllm.provider={r.mllm_result.provider} model={r.mllm_result.model} "
            f"exec_sum={str(r.mllm_result.structured.get('executive_summary',''))[:60]}..."
        )
    audit("P4", "orchestrator.analyze(mode=mllm) Scoreboard+CPI 关键帧 入模", _p4c_mllm)
    report_comp = report_comp_container["value"]
    report_mllm = report_mllm_container["value"]

    # ================================================================
    # 写入磁盘
    # ================================================================
    print("\n=== 写入输出文件 ===")
    sb_path = os.path.join(OUT_DIR, "audit_demo_full_scoreboard.json")
    with open(sb_path, "w", encoding="utf-8") as f:
        json.dump(scoreboard, f, ensure_ascii=False, indent=2)
    print(f"[OK] 写入 {sb_path}")

    orch_path = os.path.join(OUT_DIR, "audit_demo_orchestrator.json")
    with open(orch_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "comprehensive": report_comp.to_dict() if report_comp else None,
                "mllm": report_mllm.to_dict() if report_mllm else None,
            },
            f, ensure_ascii=False, indent=2,
        )
    print(f"[OK] 写入 {orch_path}")

    # ---- 最终报告 (txt) ----
    report_lines: list[str] = []
    report_lines.append("=" * 80)
    report_lines.append("  OpenFilmDH 完整缺失项补齐 · 端到端联调审计报告")
    report_lines.append("  " + time.strftime("%Y-%m-%d %H:%M:%S"))
    report_lines.append("=" * 80)
    report_lines.append("")
    passed = sum(1 for e in entries if e.ok)
    failed = sum(1 for e in entries if not e.ok)
    report_lines.append(f"总体通过：{passed} / {len(entries)}   失败：{failed}")
    report_lines.append("")
    report_lines.append("一、各模块审计结果")
    report_lines.append("-" * 80)
    for e in entries:
        report_lines.append(e.to_row())
        if e.detail:
            for line in str(e.detail).splitlines()[:8]:
                report_lines.append(f"       | {line[:180]}")
        report_lines.append("")
    report_lines.append("")
    report_lines.append("二、Scoreboard 概览（TABLE_2_v1）")
    report_lines.append("-" * 80)
    overall = scoreboard.get("overall_film_metrics", {})
    for k, v in list(overall.items())[:12]:
        if isinstance(v, dict):
            v_short = "dict(" + ", ".join(list(v.keys())[:5]) + ")"
        elif isinstance(v, list):
            v_short = f"list(len={len(v)})"
        else:
            v_short = str(v)[:120]
        report_lines.append(f"  • {k}: {v_short}")
    report_lines.append("")
    scenes_sb = scoreboard.get("scene_scoreboards", [])
    report_lines.append(f"场景数：{len(scenes_sb)}")
    for s in scenes_sb:
        overview = s.get("scene_overview", {})
        report_lines.append(
            f"  - {s.get('scene_id')}: "
            f"emo={overview.get('dominant_emotion')} "
            f"cpi={overview.get('scene_cpi_score')} "
            f"prosody_voice_emo={(s.get('audio_analysis',{}).get('vocals_features',{}).get('emotion_from_acoustic') or {}).get('label', '?')}"
        )
    report_lines.append("")
    report_lines.append("三、Multi-Agent 综合分析摘要")
    report_lines.append("-" * 80)
    if report_comp:
        report_lines.append("[comprehensive 模式]")
        report_lines.append("  最终摘要：")
        for i in range(0, len(report_comp.final_summary), 120):
            report_lines.append(f"    {report_comp.final_summary[i:i+120]}")
        report_lines.append("")
    if report_mllm and report_mllm.mllm_result:
        report_lines.append(f"[mllm 模式] provider={report_mllm.mllm_result.provider} "
                            f"model={report_mllm.mllm_result.model}")
        report_lines.append(
            f"  关键帧: {report_mllm.critical_frames_shot_ids}"
        )
        for k in ("counterpoint_deep_dive", "director_style_signature",
                  "theory_mapping", "uncertainties"):
            v = report_mllm.mllm_result.structured.get(k)
            if not v:
                continue
            report_lines.append(f"  • {k}:")
            if isinstance(v, list):
                for item in v[:5]:
                    line = str(item)[:240]
                    report_lines.append(f"      - {line}")
            else:
                text = str(v)
                for i in range(0, len(text), 120):
                    report_lines.append(f"      {text[i:i+120]}")
    report_lines.append("")
    report_lines.append("四、输出文件")
    report_lines.append("-" * 80)
    report_lines.append(f"  • {sb_path}")
    report_lines.append(f"  • {orch_path}")
    rep_path = os.path.join(OUT_DIR, "audit_demo_full_report.txt")
    report_lines.append(f"  • {rep_path}")
    report_lines.append("=" * 80)

    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"[OK] 写入 {rep_path}")

    # 终端打开：Windows
    try:
        if os.name == "nt":
            os.startfile(rep_path)  # type: ignore[attr-defined]
    except Exception:
        pass

    print("\n" + ("=" * 70))
    print(f"审计完成：passed={passed}/{len(entries)}  failed={failed}")
    print(("=" * 70))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
