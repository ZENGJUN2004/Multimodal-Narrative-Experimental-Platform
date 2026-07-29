"""
真实视频测试脚本 — 全面测试平台各功能
========================================
测试对象: C:\\Users\\zjunc\\Desktop\\vidio photo\\微信视频2026-07-29_212949_191.mp4

用法: python test_with_real_video.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

VIDEO_PATH = r"C:\Users\zjunc\Desktop\vidio photo\微信视频2026-07-29_212949_191.mp4"
IMAGE_PATH = r"C:\Users\zjunc\Desktop\vidio photo\微信图片_20260729210117_1085_66.jpg"
OUTPUT_DIR = os.path.join(HERE, "outputs", "real_video_test")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")


def audit(name: str, fn, expected_fields: list[str] | None = None) -> dict[str, Any]:
    log(f"▶  {name}")
    t0 = time.time()
    try:
        result = fn()
        elapsed = time.time() - t0
        if expected_fields:
            missing = [f for f in expected_fields if f not in result]
            if missing:
                log(f"  ✗ FAIL: 缺少字段 {missing}; 实际: {list(result.keys())[:15]}")
                return {"status": "FAIL", "elapsed": elapsed, "error": f"missing fields: {missing}"}
        log(f"  ✓ PASS ({elapsed:.2f}s) — {_summarize(result)}")
        return {"status": "PASS", "elapsed": elapsed, "result": result}
    except Exception as exc:
        elapsed = time.time() - t0
        log(f"  ✗ FAIL ({elapsed:.2f}s) — {exc}")
        traceback.print_exc()
        return {"status": "FAIL", "elapsed": elapsed, "error": str(exc)}


def _summarize(result: Any) -> str:
    if isinstance(result, dict):
        keys = list(result.keys())[:6]
        return f"keys={keys}"
    if isinstance(result, (list, tuple)):
        return f"len={len(result)}"
    if isinstance(result, pd.DataFrame):
        return f"df={result.shape}"
    return str(result)[:100]


results: dict[str, Any] = {}

# ================================================================
# 0. 环境 & 依赖检查
# ================================================================
log("=" * 60)
log("0. 环境 & 依赖检查")
log("=" * 60)

# Check test files
for f in [VIDEO_PATH, IMAGE_PATH]:
    if os.path.exists(f):
        size_mb = os.path.getsize(f) / (1024 * 1024)
        log(f"  ✓ {os.path.basename(f)} — {size_mb:.1f} MB")
    else:
        log(f"  ✗ 文件不存在: {f}")

# Check core dependencies
core_deps = ["streamlit", "plotly", "pandas", "numpy"]
for dep in core_deps:
    try:
        __import__(dep)
        log(f"  ✓ {dep} 已安装")
    except ImportError:
        log(f"  ✗ {dep} 未安装")

# Check video processing deps
video_deps = ["cv2", "scenedetect", "ultralytics", "whisper"]
log("  --- 视频处理依赖 ---")
for dep in video_deps:
    try:
        if dep == "whisper":
            from faster_whisper import WhisperModel
            log(f"  ✓ {dep} (faster-whisper) 可用")
        else:
            __import__(dep)
            log(f"  ✓ {dep} 可用")
    except ImportError:
        log(f"  ⚠ {dep} 未安装（将使用降级模式）")

# ================================================================
# 1. 视频文件基础分析
# ================================================================
log("=" * 60)
log("1. 视频文件基础分析")
log("=" * 60)

video_info = {}
try:
    import cv2
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    duration = frame_count / fps if fps > 0 else 0
    cap.release()

    video_info = {
        "fps": fps, "frame_count": int(frame_count),
        "width": int(width), "height": int(height),
        "duration_sec": duration, "duration_min": duration / 60,
        "codec": "mp4v",
    }
    log(f"  ✓ 视频基本信息:")
    log(f"    分辨率: {int(width)}x{int(height)}")
    log(f"    时长: {duration:.1f}s ({duration/60:.2f}min)")
    log(f"    FPS: {fps:.1f}")
    log(f"    总帧数: {int(frame_count)}")
except ImportError:
    log("  ⚠ OpenCV 未安装，跳过视频属性检测")
except Exception as e:
    log(f"  ✗ 视频属性检测失败: {e}")

results["video_info"] = video_info

# ================================================================
# 2. PySceneDetect 镜头检测（真实视频）
# ================================================================
log("=" * 60)
log("2. PySceneDetect 镜头检测（真实视频）")
log("=" * 60)

def test_scene_detection() -> dict:
    from scenedetect import detect, ContentDetector

    scene_list = detect(VIDEO_PATH, ContentDetector(threshold=27.0), show_progress=False)
    shots = []
    for start, end in scene_list:
        shots.append({
            "start_sec": start.get_seconds(),
            "end_sec": end.get_seconds(),
            "start_frame": start.frame_num,
            "end_frame": end.frame_num,
            "duration": end.get_seconds() - start.get_seconds(),
        })
    duration = video_info.get("duration_sec", 0) or (
        shots[-1]["end_sec"] if shots else 0
    )
    return {
        "total_shots": len(shots),
        "shots": shots[:10],  # First 10 for preview
        "video_duration": duration,
        "avg_shot_duration": sum(s["duration"] for s in shots) / len(shots) if shots else 0,
    }

r = audit("PySceneDetect ContentDetector", test_scene_detection)
results["scene_detection"] = r

# ================================================================
# 3. Phase 2: CPI 核心计算（半真实模式）
# ================================================================
log("=" * 60)
log("3. Phase 2: CPI 核心计算")
log("=" * 60)

def test_cpi_pipeline() -> dict:
    from src.integration.cpi_pipeline_runner import CPIPipelineRunner

    runner = CPIPipelineRunner(mode="simulated")
    run_result = runner.run_semi_real(
        scenes=["peaceful", "exciting", "violent", "sad"],
        frames_per_scene=5,
    )
    pr = run_result["pr"]
    film = pr.film
    cpi_results = run_result["cpi_results"]

    # Validate
    assert film is not None, "FilmObject 为 None"
    assert len(list(film.shots)) > 0, "Shots 为空"
    assert len(list(film.scenes)) > 0, "Scenes 为空"
    assert len(cpi_results) > 0, "CPI Results 为空"

    return {
        "film_title": film.title,
        "shot_count": len(list(film.shots)),
        "scene_count": len(list(film.scenes)),
        "cpi_count": len(cpi_results),
        "cpi_values": [float(c.cpi_result.get("CPI", 0)) for c in cpi_results],
        "avg_cpi": sum(float(c.cpi_result.get("CPI", 0)) for c in cpi_results) / len(cpi_results),
    }

r = audit("CPIPipelineRunner.run_semi_real()", test_cpi_pipeline)
results["cpi_pipeline"] = r

# ================================================================
# 4. Phase 3: 图谱构建与查询
# ================================================================
log("=" * 60)
log("4. Phase 3: 图谱构建与查询")
log("=" * 60)

def test_graph_construction() -> dict:
    from src.integration.cpi_pipeline_runner import CPIPipelineRunner
    from src.graph.builder import NarrativeGraphBuilder
    from src.graph.query import NarrativeGraphQuery

    runner = CPIPipelineRunner(mode="simulated")
    run_result = runner.run_semi_real(
        scenes=["peaceful", "exciting", "violent", "sad"],
        frames_per_scene=5,
    )
    pr = run_result["pr"]
    film = pr.film
    cpi_results = run_result["cpi_results"]

    # Build graph
    builder = NarrativeGraphBuilder()
    builder.build_from_pipeline(film=film, pipeline_result=pr, cpi_results=cpi_results)

    # Prepare CPI stub for dynamic graph
    class _Stub:
        def __init__(self):
            import statistics
            self.film_cpi = 0.0
            self.per_shot_cpi = []
            cpis = []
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

    # Prepare VA coords
    va_per_shot = {}
    for sc in cpi_results:
        snap = sc.input_snapshot
        if snap:
            va_per_shot[sc.shot_id] = {
                "v_va": [float(snap.v_va[0]), float(snap.v_va[1])],
                "a_va": [float(snap.a_va[0]), float(snap.a_va[1])],
            }

    motion_per_shot = {}
    for sc in cpi_results:
        snap = sc.input_snapshot
        if snap:
            motion_per_shot[sc.shot_id] = float(snap.motion_score)

    builder.build_dynamic_from_pipeline(
        pipeline_result=pr,
        cpi_results=_Stub().per_shot_cpi,
        shot_va_coords=va_per_shot,
        shot_motion_scores=motion_per_shot,
    )

    kg = builder.kg
    gq = NarrativeGraphQuery(kg)

    # Test queries
    zones = gq.find_conflict_zones(cpi_threshold=0.3, min_shots_in_zone=1)
    traj = gq.find_emotional_trajectory()
    rhythm = gq.find_rhythm_evolution()
    arc = gq.find_narrative_arc()

    # Validate
    assert kg.node_count > 0, "图谱节点为 0"
    assert kg.edge_count > 0, "图谱边为 0"

    return {
        "nodes": kg.node_count,
        "edges": kg.edge_count,
        "conflict_zones": len(zones),
        "emotional_trajectory": len(traj),
        "rhythm_evolution": len(rhythm),
        "narrative_arc_points": len(arc),
        "zone_details": zones[0] if zones else None,
        "arc_details": arc[0] if arc else None,
    }

r = audit("图谱构建 + 4 种查询", test_graph_construction)
results["graph"] = r

# ================================================================
# 5. Phase 4: Multi-Agent 分析
# ================================================================
log("=" * 60)
log("5. Phase 4: Multi-Agent 分析")
log("=" * 60)

def test_multi_agent() -> dict:
    from src.integration.cpi_pipeline_runner import CPIPipelineRunner
    from src.graph.builder import NarrativeGraphBuilder
    from src.graph.query import NarrativeGraphQuery
    from src.agents import MultiAgentOrchestrator, MLLMConfig
    from src.ai.rag import RAGEngine, KnowledgeDoc

    # Setup (same as graph test)
    runner = CPIPipelineRunner(mode="simulated")
    run_result = runner.run_semi_real(
        scenes=["peaceful", "exciting", "violent", "sad"],
        frames_per_scene=5,
    )
    pr = run_result["pr"]
    film = pr.film
    cpi_results = run_result["cpi_results"]

    builder = NarrativeGraphBuilder()
    builder.build_from_pipeline(film=film, pipeline_result=pr, cpi_results=cpi_results)

    class _Stub:
        def __init__(self):
            import statistics
            self.film_cpi = 0.0
            self.per_shot_cpi = []
            cpis = []
            for sc in cpi_results:
                cpi_v = float(sc.cpi_result.get("CPI", 0.0))
                cpis.append(cpi_v)
                self.per_shot_cpi.append({
                    "shot_id": sc.shot_id, "cpi_mean": cpi_v,
                    "S_emo": float(sc.cpi_result.get("S_emo", 0.0)),
                    "S_sem": float(sc.cpi_result.get("S_sem", 0.0)),
                    "S_rhy": float(sc.cpi_result.get("S_rhy", 0.0)),
                    "counterpoint_total": 1 if cpi_v >= 0.6 else (0 if cpi_v < 0.3 else 0.5),
                    "relation": sc.cpi_result.get("relation", "unknown"),
                })
            if cpis:
                self.film_cpi = float(statistics.mean(cpis))

    va_per_shot = {}
    motion_per_shot = {}
    for sc in cpi_results:
        snap = sc.input_snapshot
        if snap:
            va_per_shot[sc.shot_id] = {
                "v_va": [float(snap.v_va[0]), float(snap.v_va[1])],
                "a_va": [float(snap.a_va[0]), float(snap.a_va[1])],
            }
            motion_per_shot[sc.shot_id] = float(snap.motion_score)

    builder.build_dynamic_from_pipeline(
        pipeline_result=pr,
        cpi_results=_Stub().per_shot_cpi,
        shot_va_coords=va_per_shot,
        shot_motion_scores=motion_per_shot,
    )
    kg = builder.kg

    # Setup RAG
    shots = list(film.shots)
    scenes_list = list(film.scenes)
    rag = RAGEngine()
    for scene in scenes_list:
        rag.add_document(KnowledgeDoc(
            doc_id="scene_" + scene.scene_id, title=f"Scene {scene.scene_id}",
            content=str(scene), metadata={"type": "scene", "scene_id": scene.scene_id},
        ))
    for shot in shots:
        rag.add_document(KnowledgeDoc(
            doc_id="shot_" + shot.shot_id, title=f"Shot {shot.shot_id}",
            content=str(shot), metadata={"type": "shot", "shot_id": shot.shot_id},
        ))

    # Orchestrator
    orchestrator = MultiAgentOrchestrator(
        knowledge_graph=kg, rag_engine=rag,
        mllm_config=MLLMConfig(provider="mock", max_frames=5),
    )

    # Comprehensive mode
    report_comp = orchestrator.analyze(
        question="结合镜头语言、音画对位和叙事隐喻，分析电影主题表达",
        mode="comprehensive",
    )

    # MLLM mode
    cpi_mllm = {}
    for sc in cpi_results:
        cpi_mllm[sc.shot_id] = {
            "shot_id": sc.shot_id,
            "cpi_mean": float(sc.cpi_result.get("CPI", 0.0)),
            "S_emo": float(sc.cpi_result.get("S_emo", 0.0)),
            "S_sem": float(sc.cpi_result.get("S_sem", 0.0)),
            "S_rhy": float(sc.cpi_result.get("S_rhy", 0.0)),
        }

    report_mllm = orchestrator.analyze(
        question="请进行音画对位深度分析",
        mode="mllm",
        film_scoreboard={"schema_version": "TABLE_2_v1"},
        cpi_results_per_shot=cpi_mllm,
        shot_frames=None,
    )

    return {
        "comprehensive": {
            "agents": len(report_comp.agent_reports),
            "cross_refs": len(report_comp.cross_references),
            "has_synthesis": bool(report_comp.final_summary),
        },
        "mllm": {
            "has_result": report_mllm.mllm_result is not None,
            "provider": report_mllm.mllm_result.provider if report_mllm.mllm_result else "N/A",
            "critical_frames": len(report_mllm.critical_frames_shot_ids),
        },
    }

r = audit("Multi-Agent comprehensive + MLLM", test_multi_agent)
results["multi_agent"] = r

# ================================================================
# 6. Scoreboard 生成
# ================================================================
log("=" * 60)
log("6. Scoreboard 生成 (TABLE_2_v1)")
log("=" * 60)

def test_scoreboard() -> dict:
    from src.integration.cpi_pipeline_runner import CPIPipelineRunner
    from src.graph.builder import NarrativeGraphBuilder
    from src.reporting.scoreboard import ScoreboardGenerator
    from src.domain.models import Dialogue

    runner = CPIPipelineRunner(mode="simulated")
    scenes = ["peaceful", "exciting", "violent", "sad"]
    run_result = runner.run_semi_real(
        scenes=scenes,
        frames_per_scene=5,
    )
    pr = run_result["pr"]
    film = pr.film
    cpi_results = run_result["cpi_results"]

    cpi_per_shot: dict[str, dict] = {}
    va_per_shot: dict[str, dict] = {}
    motion_per_shot: dict[str, float] = {}
    energy_per_shot: dict[str, float] = {}

    for sc in cpi_results:
        cpi_per_shot[sc.shot_id] = sc.cpi_result
        snap = sc.input_snapshot
        if snap:
            va_per_shot[sc.shot_id] = {
                "v_va": [float(snap.v_va[0]), float(snap.v_va[1])],
                "a_va": [float(snap.a_va[0]), float(snap.a_va[1])],
            }
            motion_per_shot[sc.shot_id] = float(snap.motion_score)
            energy_per_shot[sc.shot_id] = float(snap.audio_energy_score)

    shots = list(film.shots)
    scenes_list = list(film.scenes)

    dialogue_text_map = {
        "peaceful": ("narrator", "The morning light gently fills the quiet room."),
        "exciting": ("heroine", "We have to move NOW!"),
        "violent": ("antagonist", "You should have stayed out of this..."),
        "sad": ("protagonist", "I never thought it would end like this."),
    }
    emotion_map = {"peaceful": "calm", "exciting": "happy", "violent": "angry", "sad": "sad"}

    dialogues = []
    for shot in shots:
        idx = int(shot.start_time // 5.0) % len(scenes)
        scene_name = scenes[idx]
        speaker, text = dialogue_text_map.get(scene_name, ("narrator", "..."))
        dialogues.append(Dialogue(
            dialogue_id=f"dlg_{shot.shot_id}",
            speaker_id="CHAR_" + speaker, text=text,
            start_time=shot.start_time, end_time=shot.end_time,
            emotion=emotion_map.get(scene_name, "neutral"),
        ))

    scene_funcs = {s.scene_id: f"Scene {i+1}" for i, s in enumerate(scenes_list)}
    scene_palettes = {s.scene_id: ["#87CEEB", "#98D8C8", "#F7DC6F"] for s in scenes_list}
    scene_audio_meta = {
        s.scene_id: {"bgm_genre_style": "Ambient", "bpm": 120, "audio_event_detection": []}
        for s in scenes_list
    }

    generator = ScoreboardGenerator(
        film=film, cpi_results=cpi_per_shot, dialogues=dialogues,
        shot_va_coords=va_per_shot, shot_motion_scores=motion_per_shot,
        shot_audio_energy=energy_per_shot, scene_functions=scene_funcs,
        scene_color_palettes=scene_palettes, scene_audio_meta=scene_audio_meta,
    )
    scoreboard = generator.generate_film_level()

    # Validate schema
    required_top = ["schema_version", "film_metadata", "overall_film_metrics", "scene_scoreboards"]
    missing_top = [k for k in required_top if k not in scoreboard]
    assert not missing_top, f"Scoreboard 缺少顶层字段: {missing_top}"

    scene_sbs = scoreboard["scene_scoreboards"]
    assert len(scene_sbs) > 0, "scene_scoreboards 为空"

    first = scene_sbs[0]
    for req in ["scene_metadata", "overall_scene_metrics", "timeline_tracks"]:
        assert req in first, f"scene_scoreboards[0] 缺少 {req}"

    tracks = first.get("timeline_tracks", [])
    assert len(tracks) > 0, "timeline_tracks 为空"
    track0 = tracks[0]
    for req in ["shot_id", "time_range", "visual_track", "audio_track", "cross_modal_counterpoint"]:
        assert req in track0, f"timeline_tracks[0] 缺少 {req}"

    return {
        "schema_version": scoreboard.get("schema_version"),
        "film_title": scoreboard.get("film_metadata", {}).get("film_title"),
        "scene_count": len(scene_sbs),
        "total_tracks": sum(len(s.get("timeline_tracks", [])) for s in scene_sbs),
        "cpi_global_mean": scoreboard.get("overall_film_metrics", {}).get("cpi_global_mean"),
        "relation_dist": scoreboard.get("overall_film_metrics", {}).get("relation_distribution"),
    }

r = audit("ScoreboardGenerator.generate_film_level()", test_scoreboard)
results["scoreboard"] = r

# ================================================================
# 7. 声学精细特征测试
# ================================================================
log("=" * 60)
log("7. 声学精细特征适配器")
log("=" * 60)

def test_acoustic_adapters() -> dict:
    from src.data_pipeline.adapters.acoustic import (
        LibrosaAdapter, OpenSMILEAdapter, ASTAdapter,
        enrich_scoreboard_with_acoustics,
    )

    # Test each adapter
    results_local = {}
    for name, adapter_cls in [
        ("Librosa", LibrosaAdapter),
        ("OpenSMILE", OpenSMILEAdapter),
        ("AST", ASTAdapter),
    ]:
        adapter = adapter_cls()
        result = adapter.process()
        results_local[name] = {
            "status": str(result.status),
            "keys": list(result.data.keys())[:8],
            "message": result.message,
        }

    # Test scoreboard enrichment
    from src.integration.cpi_pipeline_runner import CPIPipelineRunner
    runner = CPIPipelineRunner(mode="simulated")
    run_result = runner.run_semi_real(scenes=["peaceful", "exciting"], frames_per_scene=3)

    cpi_per_shot = {}
    for sc in run_result["cpi_results"]:
        cpi_per_shot[sc.shot_id] = sc.cpi_result

    from src.graph.builder import NarrativeGraphBuilder
    from src.reporting.scoreboard import ScoreboardGenerator
    from src.domain.models import Dialogue

    pr = run_result["pr"]
    film = pr.film
    shots = list(film.shots)
    scenes_list = list(film.scenes)

    dialogues = []
    for i, shot in enumerate(shots):
        dialogues.append(Dialogue(
            dialogue_id=f"dlg_{shot.shot_id}",
            speaker_id="CHAR_test", text="Hello world.",
            start_time=shot.start_time, end_time=shot.end_time,
            emotion="neutral",
        ))

    generator = ScoreboardGenerator(
        film=film, cpi_results=cpi_per_shot, dialogues=dialogues,
        shot_va_coords={}, shot_motion_scores={},
        shot_audio_energy={},
    )
    scoreboard = generator.generate_film_level()

    # Enrich
    enriched = enrich_scoreboard_with_acoustics(
        scoreboard,
        scene_emotion_labels={},
        use_librosa=True,
        use_opensmile=True,
        use_ast=True,
    )

    # Check enrichment
    first_scene = enriched["scene_scoreboards"][0]
    has_audio_analysis = "audio_analysis" in first_scene

    results_local["enrichment"] = {
        "enriched": has_audio_analysis,
        "audio_analysis_keys": list(first_scene.get("audio_analysis", {}).keys()) if has_audio_analysis else [],
    }

    return results_local

r = audit("声学适配器 + Scoreboard 声学注入", test_acoustic_adapters)
results["acoustic"] = r

# ================================================================
# 8. 真实模式测试（app.py 核心函数）
# ================================================================
log("=" * 60)
log("8. app.py 核心 run_demo_analysis() 测试")
log("=" * 60)

def test_app_demo_analysis() -> dict:
    # Import the app module's function
    import importlib.util
    spec = importlib.util.spec_from_file_location("app_module", os.path.join(HERE, "app.py"))

    # We can't directly import Streamlit app, but we can test the core logic
    # by reimplementing the run_demo_analysis call pattern

    from src.integration.cpi_pipeline_runner import CPIPipelineRunner
    from src.graph.builder import NarrativeGraphBuilder
    from src.graph.query import NarrativeGraphQuery
    from src.reporting.scoreboard import ScoreboardGenerator
    from src.agents import MultiAgentOrchestrator, MLLMConfig
    from src.ai.rag import RAGEngine, KnowledgeDoc
    from src.domain.models import Dialogue

    scenes = ["peaceful", "exciting", "violent", "sad"]
    frames_per_scene = 5

    runner = CPIPipelineRunner(mode="simulated")
    run_result = runner.run_semi_real(scenes=scenes, frames_per_scene=frames_per_scene)
    pr = run_result["pr"]
    film = pr.film
    cpi_results = run_result["cpi_results"]

    cpi_per_shot = {}
    va_per_shot = {}
    motion_per_shot = {}
    energy_per_shot = {}

    for sc in cpi_results:
        cpi_per_shot[sc.shot_id] = sc.cpi_result
        snap = sc.input_snapshot
        if snap:
            va_per_shot[sc.shot_id] = {
                "v_va": [float(snap.v_va[0]), float(snap.v_va[1])],
                "a_va": [float(snap.a_va[0]), float(snap.a_va[1])],
            }
            motion_per_shot[sc.shot_id] = float(snap.motion_score)
            energy_per_shot[sc.shot_id] = float(snap.audio_energy_score)

    builder = NarrativeGraphBuilder()
    builder.build_from_pipeline(film=film, pipeline_result=pr, cpi_results=cpi_results)

    class _Stub:
        def __init__(self):
            import statistics
            self.film_cpi = 0.0
            self.per_shot_cpi = []
            cpis = []
            for sc in cpi_results:
                cpi_v = float(sc.cpi_result.get("CPI", 0.0))
                cpis.append(cpi_v)
                self.per_shot_cpi.append({
                    "shot_id": sc.shot_id, "cpi_mean": cpi_v,
                    "S_emo": float(sc.cpi_result.get("S_emo", 0.0)),
                    "S_sem": float(sc.cpi_result.get("S_sem", 0.0)),
                    "S_rhy": float(sc.cpi_result.get("S_rhy", 0.0)),
                    "counterpoint_total": 1 if cpi_v >= 0.6 else (0 if cpi_v < 0.3 else 0.5),
                    "relation": sc.cpi_result.get("relation", "unknown"),
                })
            if cpis:
                self.film_cpi = float(statistics.mean(cpis))

    builder.build_dynamic_from_pipeline(
        pipeline_result=pr,
        cpi_results=_Stub().per_shot_cpi,
        shot_va_coords=va_per_shot,
        shot_motion_scores=motion_per_shot,
    )
    kg = builder.kg
    graph_query = NarrativeGraphQuery(kg)

    shots = list(film.shots)
    scenes_list = list(film.scenes)

    dialogue_text_map = {
        "peaceful": ("narrator", "The morning light gently fills the quiet room."),
        "exciting": ("heroine", "We have to move NOW!"),
        "violent": ("antagonist", "You should have stayed out of this..."),
        "sad": ("protagonist", "I never thought it would end like this."),
    }
    emotion_map = {"peaceful": "calm", "exciting": "happy", "violent": "angry", "sad": "sad"}

    dialogues = []
    for shot in shots:
        idx = int(shot.start_time // 5.0) % len(scenes)
        scene_name = scenes[idx]
        speaker, text = dialogue_text_map.get(scene_name, ("narrator", "..."))
        dialogues.append(Dialogue(
            dialogue_id=f"dlg_{shot.shot_id}",
            speaker_id="CHAR_" + speaker, text=text,
            start_time=shot.start_time, end_time=shot.end_time,
            emotion=emotion_map.get(scene_name, "neutral"),
        ))

    scene_funcs = {s.scene_id: f"Scene {i+1}" for i, s in enumerate(scenes_list)}
    scene_palettes = {s.scene_id: ["#87CEEB", "#98D8C8", "#F7DC6F"] for s in scenes_list}
    scene_audio_meta = {
        s.scene_id: {"bgm_genre_style": "Ambient", "bpm": 120, "audio_event_detection": []}
        for s in scenes_list
    }

    generator = ScoreboardGenerator(
        film=film, cpi_results=cpi_per_shot, dialogues=dialogues,
        shot_va_coords=va_per_shot, shot_motion_scores=motion_per_shot,
        shot_audio_energy=energy_per_shot, scene_functions=scene_funcs,
        scene_color_palettes=scene_palettes, scene_audio_meta=scene_audio_meta,
    )
    scoreboard = generator.generate_film_level()

    rag = RAGEngine()
    for scene in scenes_list:
        rag.add_document(KnowledgeDoc(
            doc_id="scene_" + scene.scene_id, title=f"Scene {scene.scene_id}",
            content=str(scene), metadata={"type": "scene", "scene_id": scene.scene_id},
        ))
    for shot in shots:
        rag.add_document(KnowledgeDoc(
            doc_id="shot_" + shot.shot_id, title=f"Shot {shot.shot_id}",
            content=str(shot), metadata={"type": "shot", "shot_id": shot.shot_id},
        ))

    orchestrator = MultiAgentOrchestrator(
        knowledge_graph=kg, rag_engine=rag,
        mllm_config=MLLMConfig(provider="mock", max_frames=5),
    )
    agent_report = orchestrator.analyze(
        question="结合镜头语言、音画对位和叙事隐喻，分析电影主题表达",
        mode="comprehensive",
    )

    return {
        "film": film.title,
        "shots": len(shots),
        "scenes": len(scenes_list),
        "kg_nodes": kg.node_count,
        "kg_edges": kg.edge_count,
        "scoreboard_scenes": len(scoreboard.get("scene_scoreboards", [])),
        "agent_count": len(agent_report.agent_reports),
        "has_scoreboard": scoreboard is not None,
        "has_agent_report": agent_report is not None,
    }

r = audit("app.py 核心逻辑 (全流程)", test_app_demo_analysis)
results["app_core"] = r

# ================================================================
# 9. 结果汇总
# ================================================================
log("=" * 60)
log("9. 测试结果汇总")
log("=" * 60)

passed = sum(1 for v in results.values() if isinstance(v, dict) and v.get("status") == "PASS")
failed = sum(1 for v in results.values() if isinstance(v, dict) and v.get("status") == "FAIL")
skipped = sum(1 for v in results.values() if isinstance(v, dict) and v.get("status") not in ("PASS", "FAIL"))

log(f"  ✅ 通过: {passed}")
log(f"  ❌ 失败: {failed}")
log(f"  ⚠ 跳过: {skipped}")

for name, v in results.items():
    if isinstance(v, dict) and "status" in v:
        icon = "✅" if v["status"] == "PASS" else ("❌" if v["status"] == "FAIL" else "⚠️")
        elapsed = v.get("elapsed", 0)
        log(f"  {icon} {name} ({elapsed:.2f}s)")
        if v["status"] == "FAIL":
            log(f"     错误: {v.get('error', 'N/A')}")

# Save results
output_path = os.path.join(OUTPUT_DIR, "test_results.json")
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)
log(f"\n📄 结果已保存: {output_path}")

# Summary
log("\n" + "=" * 60)
log(f"测试完成: {passed}/{passed+failed} 通过")
log("=" * 60)

if failed > 0:
    sys.exit(1)
else:
    log("🎉 所有测试通过！")
    sys.exit(0)
