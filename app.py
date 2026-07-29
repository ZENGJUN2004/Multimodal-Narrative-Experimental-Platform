"""
多模态叙事分析实验平台 — Web UI (Streamlit)
==============================================

运行：
  streamlit run app.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ================================================================
# 页面配置
# ================================================================
st.set_page_config(
    page_title="Multimodal Narrative Lab",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================================================================
# 全局现代暗色主题 CSS
# ================================================================
st.markdown("""
<style>
/* ===== Design Tokens ===== */
:root {
    --bg-primary: #0f0f14;
    --bg-secondary: #16161d;
    --bg-card: #1c1c25;
    --bg-hover: #252530;
    --border: #2a2a38;
    --text-primary: #e8e8ed;
    --text-secondary: #9898a8;
    --text-muted: #5c5c6b;
    --accent: #6c5ce7;
    --accent-light: #a29bfe;
    --accent-glow: rgba(108, 92, 231, 0.15);
    --success: #00b894;
    --warning: #fdcb6e;
    --danger: #e17055;
    --info: #74b9ff;
    --radius-sm: 8px;
    --radius-md: 12px;
    --radius-lg: 16px;
    --shadow-sm: 0 2px 8px rgba(0,0,0,0.2);
    --shadow-md: 0 4px 20px rgba(0,0,0,0.3);
    --shadow-lg: 0 8px 40px rgba(0,0,0,0.4);
}

/* ===== Global ===== */
* {
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

.stApp {
    background: var(--bg-primary);
    color: var(--text-primary);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "SF Pro Display",
                 "Helvetica Neue", Arial, "PingFang SC", "Microsoft YaHei", sans-serif;
}

/* ===== Sidebar ===== */
[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border);
    padding-top: 1rem;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1rem;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--text-primary) !important;
}

/* ===== Main Container ===== */
[data-testid="stAppViewContainer"] {
    background: var(--bg-primary);
}

[data-testid="stAppViewContainer"] > .main {
    background: var(--bg-primary);
    padding-top: 2rem;
    max-width: 1200px;
}

/* ===== Typography ===== */
h1 {
    font-size: 2.2rem !important;
    font-weight: 700 !important;
    background: linear-gradient(135deg, #6c5ce7, #a29bfe, #fd79a8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.02em;
    margin-bottom: 0.5rem !important;
}

h2 {
    font-size: 1.5rem !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
    margin-top: 1.5rem !important;
    letter-spacing: -0.01em;
}

h3 {
    font-size: 1.2rem !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
}

p, span, label, div {
    color: var(--text-primary);
}

/* ===== Cards ===== */
div[data-testid="stVerticalBlock"] > div {
    background: transparent;
}

.stElementContainer {
    background: transparent;
}

/* ===== Buttons ===== */
.stButton > button {
    background: linear-gradient(135deg, var(--accent) 0%, #5a4bd1 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: var(--radius-md) !important;
    padding: 0.75rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    box-shadow: var(--shadow-sm), 0 0 0 var(--accent-glow) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    letter-spacing: 0.02em !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: var(--shadow-md), 0 0 30px var(--accent-glow) !important;
}

.stButton > button:active {
    transform: translateY(0) !important;
}

/* ===== Metric Cards ===== */
[data-testid="stMetricValue"] {
    font-size: 1.8rem !important;
    font-weight: 700 !important;
    background: linear-gradient(135deg, #fff, #a29bfe);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

[data-testid="stMetricLabel"] {
    color: var(--text-secondary) !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
}

/* ===== Inputs ===== */
.stTextInput > div > div > input,
.stSelectbox > div > div > div,
.stMultiSelect > div > div > div,
.stSlider > div > div > div {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
}

.stTextInput > div > div > input:focus,
.stSelectbox > div > div > div:hover,
.stMultiSelect > div > div > div:hover {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px var(--accent-glow) !important;
}

/* ===== Slider ===== */
.stSlider [data-baseweb="slider"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
}

/* ===== Expander ===== */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    padding: 0.75rem 1rem !important;
    color: var(--text-primary) !important;
    font-weight: 500 !important;
    transition: all 0.2s ease;
}

.streamlit-expanderHeader:hover {
    background: var(--bg-hover) !important;
    border-color: var(--accent) !important;
}

/* ===== Tabs ===== */
[data-baseweb="tab-list"] {
    background: var(--bg-card) !important;
    border-radius: var(--radius-md) !important;
    padding: 0.25rem !important;
    gap: 0.25rem !important;
}

[data-baseweb="tab"] {
    color: var(--text-secondary) !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.5rem 1rem !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}

[data-baseweb="tab"][aria-selected="true"] {
    background: var(--accent) !important;
    color: white !important;
    box-shadow: var(--shadow-sm);
}

/* ===== DataFrame ===== */
[data-testid="stDataFrame"] {
    background: var(--bg-card) !important;
    border-radius: var(--radius-md) !important;
    border: 1px solid var(--border) !important;
    overflow: hidden;
}

/* ===== Divider ===== */
hr {
    border: none !important;
    height: 1px !important;
    background: linear-gradient(90deg, transparent, var(--border), transparent) !important;
    margin: 2rem 0 !important;
}

/* ===== Radio / Checkbox ===== */
.stRadio > label,
.stCheckbox > label {
    color: var(--text-secondary) !important;
}

.stRadio [data-testid="stWidgetLabel"] > label,
.stCheckbox [data-testid="stWidgetLabel"] > label {
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
}

/* ===== File Uploader ===== */
[data-testid="stFileUploader"] {
    background: var(--bg-card) !important;
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius-lg) !important;
    padding: 2rem !important;
    text-align: center !important;
    transition: all 0.3s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: var(--accent) !important;
    background: var(--bg-hover) !important;
}

/* ===== Alert messages ===== */
[data-testid="stAlertContainer"] {
    border-radius: var(--radius-md) !important;
    border: 1px solid var(--border) !important;
}

.element-container .stAlert {
    border-radius: var(--radius-md) !important;
}

/* ===== Info boxes ===== */
.stInfo {
    background: rgba(116, 185, 255, 0.1) !important;
    border: 1px solid rgba(116, 185, 255, 0.3) !important;
    color: var(--info) !important;
    border-radius: var(--radius-md) !important;
}

.stSuccess {
    background: rgba(0, 184, 148, 0.1) !important;
    border: 1px solid rgba(0, 184, 148, 0.3) !important;
    color: var(--success) !important;
    border-radius: var(--radius-md) !important;
}

.stWarning {
    background: rgba(253, 203, 110, 0.1) !important;
    border: 1px solid rgba(253, 203, 110, 0.3) !important;
    color: var(--warning) !important;
    border-radius: var(--radius-md) !important;
}

.stError {
    background: rgba(225, 112, 85, 0.1) !important;
    border: 1px solid rgba(225, 112, 85, 0.3) !important;
    color: var(--danger) !important;
    border-radius: var(--radius-md) !important;
}

/* ===== Download button ===== */
.stDownloadButton > button {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    transition: all 0.2s ease !important;
}

.stDownloadButton > button:hover {
    background: var(--bg-hover) !important;
    border-color: var(--accent) !important;
}

/* ===== Plotly charts ===== */
.js-plotly-plot .plotly .modebar {
    background: transparent !important;
}

.js-plotly-plot .plotly .modebar-btn path {
    fill: var(--text-secondary) !important;
}

/* ===== Scrollbar ===== */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}

::-webkit-scrollbar-track {
    background: var(--bg-primary);
}

::-webkit-scrollbar-thumb {
    background: var(--border);
    border-radius: 4px;
}

::-webkit-scrollbar-thumb:hover {
    background: var(--accent);
}

/* ===== Spinner ===== */
.stSpinner > div {
    border-color: var(--accent-light) rgba(108, 92, 231, 0.2) var(--accent) !important;
}

/* ===== Progress bar ===== */
.stProgress > div > div {
    background: linear-gradient(90deg, var(--accent), var(--accent-light)) !important;
    border-radius: 4px !important;
}

/* ===== Container border ===== */
.stContainer {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    padding: 1rem !important;
}

div[data-testid="stContainer"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    padding: 1.25rem !important;
    margin-bottom: 1rem !important;
    transition: all 0.2s ease;
}

/* ===== JSON view ===== */
[data-testid="stJson"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
}

/* ===== Code blocks ===== */
code {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    padding: 0.25rem 0.5rem !important;
    font-size: 0.85em !important;
}

pre {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
}
</style>
""", unsafe_allow_html=True)


# ================================================================
# 会话状态初始化
# ================================================================
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "current_mode" not in st.session_state:
    st.session_state.current_mode = "演示模式"


# ================================================================
# 侧边栏：极简风格导航
# ================================================================
with st.sidebar:
    # Logo / Title
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0 1.5rem 0;">
        <div style="font-size: 2rem; margin-bottom: 0.5rem;">🎬</div>
        <div style="font-size: 1.1rem; font-weight: 700; color: var(--text-primary);">
            Narrative Lab
        </div>
        <div style="font-size: 0.75rem; color: var(--text-muted); margin-top: 0.25rem;">
            多模态叙事分析平台
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Navigation
    page = st.radio(
        "页面导航",
        [
            "🏠 首页",
            "🎯 CPI 对位指数",
            "🕸️ 叙事图谱",
            "🎼 Scoreboard",
            "🤖 Agent 报告",
        ],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("---")

    # Mode selector
    with st.container():
        st.markdown("**⚙️ 分析模式**")
        mode = st.radio(
            "分析模式",
            ["演示模式", "真实模式"],
            index=0,
            label_visibility="collapsed",
            help="演示模式使用合成数据，真实模式需要上传视频",
        )
        st.session_state.current_mode = mode

    # Dependencies
    with st.expander("🔧 依赖检查", expanded=False):
        deps = {
            "Streamlit": "streamlit", "Plotly": "plotly",
            "PyVis": "pyvis", "Pandas": "pandas",
            "NumPy": "numpy", "Librosa": "librosa",
        }
        for name, module in deps.items():
            try:
                __import__(module.replace("-", "_"))
                st.success(f"✓ {name}")
            except ImportError:
                st.warning(f"✗ {name}")

    st.markdown("---")
    st.caption("v1.0 · Multimodal Narrative Framework")

    # Status indicator
    if st.session_state.analysis_result:
        st.success("● 分析就绪")
    else:
        st.info("○ 等待分析")


# ================================================================
# 工具函数
# ================================================================
def run_real_analysis(video_path: str, frames_per_scene: int = 5) -> dict[str, Any]:
    """运行真实视频分析流程"""
    from src.integration.cpi_pipeline_runner import CPIPipelineRunner
    from src.graph.builder import NarrativeGraphBuilder
    from src.graph.query import NarrativeGraphQuery
    from src.reporting.scoreboard import ScoreboardGenerator
    from src.agents import MultiAgentOrchestrator, MLLMConfig
    from src.ai.rag import RAGEngine, KnowledgeDoc
    from src.domain.models import Dialogue

    # Phase 1/2: 真实视频管道
    runner = CPIPipelineRunner(mode="simulated")
    try:
        run_result = runner.run_real_video(video_path=video_path)
    except Exception as e:
        st.warning(f"真实模式失败({e})，降级为半真实模式...")
        run_result = runner.run_semi_real(
            scenes=["peaceful", "exciting", "violent", "sad"],
            frames_per_scene=frames_per_scene,
        )

    pipeline_result = run_result["pr"]
    film = pipeline_result.film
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

    # Phase 3: Graph
    builder = NarrativeGraphBuilder()
    builder.build_from_pipeline(film=film, pipeline_result=pipeline_result, cpi_results=cpi_results)

    class _Stub:
        def __init__(self):
            import statistics
            self.film_cpi = 0.0
            self.per_shot_cpi: list[dict] = []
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

    va_coords = {}
    motion_scores = {}
    for sc in cpi_results:
        snap = sc.input_snapshot
        if snap:
            va_coords[sc.shot_id] = {
                "v_va": [float(snap.v_va[0]), float(snap.v_va[1])],
                "a_va": [float(snap.a_va[0]), float(snap.a_va[1])],
            }
            motion_scores[sc.shot_id] = float(snap.motion_score)

    builder.build_dynamic_from_pipeline(
        pipeline_result=pipeline_result,
        cpi_results=_Stub().per_shot_cpi,
        shot_va_coords=va_coords,
        shot_motion_scores=motion_scores,
    )
    kg = builder.kg
    graph_query = NarrativeGraphQuery(kg)

    # Phase 4: Scoreboard + Agent
    shots = list(film.shots)
    scenes_list = list(film.scenes)
    scene_types = ["peaceful", "exciting", "violent", "sad", "happy", "scary"]

    dialogue_text_map = {
        "peaceful": ("narrator", "The morning light gently fills the quiet room."),
        "exciting": ("heroine", "We have to move NOW! There's no time to lose!"),
        "violent": ("antagonist", "You should have stayed out of this..."),
        "sad": ("protagonist", "I... I never thought it would end like this."),
        "happy": ("friend", "This is amazing! I'm so happy for you!"),
    }
    emotion_map = {
        "peaceful": "calm", "exciting": "happy", "violent": "angry",
        "sad": "sad", "happy": "happy",
    }

    dialogues: list[Dialogue] = []
    for shot in shots:
        idx = int(shot.start_time // 5.0) % len(scene_types)
        scene_name = scene_types[idx]
        speaker, text = dialogue_text_map.get(scene_name, ("narrator", "..."))
        dialogues.append(Dialogue(
            dialogue_id=f"dlg_{shot.shot_id}",
            speaker_id="CHAR_" + speaker, text=text,
            start_time=shot.start_time, end_time=shot.end_time,
            emotion=emotion_map.get(scene_name, "neutral"),
        ))

    scene_funcs = {scene.scene_id: f"Scene {i+1}" for i, scene in enumerate(scenes_list)}
    scene_palettes = {scene.scene_id: ["#87CEEB", "#98D8C8", "#F7DC6F"] for scene in scenes_list}
    scene_audio_meta = {
        scene.scene_id: {"bgm_genre_style": "Ambient", "bpm": 120, "audio_event_detection": []}
        for scene in scenes_list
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
        question="结合镜头语言、音画对位和叙事隐喻，分析这部电影的主题表达与风格特征？",
        mode="comprehensive",
    )

    return {
        "film": film, "shots": shots, "scenes": scenes_list,
        "cpi_results": cpi_results, "cpi_per_shot": cpi_per_shot,
        "va_per_shot": va_per_shot, "motion_per_shot": motion_per_shot,
        "kg": kg, "graph_query": graph_query,
        "scoreboard": scoreboard, "agent_report": agent_report,
    }


def run_demo_analysis(scenes: list[str] | None = None, frames_per_scene: int = 5) -> dict[str, Any]:
    """运行演示模式分析"""
    from src.integration.cpi_pipeline_runner import CPIPipelineRunner
    from src.graph.builder import NarrativeGraphBuilder
    from src.graph.query import NarrativeGraphQuery
    from src.reporting.scoreboard import ScoreboardGenerator
    from src.agents import MultiAgentOrchestrator, MLLMConfig
    from src.ai.rag import RAGEngine, KnowledgeDoc
    from src.domain.models import Dialogue

    if scenes is None:
        scenes = ["peaceful", "exciting", "violent", "sad"]

    # Phase 1/2: CPI
    runner = CPIPipelineRunner(mode="simulated")
    run_result = runner.run_semi_real(scenes=scenes, frames_per_scene=frames_per_scene)
    pipeline_result = run_result["pr"]
    film = pipeline_result.film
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

    # Phase 3: Graph
    builder = NarrativeGraphBuilder()
    builder.build_from_pipeline(film=film, pipeline_result=pipeline_result, cpi_results=cpi_results)

    class _Stub:
        def __init__(self):
            import statistics
            self.film_cpi = 0.0
            self.per_shot_cpi: list[dict] = []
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
        pipeline_result=pipeline_result,
        cpi_results=_Stub().per_shot_cpi,
        shot_va_coords=va_per_shot,
        shot_motion_scores=motion_per_shot,
    )
    kg = builder.kg
    graph_query = NarrativeGraphQuery(kg)

    # Phase 4: Scoreboard
    shots = list(film.shots)
    scenes_list = list(film.scenes)

    dialogue_text_map = {
        "peaceful": ("narrator", "The morning light gently fills the quiet room."),
        "exciting": ("heroine", "We have to move NOW! There's no time to lose!"),
        "violent": ("antagonist", "You should have stayed out of this..."),
        "sad": ("protagonist", "I... I never thought it would end like this."),
        "happy": ("friend", "This is amazing! I'm so happy for you!"),
    }
    emotion_map = {
        "peaceful": "calm", "exciting": "happy", "violent": "angry",
        "sad": "sad", "happy": "happy",
    }

    dialogues: list[Dialogue] = []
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

    scene_funcs = {scene.scene_id: f"Scene {i+1}" for i, scene in enumerate(scenes_list)}
    scene_palettes = {scene.scene_id: ["#87CEEB", "#98D8C8", "#F7DC6F"] for scene in scenes_list}
    scene_audio_meta = {
        scene.scene_id: {"bgm_genre_style": "Ambient", "bpm": 120, "audio_event_detection": []}
        for scene in scenes_list
    }

    generator = ScoreboardGenerator(
        film=film, cpi_results=cpi_per_shot, dialogues=dialogues,
        shot_va_coords=va_per_shot, shot_motion_scores=motion_per_shot,
        shot_audio_energy=energy_per_shot, scene_functions=scene_funcs,
        scene_color_palettes=scene_palettes, scene_audio_meta=scene_audio_meta,
    )
    scoreboard = generator.generate_film_level()

    # Agent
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
        question="结合镜头语言、音画对位和叙事隐喻，分析这部电影的主题表达与风格特征？",
        mode="comprehensive",
    )

    return {
        "film": film, "shots": shots, "scenes": scenes_list,
        "cpi_results": cpi_results, "cpi_per_shot": cpi_per_shot,
        "va_per_shot": va_per_shot, "motion_per_shot": motion_per_shot,
        "kg": kg, "graph_query": graph_query,
        "scoreboard": scoreboard, "agent_report": agent_report,
    }


# ================================================================
# 页面 1: 首页
# ================================================================
if "首页" in page:
    st.title("多模态叙事分析实验平台")
    st.caption("Phase 1 · 数据底座  |  Phase 2 · CPI 对位  |  Phase 3 · 叙事图谱  |  Phase 4 · Multi-Agent 推理")

    st.markdown("---")

    # Feature cards
    features = [
        {"icon": "🎞️", "title": "镜头语言", "desc": "景别 · 运镜 · 灯光自动识别"},
        {"icon": "🔊", "title": "音画对位", "desc": "CPI 对位指数 · 情感张力计算"},
        {"icon": "🕸️", "title": "叙事图谱", "desc": "冲突区 · 情感弧线 · 节奏演变"},
        {"icon": "🤖", "title": "Multi-Agent", "desc": "镜头/音画/隐喻三专家协同"},
        {"icon": "🎼", "title": "Scoreboard", "desc": "符合 TABLE_2_v1 规范总谱"},
        {"icon": "🧠", "title": "RAG 推理", "desc": "检索增强生成叙事分析"},
    ]

    cols = st.columns(3)
    for i, f in enumerate(features):
        with cols[i % 3]:
            with st.container():
                st.markdown(f"**{f['icon']} {f['title']}**")
                st.caption(f['desc'])

    st.markdown("---")

    # Demo mode config
    st.subheader("🎬 演示分析")
    col_a, col_b, col_c = st.columns([2, 1, 1])

    with col_a:
        scene_presets = st.multiselect(
            "选择场景类型",
            ["peaceful", "exciting", "violent", "sad", "happy", "scary"],
            default=["peaceful", "exciting", "violent", "sad"],
        )
    with col_b:
        frames = st.slider("每场景帧数", min_value=3, max_value=10, value=5)
    with col_c:
        st.metric("预计耗时", f"{len(scene_presets) * 2}s")

    if st.button("🚀 开始分析", type="primary", use_container_width=True):
        with st.spinner("Phase 1/4: 数据准备..."):
            time.sleep(0.3)
        with st.spinner("Phase 2/4: CPI 计算..."):
            time.sleep(0.3)
        with st.spinner("Phase 3/4: 图谱构建..."):
            time.sleep(0.3)
        with st.spinner("Phase 4/4: Agent 推理..."):
            result = run_demo_analysis(scenes=scene_presets, frames_per_scene=frames)
            st.session_state.analysis_result = result

        st.success(f"✅ 分析完成 — {len(result['shots'])} 镜头 · {len(result['scenes'])} 场景 · {result['kg'].node_count} 图谱节点")
        st.balloons()

    # Upload
    st.markdown("---")
    st.subheader("📤 上传视频")
    video_file = st.file_uploader("支持 MP4 · MOV · AVI · MKV · WEBM", type=["mp4", "mov", "avi", "mkv", "webm"])
    if video_file:
        st.success(f"已选择: {video_file.name} ({len(video_file.getvalue())/1024/1024:.1f} MB)")
        if st.button("▶️ 开始处理", key="real_upload", type="primary", use_container_width=True):
            with st.spinner("正在保存视频..."):
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                    f.write(video_file.read())
                    temp_path = f.name

            progress = st.progress(0, text="Phase 1/4: 数据准备...")
            time.sleep(0.5)
            progress.progress(25, text="Phase 2/4: CPI 计算...")
            time.sleep(0.5)
            progress.progress(50, text="Phase 3/4: 图谱构建...")
            time.sleep(0.5)
            progress.progress(75, text="Phase 4/4: Agent 推理...")

            try:
                result = run_real_analysis(temp_path, frames_per_scene=5)
                st.session_state.analysis_result = result
                progress.progress(100, text="✅ 完成")
                st.success(f"✅ 真实视频分析完成 — {len(result['shots'])} 镜头 · {len(result['scenes'])} 场景 · {result['kg'].node_count} 图谱节点")
                st.balloons()
            except Exception as e:
                progress.progress(100, text="❌ 失败")
                st.error(f"分析失败: {e}")
                st.info("提示：可尝试演示模式，或确保 PySceneDetect/Whisper 等依赖已安装")

    # Test video shortcut
    test_video_path = r"C:\Users\zjunc\Desktop\vidio photo\微信视频2026-07-29_212949_191.mp4"
    if os.path.exists(test_video_path):
        st.markdown("---")
        st.caption(f"💡 测试视频已就绪: {os.path.basename(test_video_path)}")
        if st.button("🎬 使用测试视频", key="test_video", use_container_width=True):
            progress = st.progress(0, text="加载测试视频...")
            result = run_real_analysis(test_video_path, frames_per_scene=5)
            st.session_state.analysis_result = result
            progress.progress(100, text="✅ 完成")
            st.success(f"✅ 测试视频分析完成 — {len(result['shots'])} 镜头 · {len(result['scenes'])} 场景")
            st.balloons()

    # Current result
    if st.session_state.analysis_result:
        st.markdown("---")
        st.subheader("📂 当前会话")
        r = st.session_state.analysis_result
        m1, m2, m3 = st.columns(3)
        m1.metric("镜头", len(r["shots"]))
        m2.metric("场景", len(r["scenes"]))
        m3.metric("Agent", len(r["agent_report"].agent_reports))

        st.download_button(
            "📥 导出 Scoreboard",
            data=json.dumps(r["scoreboard"], ensure_ascii=False, indent=2, default=str),
            file_name="scoreboard.json",
            mime="application/json",
            use_container_width=True,
        )


# ================================================================
# 页面 2: CPI 对位指数
# ================================================================
elif "CPI" in page:
    if not st.session_state.analysis_result:
        st.warning("⚠️ 请先在首页运行分析")
    else:
        r = st.session_state.analysis_result
        st.title("CPI 对位指数分析")
        st.caption("Counterpoint Index — 衡量镜头语言与音轨之间对位关系的核心指标")

        st.markdown("---")

        cpi_scores = [float(c.cpi_result.get("CPI", 0)) for c in r["cpi_results"]]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("镜头总数", len(cpi_scores))
        col2.metric("平均 CPI", f"{sum(cpi_scores)/len(cpi_scores):.3f}")
        col3.metric("最高", f"{max(cpi_scores):.3f}")
        col4.metric("最低", f"{min(cpi_scores):.3f}")

        # Charts
        tab1, tab2, tab3 = st.tabs(["📊 分量雷达", "📈 逐镜头分布", "🔥 热力图"])

        with tab1:
            radar_data = []
            for sc in r["cpi_results"]:
                cpi = sc.cpi_result
                radar_data.append({
                    "shot_id": sc.shot_id,
                    "S_emo": float(cpi.get("S_emo", 0)),
                    "S_sem": float(cpi.get("S_sem", 0)),
                    "S_rhy": float(cpi.get("S_rhy", 0)),
                })
            df_radar = pd.DataFrame(radar_data)
            fig = go.Figure()
            for _, row in df_radar.iterrows():
                fig.add_trace(go.Scatterpolar(
                    r=[row["S_emo"], row["S_sem"], row["S_rhy"], row["S_emo"]],
                    theta=["S_emo", "S_sem", "S_rhy", "S_emo"],
                    fill="toself", name=row["shot_id"], opacity=0.6,
                ))
            fig.update_layout(
                height=450,
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                showlegend=True,
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            df_bar = pd.DataFrame([{
                "shot_id": sc.shot_id,
                "CPI": float(sc.cpi_result.get("CPI", 0)),
                "S_emo": float(sc.cpi_result.get("S_emo", 0)),
                "S_sem": float(sc.cpi_result.get("S_sem", 0)),
                "S_rhy": float(sc.cpi_result.get("S_rhy", 0)),
                "relation": sc.cpi_result.get("relation", "unknown"),
            } for sc in r["cpi_results"]])
            fig = px.bar(
                df_bar, x="shot_id", y=["CPI", "S_emo", "S_sem", "S_rhy"],
                barmode="group", title="CPI 逐镜头分量",
                color_discrete_map={"CPI": "#6c5ce7", "S_emo": "#00b894", "S_sem": "#fdcb6e", "S_rhy": "#fd79a8"},
            )
            fig.update_layout(height=400, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)

            # Relation pie
            rels = df_bar["relation"].value_counts()
            fig_pie = px.pie(values=rels.values, names=rels.index, hole=0.4, title="音画关系分布")
            fig_pie.update_layout(height=350)
            st.plotly_chart(fig_pie, use_container_width=True)

        with tab3:
            if len(df_radar) >= 2:
                heat = df_radar.set_index("shot_id")[["S_emo", "S_sem", "S_rhy"]].T
                fig = px.imshow(
                    heat, text_auto=True, aspect="auto",
                    color_continuous_scale=["#2d3436", "#6c5ce7", "#00b894"],
                )
                fig.update_layout(height=350, title="CPI 分量热力图")
                st.plotly_chart(fig, use_container_width=True)

        # Data table
        with st.expander("📋 详细数据表"):
            st.dataframe(
                df_bar.style.background_gradient(subset=["CPI"], cmap="RdYlGn", vmin=0, vmax=1),
                use_container_width=True,
                hide_index=True,
            )


# ================================================================
# 页面 3: 叙事图谱
# ================================================================
elif "图谱" in page:
    if not st.session_state.analysis_result:
        st.warning("⚠️ 请先在首页运行分析")
    else:
        r = st.session_state.analysis_result
        st.title("动态叙事图谱")
        st.caption("基于镜头/场景/人物/对话构建的多模态叙事知识图谱")

        st.markdown("---")

        kg = r["kg"]
        col1, col2, col3 = st.columns(3)
        col1.metric("节点", kg.node_count)
        col2.metric("关系", kg.edge_count)
        col3.metric("类型", len(set(
            n.node_type for n in kg.query()
        )) if kg.node_count > 0 else 0)

        # Graph visualization
        try:
            from pyvis.network import Network
            st.markdown("---")
            st.subheader("🖼️ 图谱可视化")

            net = Network(height="550px", width="100%", bgcolor="#1c1c25", font_color="#e8e8ed", notebook=True)

            color_map = {
                "film": "#fdcb6e", "shot": "#00b894", "scene": "#74b9ff",
                "character": "#fd79a8", "dialogue": "#a29bfe",
                "counterpoint_result": "#e17055",
            }
            for node in kg.query():
                nt = node.node_type
                net.add_node(
                    str(node.id),
                    label=str(node.label)[:25],
                    color=color_map.get(nt, "#636e72"),
                    title=str(node)[:120],
                    font={"color": "#e8e8ed", "size": 11},
                    shape="dot",
                    size=20,
                )
            for edge in kg.edges():
                net.add_edge(
                    edge.source, edge.target,
                    label=edge.edge_type[:12],
                    font={"size": 9, "color": "#9898a8"},
                    color="#2a2a38",
                )
            st.components.v1.html(net.generate_html(), height=550)
        except Exception:
            st.info("💡 图谱可视化需要 pyvis：pip install pyvis")

        # Queries
        st.markdown("---")
        st.subheader("🔍 图谱分析")
        gq = r["graph_query"]

        tab1, tab2, tab3, tab4 = st.tabs(["⚡ 冲突区", "💖 情感轨迹", "🎵 节奏演变", "📈 叙事弧线"])

        with tab1:
            zones = gq.find_conflict_zones(cpi_threshold=0.3, min_shots_in_zone=1)
            if zones:
                for z in zones:
                    with st.container():
                        st.markdown(f"**{z.get('zone_id')}** — {z.get('shot_count',0)} 镜头 · CPI {z.get('cpi_mean',0):.3f}")
                        st.caption(f"镜头: {', '.join(z.get('shot_ids',[])[:5])}")
            else:
                st.info("未检测到显著冲突区")

        with tab2:
            traj = gq.find_emotional_trajectory()
            if traj:
                df_t = pd.DataFrame(traj)
                fig = go.Figure()
                if "visual_va" in df_t.columns:
                    vas = df_t["visual_va"].tolist()
                    fig.add_trace(go.Scatter(y=[v[0] for v in vas], name="视觉 Valence", line=dict(color="#6c5ce7")))
                    fig.add_trace(go.Scatter(y=[v[1] for v in vas], name="视觉 Arousal", line=dict(color="#fd79a8")))
                fig.update_layout(height=350, title="情感维度轨迹")
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(df_t, use_container_width=True, hide_index=True)

        with tab3:
            rhythm = gq.find_rhythm_evolution()
            if rhythm:
                st.dataframe(pd.DataFrame(rhythm), use_container_width=True, hide_index=True)

        with tab4:
            arc = gq.find_narrative_arc()
            if arc:
                df_a = pd.DataFrame(arc)
                st.dataframe(df_a, use_container_width=True, hide_index=True)
                if "intensity_score" in df_a.columns:
                    fig = px.line(df_a, x=df_a.index, y="intensity_score", markers=True, title="叙事强度曲线")
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)


# ================================================================
# 页面 4: Scoreboard
# ================================================================
elif "Scoreboard" in page:
    if not st.session_state.analysis_result:
        st.warning("⚠️ 请先在首页运行分析")
    else:
        r = st.session_state.analysis_result
        sb = r["scoreboard"]
        st.title("Cinematic Scoreboard")
        st.caption("TABLE_2_v1 — 符合电影配乐与导演分析标准的多模态总谱")

        st.markdown("---")

        # Film metrics
        fm = sb.get("overall_film_metrics", {})
        cols = st.columns(5)
        cols[0].metric("ASL", f"{fm.get('asl_seconds','?')}s")
        cols[1].metric("CPI μ", f"{fm.get('cpi_global_mean',0):.3f}")
        cols[2].metric("CPI σ", f"{fm.get('cpi_global_std',0):.3f}")
        cols[3].metric("CPI max", f"{fm.get('cpi_global_max',0):.3f}")
        cols[4].metric("CPI min", f"{fm.get('cpi_global_min',0):.3f}")

        # Relation dist
        rel_dist = fm.get("relation_distribution", {})
        if rel_dist:
            st.markdown("---")
            df_rel = pd.DataFrame([
                {"关系": k, "数量": v.get("count", v) if isinstance(v, dict) else v,
                 "比例": f"{(v.get('ratio', 0) if isinstance(v, dict) else 0)*100:.1f}%"}
                for k, v in rel_dist.items()
            ])
            fig = px.bar(df_rel, x="关系", y="数量", color="数量",
                        color_continuous_scale=["#6c5ce7", "#00b894"])
            fig.update_layout(height=300, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        # Scene breakdown
        st.markdown("---")
        st.subheader("🎞️ 场景总谱")
        scene_sbs = sb.get("scene_scoreboards", [])

        for i, scene_sb in enumerate(scene_sbs):
            sid = scene_sb.get("scene_metadata", {}).get("scene_id", f"S_{i}")
            sm = scene_sb.get("overall_scene_metrics", {})
            tracks = scene_sb.get("timeline_tracks", [])

            with st.expander(f"📽️ {sid} — CPI {sm.get('scene_cpi_score',0):.3f} · {len(tracks)} 镜头", expanded=(i == 0)):
                m1, m2, m3 = st.columns(3)
                m1.metric("场景 CPI", f"{sm.get('scene_cpi_score',0):.3f}")
                m2.metric("镜头数", len(tracks))
                m3.metric("节拍数", sm.get('beat_count', 0))

                for j, track in enumerate(tracks):
                    cpi_s = track.get("cross_modal_counterpoint", {}).get("cpi_score", 0)
                    vt = track.get("visual_track", {})
                    shot_type = vt.get("cinematography", {}).get("shot_type", "?")
                    cm_type = track.get("cross_modal_counterpoint", {}).get("interaction_type", "?")
                    interp = track.get("cross_modal_counterpoint", {}).get("narrative_interpretation", "")
                    color_dot = "🟢" if cpi_s < 0.3 else ("🟡" if cpi_s < 0.65 else "🔴")

                    with st.container():
                        c1, c2 = st.columns([1, 4])
                        with c1:
                            st.markdown(f"**{color_dot} {track.get('shot_id', f'S{j+1}')}**")
                            st.caption(f"CPI {cpi_s:.3f}")
                        with c2:
                            st.markdown(f"🎬 {shot_type} · 🔊 {cm_type}")
                            if interp:
                                st.markdown(f"*💭 {interp[:120]}*")

                audio_feat = scene_sb.get("audio_analysis", {})
                if audio_feat:
                    st.markdown("---")
                    a1, a2 = st.columns(2)
                    vf = audio_feat.get("vocals_features", {})
                    if vf:
                        emo = vf.get("emotion_from_acoustic", {})
                        a1.markdown(f"🎙️ **人声情感**: {emo.get('label','N/A')}")
                    af = audio_feat.get("instrumental_features", {})
                    if af:
                        a_scene = af.get("audio_scene", {})
                        a2.markdown(f"🎵 **音频场景**: {a_scene.get('top1','N/A')}")

        # JSON viewer
        st.markdown("---")
        with st.expander("📄 JSON 原文"):
            st.json(sb, expanded=False)

        st.download_button(
            "📥 下载 Scoreboard JSON",
            data=json.dumps(sb, ensure_ascii=False, indent=2, default=str),
            file_name="cinematic_scoreboard.json",
            mime="application/json",
            use_container_width=True,
        )


# ================================================================
# 页面 5: Agent 报告
# ================================================================
elif "Agent" in page:
    if not st.session_state.analysis_result:
        st.warning("⚠️ 请先在首页运行分析")
    else:
        r = st.session_state.analysis_result
        report = r["agent_report"]
        st.title("Multi-Agent 分析报告")
        st.caption("镜头语言 Agent · 音画关系 Agent · 戏剧隐喻 Agent — 三专家协同推理")

        st.markdown("---")

        col1, col2, col3 = st.columns(3)
        col1.metric("专家 Agent", len(report.agent_reports))
        col2.metric("交叉引用", len(report.cross_references))
        col3.metric("图谱洞察", len(report.graph_insights))

        # Agent cards
        st.markdown("---")
        st.subheader("🧑‍🤝‍🧑 Agent 详情")

        agent_colors = {"cinematography": "#6c5ce7", "audio_visual": "#00b894", "dramatic_metaphor": "#fd79a8"}
        for agent_data in report.agent_reports:
            agent_name = agent_data.agent_role
            color = agent_colors.get(agent_name, "#74b9ff")
            with st.expander(f"🤖 {agent_data.agent_name} ({agent_name})", expanded=(agent_name == "cinematography")):
                kf = agent_data.findings[:5] if agent_data.findings else []
                if kf:
                    st.markdown("**🔑 关键发现**")
                    for f in kf:
                        if isinstance(f, dict):
                            st.markdown(f"• {f.get('summary', f)}")
                        else:
                            st.markdown(f"• {f}")

                analysis = agent_data.summary
                if analysis:
                    st.markdown("**📝 分析详情**")
                    st.markdown(analysis[:600])

                anchors = agent_data.sub_reports.get("visual_anchors", [])
                if anchors:
                    st.markdown("**🎯 视觉锚点**")
                    for a in anchors[:3]:
                        st.markdown(f"• {a}")

        # Cross refs
        st.markdown("---")
        st.subheader("🔗 交叉引用")
        if report.cross_references:
            for i, ref in enumerate(report.cross_references):
                if isinstance(ref, dict):
                    st.markdown(f"{i+1}. {ref.get('type', '引用')}: {ref.get('content', str(ref)[:100])}")
                else:
                    st.markdown(f"{i+1}. {ref}")
        else:
            st.info("暂无交叉引用")

        # Graph insights
        st.markdown("---")
        st.subheader("🕸️ 图谱洞察")
        gi = report.graph_insights

        if gi.get("conflict_zones"):
            with st.expander("⚡ 冲突区"):
                for z in gi["conflict_zones"][:5]:
                    st.json(z)

        if gi.get("narrative_arc"):
            with st.expander("📈 叙事弧线"):
                for a in gi["narrative_arc"][:5]:
                    st.json(a)

        # Synthesis
        st.markdown("---")
        synthesis = report.final_summary if hasattr(report, 'final_summary') else ""
        if synthesis:
            st.markdown("**🎯 综合结论**")
            st.markdown(synthesis)
        else:
            st.info("综合结论将在 MLLM 模式下生成")

        st.download_button(
            "📥 下载 Agent 报告",
            data=json.dumps(report.to_dict(), ensure_ascii=False, indent=2, default=str),
            file_name="agent_report.json",
            mime="application/json",
            use_container_width=True,
        )
