"""
Multi-Agent 叙事分析系统
========================
Phase 4 增强：基于多智能体架构的专业叙事分析。

智能体列表：
  - CinematographyAgent    : 镜头语言分析（景别/运镜/节奏/剪辑）
  - AudioVisualAgent       : 音画关系分析（对位/互补/同步/反讽）
  - DramaticMetaphorAgent  : 戏剧隐喻分析（主题/象征/叙事弧线/文化编码）
  - MultiAgentOrchestrator : 多智能体编排器（协调各 Agent 产出综合报告）

对应框架规划：Phase 4 Multi-Agent 叙事学解释系统
"""

from .narrative_agent import NarrativeAgent, AgentReport
from .cinematography_agent import CinematographyAgent
from .audio_visual_agent import AudioVisualAgent
from .dramatic_metaphor_agent import DramaticMetaphorAgent
from .orchestrator import MultiAgentOrchestrator, OrchestratorReport
from .mllm_adapter import (
    MLLMConfig,
    MLLMAnalysisResult,
    MLLMClient,
    select_critical_frames,
    build_cinematic_prompt,
    encode_frame,
)

__all__ = [
    "NarrativeAgent", "AgentReport",
    "CinematographyAgent", "AudioVisualAgent", "DramaticMetaphorAgent",
    "MultiAgentOrchestrator", "OrchestratorReport",
    # MLLM 适配器
    "MLLMConfig", "MLLMAnalysisResult", "MLLMClient",
    "select_critical_frames", "build_cinematic_prompt", "encode_frame",
]
