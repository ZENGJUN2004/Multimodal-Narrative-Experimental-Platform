"""
Phase 4 — 叙事推理与问答 (Narrative Reasoning & QA)
====================================================
对应本体术语：
  - A-006 RAG      : 检索增强生成
  - A-008 Reasoning: 推理引擎
  - G-010 Narrative Computing : 叙事计算

模块结构：
  narrative_qa.py   — 叙事问答系统（图谱 + RAG 融合问答）
  inference_engine.py — 叙事推理引擎（多跳推理、因果链、模式推理）
"""

from .narrative_qa import NarrativeQA, QAAnswer
from .inference_engine import NarrativeInferenceEngine, InferenceResult

__all__ = [
    "NarrativeQA",
    "QAAnswer",
    "NarrativeInferenceEngine",
    "InferenceResult",
]
