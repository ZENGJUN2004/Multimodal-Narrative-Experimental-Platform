"""
Knowledge Production Lifecycle (KPL) — 知识生产生命周期 (G-004)
================================================
原创术语：描述电影研究成果从数据采集到学术传播的完整生命周期。

七个阶段：
  1. DATA_ACQUISITION      — 数据获取
  2. INFORMATION_EXTRACTION — 信息抽取
  3. KNOWLEDGE_MODELING     — 知识建模
  4. THEORY_REASONING       — 理论推理
  5. RESULT_GENERATION      — 成果生成
  6. OPEN_SHARING           — 开放共享
  7. KNOWLEDGE_FEEDBACK     — 知识反馈

强调 Lifecycle（持续循环）而非 Pipeline（一次性流水线），
支持 Reuse 和 Knowledge Growth。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional
import uuid


class KPLStage(Enum):
    """KPL 七阶段"""
    DATA_ACQUISITION = "data_acquisition"
    INFORMATION_EXTRACTION = "information_extraction"
    KNOWLEDGE_MODELING = "knowledge_modeling"
    THEORY_REASONING = "theory_reasoning"
    RESULT_GENERATION = "result_generation"
    OPEN_SHARING = "open_sharing"
    KNOWLEDGE_FEEDBACK = "knowledge_feedback"

    @property
    def zh_name(self) -> str:
        names = {
            KPLStage.DATA_ACQUISITION: "数据获取",
            KPLStage.INFORMATION_EXTRACTION: "信息抽取",
            KPLStage.KNOWLEDGE_MODELING: "知识建模",
            KPLStage.THEORY_REASONING: "理论推理",
            KPLStage.RESULT_GENERATION: "成果生成",
            KPLStage.OPEN_SHARING: "开放共享",
            KPLStage.KNOWLEDGE_FEEDBACK: "知识反馈",
        }
        return names[self]

    def next(self) -> Optional[KPLStage]:
        """获取下一阶段"""
        stages = list(KPLStage)
        idx = stages.index(self)
        if idx < len(stages) - 1:
            return stages[idx + 1]
        return None  # 最后一个阶段没有下一阶段

    def prev(self) -> Optional[KPLStage]:
        """获取上一阶段"""
        stages = list(KPLStage)
        idx = stages.index(self)
        if idx > 0:
            return stages[idx - 1]
        return None


@dataclass
class StageRecord:
    """阶段执行记录"""
    stage: KPLStage
    started_at: str
    completed_at: Optional[str] = None
    status: str = "pending"           # "pending" | "running" | "completed" | "failed"
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)  # 产出的NKO ID列表
    notes: str = ""


class KnowledgeProductionLifecycle:
    """
    知识生产生命周期管理器 (KPL) — G-004

    管理 NKO 从数据到知识的完整生命周期，
    支持阶段追踪、回溯和循环迭代。
    """

    ONTOLOGY_ID = "G-004"

    def __init__(self, lifecycle_id: Optional[str] = None):
        self.lifecycle_id: str = lifecycle_id or f"KPL-{uuid.uuid4().hex[:12]}"
        self.records: dict[KPLStage, StageRecord] = {}
        self.current_stage: Optional[KPLStage] = None
        self.completed_cycles: int = 0
        self._callbacks: dict[KPLStage, Callable] = {}

        # 初始化所有阶段记录
        for stage in KPLStage:
            self.records[stage] = StageRecord(
                stage=stage,
                started_at="",
                status="pending",
            )

    def register_callback(self, stage: KPLStage, callback: Callable) -> None:
        """注册阶段回调函数"""
        self._callbacks[stage] = callback

    def start_stage(self, stage: KPLStage, inputs: dict[str, Any] = None) -> None:
        """开始某个阶段"""
        record = self.records[stage]
        record.started_at = datetime.now().isoformat()
        record.status = "running"
        record.inputs = inputs or {}
        self.current_stage = stage

    def complete_stage(
        self, stage: KPLStage,
        outputs: dict[str, Any] = None,
        artifacts: list[str] = None,
    ) -> None:
        """完成某个阶段"""
        record = self.records[stage]
        record.completed_at = datetime.now().isoformat()
        record.status = "completed"
        record.outputs = outputs or {}
        record.artifacts = artifacts or []

        # 自动进入下一阶段
        if stage.next() and self.current_stage == stage:
            self.current_stage = stage.next()

        # 如果是最后一个阶段完成，增加循环计数
        if stage == KPLStage.KNOWLEDGE_FEEDBACK:
            self.completed_cycles += 1
            self.current_stage = None

    def fail_stage(self, stage: KPLStage, notes: str = "") -> None:
        """标记阶段失败"""
        record = self.records[stage]
        record.status = "failed"
        record.notes = notes

    def get_progress(self) -> dict:
        """获取整体进度"""
        total = len(KPLStage)
        completed = sum(
            1 for r in self.records.values() if r.status == "completed"
        )
        running = sum(
            1 for r in self.records.values() if r.status == "running"
        )
        return {
            "lifecycle_id": self.lifecycle_id,
            "current_stage": self.current_stage.value if self.current_stage else None,
            "current_stage_name": self.current_stage.zh_name if self.current_stage else None,
            "total_stages": total,
            "completed_stages": completed,
            "running_stages": running,
            "progress_pct": round(completed / total * 100, 1),
            "completed_cycles": self.completed_cycles,
            "stage_details": {
                stage.value: {
                    "name": stage.zh_name,
                    "status": self.records[stage].status,
                    "started_at": self.records[stage].started_at,
                    "completed_at": self.records[stage].completed_at,
                    "artifacts": self.records[stage].artifacts,
                }
                for stage in KPLStage
            },
        }

    def run_stage(self, stage: KPLStage, inputs: dict[str, Any] = None) -> dict[str, Any]:
        """
        执行某个阶段（含回调）

        如果注册了回调函数，会自动调用。
        """
        self.start_stage(stage, inputs)

        callback = self._callbacks.get(stage)
        if callback:
            try:
                outputs = callback(inputs or {}) or {}
                self.complete_stage(stage, outputs=outputs)
                return outputs
            except Exception as e:
                self.fail_stage(stage, str(e))
                raise
        else:
            # 无回调，仅记录
            self.complete_stage(stage, outputs={})
            return {}

    def run_full_cycle(self, initial_inputs: dict[str, Any] = None) -> dict[str, Any]:
        """
        执行完整的 KPL 循环（七个阶段）

        返回各阶段的输出汇总。
        """
        all_outputs = {}
        current_inputs = initial_inputs or {}

        for stage in KPLStage:
            outputs = self.run_stage(stage, current_inputs)
            all_outputs[stage.value] = outputs
            # 上一阶段的输出作为下一阶段的输入
            current_inputs = {**current_inputs, **outputs}

        return all_outputs

    def reset(self) -> None:
        """重置生命周期（保留循环计数）"""
        for stage in KPLStage:
            self.records[stage] = StageRecord(
                stage=stage, started_at="", status="pending"
            )
        self.current_stage = None

    def to_dict(self) -> dict:
        """序列化"""
        return {
            "lifecycle_id": self.lifecycle_id,
            "ontology_id": self.ONTOLOGY_ID,
            "current_stage": self.current_stage.value if self.current_stage else None,
            "completed_cycles": self.completed_cycles,
            "progress": self.get_progress(),
        }
