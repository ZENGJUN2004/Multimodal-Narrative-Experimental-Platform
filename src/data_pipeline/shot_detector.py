"""
镜头边界检测器 (ShotDetector, I-005 Module)
==========================================
对应本体术语：
  - I-005 Module  : 平台内部功能单元
  - D-002 Shot    : 检测结果产出镜头对象

职责：
  从抽帧序列中检测镜头切换边界，将连续帧划分为镜头。
  每个镜头是一段连续的画面（摄影机开机到关机）。

检测算法（基于 HSV 颜色直方图差异）：
  1. 计算每帧的 HSV 颜色直方图
  2. 相邻帧用直方图相关性 / 卡方距离衡量差异
  3. 差异超过阈值的帧视为镜头边界
  4. 合并过短片段（< min_shot_frames）避免噪声

用法：
    detector = ShotDetector()
    boundaries = detector.detect(frames, timestamps, threshold=0.5)
    shots = detector.to_shots(boundaries, timestamps)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional

from src.infrastructure.plugin import Module

import numpy as np
from PIL import Image

try:
    import cv2
    _CV2_OK = True
except Exception:
    _CV2_OK = False


@dataclass
class ShotBoundary:
    """镜头边界检测结果"""
    boundaries: list[int] = field(default_factory=list)
    # boundaries[i] = 第 i 个镜头的起始帧索引（在传入 frames 列表中的下标）
    # 最后一个镜头延伸到 frames 末尾
    threshold: float = 0.5
    diffs: list[float] = field(default_factory=list)
    # 帧间差异分数序列（长度 = len(frames) - 1）

    @property
    def shot_count(self) -> int:
        """检测到的镜头数"""
        return max(0, len(self.boundaries))

    def to_dict(self) -> dict:
        return {
            "boundaries": list(self.boundaries),
            "threshold": self.threshold,
            "shot_count": self.shot_count,
            "diffs": list(self.diffs),
        }


class ShotDetector(Module):
    """
    镜头边界检测模块 (I-005)

    采用 HSV 颜色直方图差异法：
      - 对每帧计算 H-S 二维直方图并归一化
      - 相邻帧用 1 - 相关系数 度量差异
      - 差异 > threshold 判定为镜头切换

    run(input_data) 接口：
        input_data = {
            "frames": list[PIL.Image],
            "timestamps": list[float],
            "threshold": float (可选, 默认 0.5),
            "min_shot_duration": float (可选, 秒, 默认 1.0),
        }
        返回: {"shots": list[ShotInfo], "boundary": ShotBoundary}
    """

    ONTOLOGY_ID = "I-005"

    def __init__(
        self,
        module_id: str = "shot_detector",
        name: str = "镜头边界检测器",
        default_threshold: float = 0.5,
        min_shot_duration: float = 1.0,
    ):
        super().__init__(module_id=module_id, name=name)
        self.default_threshold = default_threshold
        self.min_shot_duration = min_shot_duration

    # ---------- 公共 API ----------

    def detect(
        self,
        frames: list[Image.Image],
        timestamps: Optional[list[float]] = None,
        threshold: Optional[float] = None,
        min_shot_duration: Optional[float] = None,
    ) -> ShotBoundary:
        """
        检测镜头边界

        Args:
            frames: PIL 帧列表
            timestamps: 每帧时间码；None 时按索引 0,1,2...
            threshold: 差异阈值，None 用默认值
            min_shot_duration: 最短镜头时长（秒），None 用默认值

        Returns:
            ShotBoundary
        """
        if len(frames) < 2:
            return ShotBoundary(boundaries=[0] if frames else [], threshold=0.0)

        threshold = threshold if threshold is not None else self.default_threshold
        min_dur = min_shot_duration if min_shot_duration is not None else self.min_shot_duration

        # 计算每帧直方图
        histograms = [self._compute_histogram(f) for f in frames]
        # 计算相邻帧差异
        diffs = [
            self._hist_diff(histograms[i], histograms[i + 1])
            for i in range(len(histograms) - 1)
        ]

        # 找边界：diff > threshold 的位置
        raw_boundaries = [0]
        for i, d in enumerate(diffs):
            if d > threshold:
                raw_boundaries.append(i + 1)

        # 合并过短片段
        if timestamps is None:
            timestamps = list(range(len(frames)))
        merged = self._merge_short_shots(
            raw_boundaries, timestamps, min_dur, len(frames)
        )
        return ShotBoundary(
            boundaries=merged, threshold=threshold, diffs=diffs,
        )

    def to_shots(
        self,
        boundary: ShotBoundary,
        timestamps: list[float],
        frame_count: Optional[int] = None,
    ) -> list[dict]:
        """
        将边界转为镜头信息列表

        Returns:
            list[dict]: 每个 dict 含 shot_index, start_time, end_time,
                        start_frame, end_frame, frame_count
        """
        n = frame_count if frame_count is not None else len(timestamps)
        shots: list[dict] = []
        for i, start_idx in enumerate(boundary.boundaries):
            end_idx = (boundary.boundaries[i + 1]
                       if i + 1 < len(boundary.boundaries) else n)
            start_time = timestamps[start_idx] if start_idx < len(timestamps) else 0.0
            end_time = timestamps[min(end_idx - 1, len(timestamps) - 1)] if end_idx > 0 else 0.0
            # end_time 取该镜头最后一帧时间，若无下一边界则用最后一帧
            if i + 1 < len(boundary.boundaries):
                # 用下一镜头首帧时间作为本镜头结束
                next_start = boundary.boundaries[i + 1]
                end_time = timestamps[next_start] if next_start < len(timestamps) else end_time
            shots.append({
                "shot_index": i,
                "start_time": float(start_time),
                "end_time": float(end_time),
                "start_frame": int(start_idx),
                "end_frame": int(end_idx),
                "frame_count": int(end_idx - start_idx),
            })
        return shots

    # ---------- run 接口 ----------

    def run(self, input_data: Any = None) -> Any:
        if input_data is None:
            return None
        frames = input_data.get("frames", [])
        timestamps = input_data.get("timestamps")
        threshold = input_data.get("threshold", self.default_threshold)
        min_dur = input_data.get("min_shot_duration", self.min_shot_duration)
        boundary = self.detect(
            frames, timestamps=timestamps,
            threshold=threshold, min_shot_duration=min_dur,
        )
        shots = self.to_shots(boundary, timestamps or list(range(len(frames))))
        return {"shots": shots, "boundary": boundary}

    # ---------- 内部：直方图计算与差异 ----------

    @staticmethod
    def _compute_histogram(frame: Image.Image, bins: tuple = (50, 60)) -> np.ndarray:
        """计算 HSV 颜色直方图（H-S 二维）"""
        if _CV2_OK:
            arr = np.array(frame.convert("RGB"))
            hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, list(bins), [0, 180, 0, 256])
        else:
            # 纯 numpy 回退：用 RGB 直方图近似
            arr = np.array(frame.convert("RGB"))
            hist = np.zeros((bins[0], bins[1]), dtype=np.float32)
            r = (arr[..., 0] // (256 // bins[0])).clip(0, bins[0] - 1)
            g = (arr[..., 1] // (256 // bins[1])).clip(0, bins[1] - 1)
            np.add.at(hist, (r, g), 1)
        cv2_norm = hist / (hist.sum() + 1e-8) if _CV2_OK else hist / (hist.sum() + 1e-8)
        return cv2_norm.flatten()

    @staticmethod
    def _hist_diff(h1: np.ndarray, h2: np.ndarray) -> float:
        """两直方图差异：1 - 相关系数"""
        if _CV2_OK:
            # cv2.HISTCMP_CORREL 返回 [-1, 1]，1 表示完全相同
            corr = cv2.compareHist(
                h1.reshape(-1, 1).astype(np.float32),
                h2.reshape(-1, 1).astype(np.float32),
                cv2.HISTCMP_CORREL,
            )
            return float(max(0.0, 1.0 - corr))
        # numpy 回退：用余弦距离
        n1 = np.linalg.norm(h1) + 1e-8
        n2 = np.linalg.norm(h2) + 1e-8
        cos_sim = float(np.dot(h1, h2) / (n1 * n2))
        return float(max(0.0, 1.0 - cos_sim))

    @staticmethod
    def _merge_short_shots(
        boundaries: list[int],
        timestamps: list[float],
        min_duration: float,
        total_frames: int,
    ) -> list[int]:
        """合并时长小于 min_duration 的镜头到相邻镜头"""
        if not boundaries or min_duration <= 0:
            return boundaries
        merged = [boundaries[0]]
        for idx in boundaries[1:]:
            prev_start = merged[-1]
            start_time = timestamps[prev_start] if prev_start < len(timestamps) else 0.0
            cur_time = timestamps[idx] if idx < len(timestamps) else start_time
            if cur_time - start_time < min_duration:
                # 太短，跳过本边界（合并到前一个镜头）
                continue
            merged.append(idx)
        return merged
