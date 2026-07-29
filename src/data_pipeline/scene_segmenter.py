"""
场景分割器 (SceneSegmenter, I-005 Module)
========================================
对应本体术语：
  - I-005 Module  : 平台内部功能单元
  - D-003 Scene   : 由一组连续镜头构成、发生在同一时空的叙事单元

职责：
  将镜头序列聚类为场景。场景 = 时空连续且视觉相似的一组镜头。

分割策略（相邻镜头视觉相似度断点法）：
  1. 为每个镜头取代表帧（中间帧）
  2. 计算相邻镜头代表帧的视觉相似度（HSV 直方图相关性）
  3. 相似度 < similarity_threshold 时开启新场景
  4. 合并过短场景（镜头数 < min_shots_per_scene）

与 ShotDetector 的区别：
  - ShotDetector 检测帧间突变（镜头切换）
  - SceneSegmenter 检测镜头间缓变（场景转换）
  - 场景粒度大于镜头

用法：
    seg = SceneSegmenter()
    scenes = seg.segment(shots, representative_frames, threshold=0.3)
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
class SceneInfo:
    """场景信息"""
    scene_index: int
    shot_indices: list[int] = field(default_factory=list)
    start_time: float = 0.0
    end_time: float = 0.0
    location_hint: str = ""        # 场景地点提示（基于颜色简单推断）

    @property
    def shot_count(self) -> int:
        return len(self.shot_indices)

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    def to_dict(self) -> dict:
        return {
            "scene_index": self.scene_index,
            "shot_indices": list(self.shot_indices),
            "start_time": self.start_time,
            "end_time": self.end_time,
            "shot_count": self.shot_count,
            "duration": self.duration,
            "location_hint": self.location_hint,
        }


class SceneSegmenter(Module):
    """
    场景分割模块 (I-005)

    run(input_data) 接口：
        input_data = {
            "shots": list[dict],              # ShotDetector.to_shots() 的输出
            "frames": list[PIL.Image],        # 全部抽帧（用于取代表帧）
            "similarity_threshold": float,    # 相似度阈值，越低越容易开新场景
            "min_shots_per_scene": int,       # 每场景最少镜头数
        }
        返回: {"scenes": list[SceneInfo]}
    """

    ONTOLOGY_ID = "I-005"

    def __init__(
        self,
        module_id: str = "scene_segmenter",
        name: str = "场景分割器",
        default_threshold: float = 0.3,
        min_shots_per_scene: int = 1,
    ):
        super().__init__(module_id=module_id, name=name)
        self.default_threshold = default_threshold
        self.min_shots_per_scene = min_shots_per_scene

    # ---------- 公共 API ----------

    def segment(
        self,
        shots: list[dict],
        frames: list[Image.Image],
        similarity_threshold: Optional[float] = None,
        min_shots_per_scene: Optional[int] = None,
    ) -> list[SceneInfo]:
        """
        将镜头聚类为场景

        Args:
            shots: ShotDetector.to_shots() 输出的镜头信息列表
            frames: 全部抽帧（代表帧从中按 start_frame/end_frame 选取）
            similarity_threshold: 相邻镜头相似度低于此值则开新场景
            min_shots_per_scene: 每场景最少镜头数，少于则合并到上一场景

        Returns:
            list[SceneInfo]
        """
        if not shots:
            return []

        threshold = (similarity_threshold if similarity_threshold is not None
                     else self.default_threshold)
        min_shots = (min_shots_per_scene if min_shots_per_scene is not None
                     else self.min_shots_per_scene)

        # 取每个镜头的代表帧（中间帧）
        repr_frames = [self._representative_frame(shot, frames) for shot in shots]
        repr_hists = [self._compute_histogram(f) if f is not None else None
                      for f in repr_frames]

        # 相邻镜头相似度
        raw_scenes = [[0]]  # 第一个场景含第一个镜头
        for i in range(1, len(shots)):
            prev_hist = repr_hists[i - 1]
            cur_hist = repr_hists[i]
            if prev_hist is None or cur_hist is None:
                # 无法比较，归入当前场景
                raw_scenes[-1].append(i)
                continue
            sim = self._hist_similarity(prev_hist, cur_hist)
            if sim < threshold:
                # 相似度低，开新场景
                raw_scenes.append([i])
            else:
                raw_scenes[-1].append(i)

        # 合并过短场景
        merged = self._merge_short_scenes(raw_scenes, min_shots)

        # 构建 SceneInfo
        scenes: list[SceneInfo] = []
        for s_idx, shot_indices in enumerate(merged):
            if not shot_indices:
                continue
            first_shot = shots[shot_indices[0]]
            last_shot = shots[shot_indices[-1]]
            repr_frame = repr_frames[shot_indices[0]]
            location = self._infer_location_hint(repr_frame) if repr_frame else ""
            scenes.append(SceneInfo(
                scene_index=s_idx,
                shot_indices=shot_indices,
                start_time=float(first_shot.get("start_time", 0.0)),
                end_time=float(last_shot.get("end_time", 0.0)),
                location_hint=location,
            ))
        return scenes

    # ---------- run 接口 ----------

    def run(self, input_data: Any = None) -> Any:
        if input_data is None:
            return None
        shots = input_data.get("shots", [])
        frames = input_data.get("frames", [])
        threshold = input_data.get("similarity_threshold", self.default_threshold)
        min_shots = input_data.get("min_shots_per_scene", self.min_shots_per_scene)
        scenes = self.segment(
            shots, frames,
            similarity_threshold=threshold,
            min_shots_per_scene=min_shots,
        )
        return {"scenes": scenes}

    # ---------- 内部方法 ----------

    @staticmethod
    def _representative_frame(shot: dict, frames: list[Image.Image]) -> Optional[Image.Image]:
        """取镜头的中间帧作为代表帧"""
        start = shot.get("start_frame", 0)
        end = shot.get("end_frame", start + 1)
        mid = (start + end) // 2
        if 0 <= mid < len(frames):
            return frames[mid]
        if 0 <= start < len(frames):
            return frames[start]
        return None

    @staticmethod
    def _compute_histogram(frame: Image.Image, bins: tuple = (50, 60)) -> np.ndarray:
        """HSV 直方图"""
        if _CV2_OK:
            arr = np.array(frame.convert("RGB"))
            hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, list(bins), [0, 180, 0, 256])
        else:
            arr = np.array(frame.convert("RGB"))
            hist = np.zeros((bins[0], bins[1]), dtype=np.float32)
            r = (arr[..., 0] // (256 // bins[0])).clip(0, bins[0] - 1)
            g = (arr[..., 1] // (256 // bins[1])).clip(0, bins[1] - 1)
            np.add.at(hist, (r, g), 1)
        return (hist / (hist.sum() + 1e-8)).flatten()

    @staticmethod
    def _hist_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
        """两直方图相似度 [0,1]，1 表示完全相同"""
        if _CV2_OK:
            corr = cv2.compareHist(
                h1.reshape(-1, 1).astype(np.float32),
                h2.reshape(-1, 1).astype(np.float32),
                cv2.HISTCMP_CORREL,
            )
            return float(max(0.0, min(1.0, corr)))
        n1 = np.linalg.norm(h1) + 1e-8
        n2 = np.linalg.norm(h2) + 1e-8
        cos_sim = float(np.dot(h1, h2) / (n1 * n2))
        return float(max(0.0, min(1.0, cos_sim)))

    @staticmethod
    def _merge_short_scenes(raw_scenes: list[list[int]], min_shots: int) -> list[list[int]]:
        """合并镜头数 < min_shots 的场景到前一场景"""
        if min_shots <= 1 or not raw_scenes:
            return raw_scenes
        merged = [list(raw_scenes[0])]
        for sc in raw_scenes[1:]:
            if len(merged[-1]) < min_shots:
                merged[-1].extend(sc)
            else:
                merged.append(list(sc))
        # 末尾场景若过短也并到前一个
        if len(merged) > 1 and len(merged[-1]) < min_shots:
            merged[-2].extend(merged[-1])
            merged.pop()
        return merged

    @staticmethod
    def _infer_location_hint(frame: Image.Image) -> str:
        """基于颜色简单推断场景地点提示（室内/室外近似）"""
        arr = np.array(frame.convert("RGB")).reshape(-1, 3)
        mean_rgb = arr.mean(axis=0)
        r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
        # 绿色比例高 → 户外；蓝色比例高 → 夜景/室外；暖色 → 室内
        if g > r and g > b:
            return "室外·自然"
        if b > r and b > g:
            return "夜景/冷调"
        if r > 150:
            return "室内·暖调"
        return "未定"
