"""
视频加载器 (VideoLoader, I-005 Module)
======================================
对应本体术语：
  - I-005 Module : 平台内部功能单元
  - D-002 Shot   : 抽帧结果喂给镜头检测与特征提取

职责：
  1. 读取视频元数据（fps / 时长 / 分辨率 / 总帧数）
  2. 按时间区间或采样率抽帧，返回 PIL.Image 列表
  3. 记录每帧的精确时间码

实现策略（优雅降级）：
  - 首选 decord（GPU 加速、高效随机访问）
  - 回退到 OpenCV（cv2.VideoCapture，纯 CPU 但通用）
  - 均不可用时抛出明确错误

用法：
    loader = VideoLoader()
    info = loader.get_info("film.mp4")
    frames, times = loader.extract_frames("film.mp4", start=0, end=10, sampling_fps=2)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional
import os

from src.infrastructure.plugin import Module

# 尝试导入视频后端
try:
    import decord
    decord.available = True
    _DECORD_OK = True
except Exception:
    _DECORD_OK = False

try:
    import cv2
    _CV2_OK = True
except Exception:
    _CV2_OK = False

from PIL import Image
import numpy as np


@dataclass
class VideoInfo:
    """视频元数据"""
    path: str
    fps: float
    duration: float          # 秒
    width: int
    height: int
    frame_count: int
    backend: str = ""        # "decord" | "opencv"

    @property
    def resolution(self) -> tuple[int, int]:
        return (self.width, self.height)

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "fps": self.fps,
            "duration": self.duration,
            "width": self.width,
            "height": self.height,
            "frame_count": self.frame_count,
            "backend": self.backend,
        }


class VideoLoader(Module):
    """
    视频加载与抽帧模块 (I-005)

    run(input_data) 接口：
        input_data = {
            "video_path": str,
            "start": float (可选, 默认 0),
            "end": float (可选, 默认 None=到结尾),
            "sampling_fps": float (可选, 默认 1.0),
        }
        返回: {"frames": list[PIL.Image], "timestamps": list[float], "info": VideoInfo}
    """

    ONTOLOGY_ID = "I-005"

    def __init__(self, module_id: str = "video_loader", name: str = "视频加载器"):
        super().__init__(module_id=module_id, name=name)

    # ---------- 公共 API ----------

    def get_info(self, video_path: str) -> VideoInfo:
        """读取视频元数据"""
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        if _DECORD_OK:
            return self._info_decord(video_path)
        if _CV2_OK:
            return self._info_opencv(video_path)
        raise RuntimeError(
            "无可用视频后端：请安装 decord 或 opencv-python"
        )

    def extract_frames(
        self,
        video_path: str,
        start: float = 0.0,
        end: Optional[float] = None,
        sampling_fps: float = 1.0,
    ) -> tuple[list[Image.Image], list[float]]:
        """
        按时间区间抽帧

        Args:
            start: 起始时间（秒）
            end: 结束时间（秒），None 表示到视频结尾
            sampling_fps: 抽帧采样率（每秒抽几帧）

        Returns:
            (frames, timestamps): PIL.Image 列表 与 对应时间码列表
        """
        info = self.get_info(video_path)
        if end is None:
            end = info.duration
        end = min(end, info.duration)
        if end <= start:
            return [], []

        if _DECORD_OK:
            return self._extract_decord(video_path, start, end, sampling_fps, info)
        if _CV2_OK:
            return self._extract_opencv(video_path, start, end, sampling_fps, info)
        raise RuntimeError("无可用视频后端")

    # ---------- run 接口（Workflow 调用入口） ----------

    def run(self, input_data: Any = None) -> Any:
        if input_data is None:
            return None
        video_path = input_data.get("video_path")
        if not video_path:
            raise ValueError("input_data 缺少 video_path")
        start = input_data.get("start", 0.0)
        end = input_data.get("end")
        sampling_fps = input_data.get("sampling_fps", 1.0)
        info = self.get_info(video_path)
        frames, timestamps = self.extract_frames(
            video_path, start=start, end=end, sampling_fps=sampling_fps
        )
        return {"frames": frames, "timestamps": timestamps, "info": info}

    # ---------- decord 后端 ----------

    def _info_decord(self, video_path: str) -> VideoInfo:
        vr = decord.VideoReader(video_path, num_threads=1)
        fps = float(vr.get_avg_fps())
        frame_count = len(vr)
        duration = frame_count / fps if fps > 0 else 0.0
        w, h = vr[0].shape[1], vr[0].shape[0]
        return VideoInfo(
            path=video_path, fps=fps, duration=duration,
            width=w, height=h, frame_count=frame_count, backend="decord",
        )

    def _extract_decord(
        self, video_path: str, start: float, end: float,
        sampling_fps: float, info: VideoInfo,
    ) -> tuple[list[Image.Image], list[float]]:
        vr = decord.VideoReader(video_path, num_threads=1)
        # 计算要抽取的帧索引
        start_idx = max(0, int(start * info.fps))
        end_idx = min(info.frame_count, int(end * info.fps))
        step = max(1, int(info.fps / sampling_fps)) if sampling_fps > 0 else 1

        frames: list[Image.Image] = []
        timestamps: list[float] = []
        for idx in range(start_idx, end_idx, step):
            arr = vr[idx].asnumpy()  # (H, W, C) uint8
            frames.append(Image.fromarray(arr))
            timestamps.append(idx / info.fps if info.fps > 0 else 0.0)
        return frames, timestamps

    # ---------- opencv 后端 ----------

    def _info_opencv(self, video_path: str) -> VideoInfo:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV 无法打开视频: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 else 0.0
        cap.release()
        return VideoInfo(
            path=video_path, fps=fps, duration=duration,
            width=width, height=height, frame_count=frame_count, backend="opencv",
        )

    def _extract_opencv(
        self, video_path: str, start: float, end: float,
        sampling_fps: float, info: VideoInfo,
    ) -> tuple[list[Image.Image], list[float]]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV 无法打开视频: {video_path}")

        start_idx = max(0, int(start * info.fps))
        end_idx = min(info.frame_count, int(end * info.fps))
        step = max(1, int(info.fps / sampling_fps)) if sampling_fps > 0 else 1

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
        frames: list[Image.Image] = []
        timestamps: list[float] = []
        idx = start_idx
        while idx < end_idx:
            ret, frame = cap.read()
            if not ret:
                break
            if (idx - start_idx) % step == 0:
                # cv2 返回 BGR，转 RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(frame_rgb))
                timestamps.append(idx / info.fps if info.fps > 0 else 0.0)
            idx += 1
        cap.release()
        return frames, timestamps
