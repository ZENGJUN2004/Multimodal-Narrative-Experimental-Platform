"""
数据管道编排器 (DataPipeline, I-004 Workflow / I-005 Module)
============================================================
对应本体术语：
  - I-004 Workflow : 由多个分析步骤组成的可编排流程
  - I-005 Module   : 管道本身也是一个模块
  - D-001 FilmObject : 管道最终产出 L2 领域模型

职责：
  串联 Phase 1 数据底座四个模块，将原始视频转为结构化 FilmObject：

    视频文件
       │
       ▼  VideoLoader
    抽帧序列 + 时间码
       │
       ▼  ShotDetector
    镜头边界 → Shot 列表
       │
       ▼  SceneSegmenter
    场景聚类 → Scene 列表
       │
       ▼  AudioExtractor
    音频轨道 + 特征
       │
       ▼  DataPipeline._build_film_object
    FilmObject (D-001) + 统计信息

设计要点：
  - 真实视频模式：process(video_path)
  - 合成回退模式：process_synthetic() 用 TestDataGenerator 生成帧序列，
    验证管道逻辑无需真实视频文件
  - 每个步骤独立可复用，便于在工作流中重组
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional
import os

from src.infrastructure.plugin import Module
from src.domain.models import FilmObject, Shot, Scene

from .video_loader import VideoLoader, VideoInfo
from .audio_extractor import AudioExtractor
from .shot_detector import ShotDetector, ShotBoundary
from .scene_segmenter import SceneSegmenter, SceneInfo

from PIL import Image
import numpy as np


@dataclass
class PipelineResult:
    """管道处理结果"""
    film: FilmObject
    video_info: Optional[VideoInfo] = None
    frame_count: int = 0
    shot_count: int = 0
    scene_count: int = 0
    audio_duration: float = 0.0
    audio_features: dict = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)
    mode: str = "real"            # "real" | "synthetic"

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "frame_count": self.frame_count,
            "shot_count": self.shot_count,
            "scene_count": self.scene_count,
            "audio_duration": self.audio_duration,
            "audio_features": dict(self.audio_features),
            "steps": list(self.steps),
            "video_info": self.video_info.to_dict() if self.video_info else None,
            "film": self.film.to_dict(),
        }


class DataPipeline(Module):
    """
    端到端数据管道 (I-004 Workflow)

    用法：
        pipe = DataPipeline()
        # 真实视频
        result = pipe.process("film.mp4", film_id="F-001", title="我的电影")
        # 合成回退（无需视频文件）
        result = pipe.process_synthetic()
    """

    ONTOLOGY_ID = "I-004"

    def __init__(
        self,
        module_id: str = "data_pipeline",
        name: str = "数据管道",
        sampling_fps: float = 2.0,
        shot_threshold: float = 0.5,
        scene_threshold: float = 0.3,
        min_shot_duration: float = 1.0,
    ):
        super().__init__(module_id=module_id, name=name)
        self.sampling_fps = sampling_fps
        self.shot_threshold = shot_threshold
        self.scene_threshold = scene_threshold

        # 组合四个子模块
        self.video_loader = VideoLoader()
        self.audio_extractor = AudioExtractor()
        self.shot_detector = ShotDetector(
            default_threshold=shot_threshold,
            min_shot_duration=min_shot_duration,
        )
        self.scene_segmenter = SceneSegmenter(
            default_threshold=scene_threshold,
        )

    # ============================================================
    # 真实视频处理
    # ============================================================

    def process(
        self,
        video_path: str,
        film_id: Optional[str] = None,
        title: str = "",
        director: str = "",
        year: int = 2024,
        genre: Optional[list[str]] = None,
    ) -> PipelineResult:
        """
        处理真实视频文件，产出 FilmObject

        Args:
            video_path: 视频文件路径
            film_id: 电影ID，None 时自动生成
            title/director/year/genre: 电影元数据

        Returns:
            PipelineResult
        """
        steps: list[str] = []
        film_id = film_id or f"FILM-{os.path.basename(video_path)[:8]}"

        # ---- 步骤1: 视频加载与元数据 ----
        steps.append("video_load")
        info = self.video_loader.get_info(video_path)

        # ---- 步骤2: 抽帧 ----
        steps.append("frame_extraction")
        frames, timestamps = self.video_loader.extract_frames(
            video_path, sampling_fps=self.sampling_fps
        )

        # ---- 步骤3: 镜头检测 ----
        steps.append("shot_detection")
        boundary = self.shot_detector.detect(
            frames, timestamps=timestamps,
            threshold=self.shot_threshold,
        )
        shot_infos = self.shot_detector.to_shots(boundary, timestamps, len(frames))

        # ---- 步骤4: 场景分割 ----
        steps.append("scene_segmentation")
        scene_infos = self.scene_segmenter.segment(
            shot_infos, frames,
            similarity_threshold=self.scene_threshold,
        )

        # ---- 步骤5: 音频分离 ----
        steps.append("audio_extraction")
        audio_features: dict = {}
        audio_duration = 0.0
        try:
            audio, sr = self.audio_extractor.extract(video_path)
            audio_duration = len(audio) / sr if sr > 0 else 0.0
            audio_features = self.audio_extractor.compute_features(audio, sr)
        except Exception as e:
            audio_features = {"error": str(e)}

        # ---- 步骤6: 构建 FilmObject ----
        steps.append("build_film_object")
        film = self._build_film_object(
            film_id=film_id,
            title=title or os.path.basename(video_path),
            director=director,
            year=year,
            genre=genre or [],
            duration=info.duration,
            shot_infos=shot_infos,
            scene_infos=scene_infos,
            frames=frames,
        )

        return PipelineResult(
            film=film,
            video_info=info,
            frame_count=len(frames),
            shot_count=len(shot_infos),
            scene_count=len(scene_infos),
            audio_duration=audio_duration,
            audio_features=audio_features,
            steps=steps,
            mode="real",
        )

    # ============================================================
    # 合成回退模式（无需真实视频）
    # ============================================================

    def process_synthetic(
        self,
        emotions: Optional[list[str]] = None,
        num_frames_per_segment: int = 5,
    ) -> PipelineResult:
        """
        用合成帧序列测试管道逻辑

        生成多个情感段落的合成帧，模拟镜头切换，
        验证 ShotDetector / SceneSegmenter / FilmObject 构建全流程。

        Args:
            emotions: 各段落的情感类型，决定颜色方案（模拟不同场景）
            num_frames_per_segment: 每段帧数
        """
        from src.utils.test_data_generator import TestDataGenerator

        emotions = emotions or ["happy", "sad", "violent", "peaceful"]
        gen = TestDataGenerator()
        steps: list[str] = []

        # ---- 生成合成帧序列 ----
        steps.append("synthetic_frame_generation")
        frames: list[Image.Image] = []
        timestamps: list[float] = []
        t = 0.0
        for emo in emotions:
            seg_frames = gen.generate_frame_sequence(
                emo, resolution=(224, 224), num_frames=num_frames_per_segment
            )
            for f in seg_frames:
                frames.append(f)
                timestamps.append(t)
                t += 0.5  # 每帧 0.5 秒

        # ---- 镜头检测 ----
        steps.append("shot_detection")
        boundary = self.shot_detector.detect(
            frames, timestamps=timestamps,
            threshold=self.shot_threshold,
            min_shot_duration=0.8,
        )
        shot_infos = self.shot_detector.to_shots(boundary, timestamps, len(frames))

        # ---- 场景分割 ----
        steps.append("scene_segmentation")
        scene_infos = self.scene_segmenter.segment(
            shot_infos, frames,
            similarity_threshold=self.scene_threshold,
        )

        # ---- 合成音频特征 ----
        steps.append("synthetic_audio_features")
        total_duration = timestamps[-1] if timestamps else 0.0
        audio_features = {
            "rms": 0.15,
            "zcr": 0.08,
            "spectral_centroid": 1200.0,
            "duration": total_duration,
            "note": "synthetic placeholder",
        }

        # ---- 构建 FilmObject ----
        steps.append("build_film_object")
        film = self._build_film_object(
            film_id="FILM-SYNTHETIC",
            title="合成测试电影",
            director="DataPipeline",
            year=2024,
            genre=["测试"],
            duration=total_duration,
            shot_infos=shot_infos,
            scene_infos=scene_infos,
            frames=frames,
        )

        return PipelineResult(
            film=film,
            video_info=None,
            frame_count=len(frames),
            shot_count=len(shot_infos),
            scene_count=len(scene_infos),
            audio_duration=total_duration,
            audio_features=audio_features,
            steps=steps,
            mode="synthetic",
        )

    # ============================================================
    # run 接口（Workflow 调用入口）
    # ============================================================

    def run(self, input_data: Any = None) -> Any:
        if input_data is None:
            return self.process_synthetic()
        if isinstance(input_data, dict):
            if input_data.get("mode") == "synthetic":
                return self.process_synthetic(
                    emotions=input_data.get("emotions"),
                    num_frames_per_segment=input_data.get("num_frames_per_segment", 5),
                )
            video_path = input_data.get("video_path")
            if video_path:
                return self.process(
                    video_path,
                    film_id=input_data.get("film_id"),
                    title=input_data.get("title", ""),
                    director=input_data.get("director", ""),
                    year=input_data.get("year", 2024),
                    genre=input_data.get("genre"),
                )
        return self.process_synthetic()

    # ============================================================
    # 内部：构建 L2 FilmObject
    # ============================================================

    def _build_film_object(
        self,
        film_id: str,
        title: str,
        director: str,
        year: int,
        genre: list[str],
        duration: float,
        shot_infos: list[dict],
        scene_infos: list[SceneInfo],
        frames: list[Image.Image],
    ) -> FilmObject:
        """将检测/分割结果构建为 L2 FilmObject"""
        # 构建 Shot 列表
        shots: list[Shot] = []
        for i, si in enumerate(shot_infos):
            # 计算视觉特征（均值颜色 + 帧数）
            start_f = si.get("start_frame", 0)
            end_f = si.get("end_frame", start_f + 1)
            visual_features = self._compute_shot_visual_features(
                frames, start_f, end_f
            )
            shots.append(Shot(
                shot_id=f"S-{i+1:03d}",
                start_time=float(si.get("start_time", 0.0)),
                end_time=float(si.get("end_time", 0.0)),
                frame_count=int(si.get("frame_count", end_f - start_f)),
                visual_features=visual_features,
            ))

        # 构建 Scene 列表
        scenes: list[Scene] = []
        for scene_info in scene_infos:
            scene_shots = [shots[idx] for idx in scene_info.shot_indices
                           if 0 <= idx < len(shots)]
            # 推断时段
            mid_time = (scene_info.start_time + scene_info.end_time) / 2
            time_of_day = self._infer_time_of_day(scene_info.start_time, duration)
            scenes.append(Scene(
                scene_id=f"SC-{scene_info.scene_index + 1:03d}",
                shots=scene_shots,
                location=scene_info.location_hint,
                time_of_day=time_of_day,
                characters=[],  # 人物需后续 OCR/人脸识别补充
            ))

        return FilmObject(
            film_id=film_id,
            title=title,
            director=director,
            year=year,
            duration=duration,
            genre=genre,
            shots=shots,
            scenes=scenes,
        )

    @staticmethod
    def _compute_shot_visual_features(
        frames: list[Image.Image], start: int, end: int
    ) -> dict:
        """计算镜头视觉特征（均值颜色 + 亮度）"""
        if not frames or start >= len(frames):
            return {}
        end = min(end, len(frames))
        arrs = [np.array(frames[i].convert("RGB")) for i in range(start, end) if i < len(frames)]
        if not arrs:
            return {}
        stacked = np.stack(arrs)
        mean_rgb = stacked.reshape(-1, 3).mean(axis=0)
        brightness = float(stacked.mean())
        return {
            "mean_color_rgb": [float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])],
            "brightness": brightness,
            "frame_samples": len(arrs),
        }

    @staticmethod
    def _infer_time_of_day(start_time: float, total_duration: float) -> str:
        """根据时间在影片中的位置推断时段（极简启发式）"""
        if total_duration <= 0:
            return ""
        ratio = start_time / total_duration
        if ratio < 0.3:
            return "开场"
        if ratio < 0.7:
            return "发展中段"
        return "收束段"
