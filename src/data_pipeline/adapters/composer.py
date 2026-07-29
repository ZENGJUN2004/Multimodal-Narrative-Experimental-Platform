"""
真实数据流水线编排器 (Real Pipeline Composer)
==============================================
按正确的工作流顺序调用四大适配层，将视频文件端到端地转为
FilmObject / Dialogue / Character / 音轨分离等产物。

执行顺序：
  ① DemucsAdapter        : 音轨分离（人声音轨 → 给 Whisper 更干净）
  ② WhisperAdapter       : 人声转录为 Dialogue/Character
  ③ PySceneDetectAdapter : 镜头/场景边界检测
  ④ YOLOAdapter          : 逐帧物体/人物检测（补充 Character + Shot 特征）
       │
       ▼
  ComposedPipelineResult : 所有产物 + 适配器状态 + 建议安装命令
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional
import time

from .base import AdapterStatus, AdapterResult
from .pyscenedetect_adapter import PySceneDetectAdapter
from .whisper_adapter import WhisperAdapter
from .demucs_adapter import DemucsAdapter
from .yolo_adapter import YOLOAdapter
from src.domain.models import FilmObject, Shot, Scene, Dialogue, Character


# ================================================================
# 综合结果
# ================================================================

@dataclass
class ComposedPipelineResult:
    """真实数据流水线的综合产物"""

    # 原始视频路径
    source_video: str

    # 各适配器结果
    demucs_result: Optional[AdapterResult] = None
    whisper_result: Optional[AdapterResult] = None
    scenedetect_result: Optional[AdapterResult] = None
    yolo_result: Optional[AdapterResult] = None

    # 已转换为领域模型的产物
    shots: list[Shot] = field(default_factory=list)
    scenes: list[Scene] = field(default_factory=list)
    dialogues: list[Dialogue] = field(default_factory=list)
    characters: list[Character] = field(default_factory=list)
    film: Optional[FilmObject] = None
    # 音轨分离的产物（SeparatedAudio 或 None）
    separated_audio: Any = None

    # 执行元数据
    execution_time: float = 0.0
    per_step_time: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    missing_libraries: list[dict[str, str]] = field(default_factory=list)

    @property
    def status_summary(self) -> dict[str, str]:
        """每个适配器的执行状态摘要"""
        res = {}
        for name, attr in [
            ("demucs", "demucs_result"),
            ("whisper", "whisper_result"),
            ("scenedetect", "scenedetect_result"),
            ("yolo", "yolo_result"),
        ]:
            r = getattr(self, attr)
            res[name] = r.status.value if r else "not_run"
        return res

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_video": self.source_video,
            "status_summary": self.status_summary,
            "shots": [s.to_dict() for s in self.shots],
            "scenes": [s.to_dict() for s in self.scenes],
            "dialogues": [d.to_dict() for d in self.dialogues],
            "characters": [c.to_dict() for c in self.characters],
            "film": self.film.to_dict() if self.film else None,
            "execution_time": self.execution_time,
            "per_step_time": self.per_step_time,
            "warnings": list(self.warnings),
            "missing_libraries": list(self.missing_libraries),
        }


# ================================================================
# Composer
# ================================================================

class RealPipelineComposer:
    """
    真实数据流水线编排器

    用法：
        composer = RealPipelineComposer()
        composed = composer.run_pipeline("film.mp4")
        print(composed.status_summary)
    """

    def __init__(
        self,
        scenedetect_config: Optional[dict[str, Any]] = None,
        whisper_config: Optional[dict[str, Any]] = None,
        demucs_config: Optional[dict[str, Any]] = None,
        yolo_config: Optional[dict[str, Any]] = None,
    ):
        self.scenedetect = PySceneDetectAdapter(scenedetect_config or {})
        self.whisper = WhisperAdapter(whisper_config or {})
        self.demucs = DemucsAdapter(demucs_config or {})
        self.yolo = YOLOAdapter(yolo_config or {})

    def describe_availability(self) -> dict[str, dict]:
        """返回所有适配器的可用性信息（用于引导安装）"""
        return {
            name: a.describe()
            for name, a in [
                ("scenedetect", self.scenedetect),
                ("whisper", self.whisper),
                ("demucs", self.demucs),
                ("yolo", self.yolo),
            ]
        }

    def install_commands(self) -> list[str]:
        """返回推荐安装命令（对于检测到未安装的库）"""
        cmds: list[str] = []
        for name, a in [
            ("scenedetect", self.scenedetect),
            ("whisper", self.whisper),
            ("demucs", self.demucs),
            ("yolo", self.yolo),
        ]:
            ok, _ = a.is_available()
            if not ok:
                info = a.info()
                if info.install_command:
                    cmds.append(f"pip install {info.install_command}")
        return cmds

    # ================================================================
    # 主方法
    # ================================================================

    def run_pipeline(
        self,
        video_path: str,
        *,
        film_id: Optional[str] = None,
        title: str = "",
        director: str = "",
        year: int = 2024,
        genre: Optional[list[str]] = None,
        run_demucs: bool = True,
        run_whisper: bool = True,
        run_scenedetect: bool = True,
        run_yolo: bool = True,
        frames_for_yolo: Optional[list] = None,
        timestamps_for_yolo: Optional[list[float]] = None,
    ) -> ComposedPipelineResult:
        t0 = time.time()
        result = ComposedPipelineResult(source_video=video_path)
        genre = genre or []

        # ① Demucs 音轨分离
        if run_demucs:
            t1 = time.time()
            dr = self.demucs.process(video_path)
            result.demucs_result = dr
            result.per_step_time["demucs"] = time.time() - t1
            if dr.status == AdapterStatus.FALLBACK:
                result.warnings.append(dr.message)
                info = self.demucs.info()
                result.missing_libraries.append({
                    "library": info.library_name,
                    "install": f"pip install {info.install_command}",
                    "reason": "音轨分离未运行，Whisper 使用原始音频",
                })
            # 解析分离后的音轨
            try:
                result.separated_audio = self.demucs.convert_to_domain(dr)
            except Exception as e:
                result.warnings.append(f"Demucs convert_to_domain 失败: {e}")

        # ② Whisper 转录（优先使用 Demucs 分离出的人声音轨）
        if run_whisper:
            t1 = time.time()
            audio_input = video_path
            if result.separated_audio is not None:
                vocals = result.separated_audio.vocals
                if vocals and vocals.file_path:
                    audio_input = vocals.file_path
            wr = self.whisper.process(audio_input)
            result.whisper_result = wr
            result.per_step_time["whisper"] = time.time() - t1
            if wr.status == AdapterStatus.FALLBACK:
                result.warnings.append(wr.message)
                info = self.whisper.info()
                result.missing_libraries.append({
                    "library": info.library_name,
                    "install": f"pip install {info.install_command}",
                    "reason": "语音转录未运行，使用模拟对白",
                })
            try:
                dialogues, characters = self.whisper.convert_to_domain(wr)
                result.dialogues = dialogues
                result.characters = characters
            except Exception as e:
                result.warnings.append(f"Whisper convert_to_domain 失败: {e}")

        # ③ PySceneDetect 镜头/场景检测
        if run_scenedetect:
            t1 = time.time()
            sr = self.scenedetect.process(video_path)
            result.scenedetect_result = sr
            result.per_step_time["scenedetect"] = time.time() - t1
            if sr.status == AdapterStatus.FALLBACK:
                result.warnings.append(sr.message)
                info = self.scenedetect.info()
                result.missing_libraries.append({
                    "library": info.library_name,
                    "install": f"pip install {info.install_command}",
                    "reason": "镜头/场景检测未运行，使用合成结构",
                })
            try:
                shots, scenes = self.scenedetect.convert_to_domain(sr)
                result.shots = shots
                result.scenes = scenes
            except Exception as e:
                result.warnings.append(f"PySceneDetect convert_to_domain 失败: {e}")

        # ④ YOLO 逐帧检测
        if run_yolo:
            t1 = time.time()
            yolo_source = frames_for_yolo if frames_for_yolo is not None else video_path
            yr = self.yolo.process(yolo_source, timestamps=timestamps_for_yolo)
            result.yolo_result = yr
            result.per_step_time["yolo"] = time.time() - t1
            if yr.status == AdapterStatus.FALLBACK:
                result.warnings.append(yr.message)
                info = self.yolo.info()
                result.missing_libraries.append({
                    "library": info.library_name,
                    "install": f"pip install {info.install_command}",
                    "reason": "物体检测未运行，缺失视觉语义信息",
                })
            try:
                updated_chars, updated_shots = self.yolo.convert_to_domain(
                    yr, existing_shots=result.shots, existing_characters=result.characters
                )
                result.characters = updated_chars
                result.shots = updated_shots
            except Exception as e:
                result.warnings.append(f"YOLO convert_to_domain 失败: {e}")

        # 组装 FilmObject
        try:
            total_dur = 0.0
            if result.shots:
                total_dur = max(s.end_time for s in result.shots)
            elif result.scenes:
                total_dur = max(s.shots[-1].end_time for s in result.scenes if s.shots)

            result.film = FilmObject(
                film_id=film_id or f"FILM-{abs(hash(video_path)) % 10000:04d}",
                title=title or video_path.split("/")[-1].split("\\")[-1],
                director=director,
                year=year,
                duration=total_dur,
                genre=list(genre),
                shots=result.shots,
                scenes=result.scenes,
                characters=result.characters,
                dialogues=result.dialogues,
            )
        except Exception as e:
            result.warnings.append(f"组装 FilmObject 失败: {e}")

        result.execution_time = time.time() - t0
        return result
