"""
ExtendedDataPipeline — 真实库增强的数据管道
============================================
将 RealPipelineComposer 集成到现有的 DataPipeline 接口中，
使得原先调用 DataPipeline.process() 的上层代码可以无侵入地切换到
真实的 PySceneDetect/Whisper/Demucs/YOLO 流水线。

两种使用方式：
  1. 直接使用 ExtendedDataPipeline:
        pipe = ExtendedDataPipeline(prefer_real=True)
        result = pipe.process("film.mp4")

  2. 在现有代码中启用 enhanced 模式：
        pipe = DataPipeline()   # 仍然工作
        # 增强：
        from src.data_pipeline.adapters import ExtendedDataPipeline
        pipe = ExtendedDataPipeline(prefer_real=True)
"""

from __future__ import annotations
from dataclasses import field
from typing import Any, Optional
import os

from src.data_pipeline.pipeline import DataPipeline, PipelineResult
from src.domain.models import FilmObject
from src.data_pipeline.video_loader import VideoInfo

from .composer import RealPipelineComposer, ComposedPipelineResult


class ExtendedDataPipeline(DataPipeline):
    """
    真实流水线增强版 DataPipeline

    当 prefer_real=True 且第三方库已安装时，
    优先调用 PySceneDetect/Whisper/Demucs/YOLO 的专业适配层；
    否则回退到基础的 DataPipeline 实现。
    """

    def __init__(
        self,
        prefer_real: bool = True,
        fallback_to_basic: bool = True,
        scenedetect_config: Optional[dict] = None,
        whisper_config: Optional[dict] = None,
        demucs_config: Optional[dict] = None,
        yolo_config: Optional[dict] = None,
        **kwargs,  # 其余参数传给 DataPipeline 父类
    ):
        super().__init__(**kwargs)
        self.prefer_real = prefer_real
        self.fallback_to_basic = fallback_to_basic

        self.composer = RealPipelineComposer(
            scenedetect_config=scenedetect_config,
            whisper_config=whisper_config,
            demucs_config=demucs_config,
            yolo_config=yolo_config,
        )

        self._last_composed_result: Optional[ComposedPipelineResult] = None

    # ================================================================
    # 对外接口
    # ================================================================

    def describe_availability(self) -> dict[str, dict]:
        """查看四个适配层的安装状态与推荐安装命令"""
        return self.composer.describe_availability()

    def install_commands(self) -> list[str]:
        """返回缺失库的安装命令列表"""
        return self.composer.install_commands()

    def last_composed_result(self) -> Optional[ComposedPipelineResult]:
        return self._last_composed_result

    # ================================================================
    # process 方法 — 增强版
    # ================================================================

    def process(
        self,
        video_path: str,
        film_id: Optional[str] = None,
        title: str = "",
        director: str = "",
        year: int = 2024,
        genre: Optional[list[str]] = None,
        use_real: Optional[bool] = None,
    ) -> PipelineResult:
        """
        处理视频文件。

        - use_real=True  → 使用真实流水线（composer.run_pipeline）
        - use_real=False → 使用基础 DataPipeline
        - 默认（None）→ 取 self.prefer_real
        """
        use = self.prefer_real if use_real is None else use_real

        # 直接基础版
        if not use:
            return super().process(
                video_path=video_path,
                film_id=film_id, title=title,
                director=director, year=year, genre=genre,
            )

        # 真实流水线 + 可选回退
        try:
            # 1. 先读取视频元信息（兼容 DataPipeline 的 video_info 字段）
            try:
                info: Optional[VideoInfo] = self.video_loader.get_info(video_path)
            except Exception:
                info = None

            # 2. 调用 composer（四个真实适配器依次执行）
            composed = self.composer.run_pipeline(
                video_path=video_path,
                film_id=film_id, title=title,
                director=director, year=year, genre=genre,
                run_demucs=True,
                run_whisper=True,
                run_scenedetect=True,
                run_yolo=True,
            )
            self._last_composed_result = composed

            # 所有适配器都 fallback 且用户指定必须 fallback → 走基础实现
            all_fallback = (
                (composed.scenedetect_result and composed.scenedetect_result.status.value == "fallback") and
                (composed.whisper_result and composed.whisper_result.status.value == "fallback")
            )
            if all_fallback and self.fallback_to_basic:
                basic = super().process(
                    video_path=video_path,
                    film_id=film_id, title=title,
                    director=director, year=year, genre=genre,
                )
                return basic

            # 3. 转换为统一的 PipelineResult
            film_obj = composed.film
            if film_obj is None:
                # 极端情况兜底
                return super().process(
                    video_path=video_path, film_id=film_id,
                    title=title, director=director, year=year, genre=genre,
                )

            audio_features: dict = {}
            audio_duration = 0.0
            if composed.separated_audio is not None:
                audio_duration = composed.separated_audio.total_duration
                for tname, track in (composed.separated_audio.tracks or {}).items():
                    audio_features.setdefault("tracks", {})[tname] = track.features

            steps_list = []
            for name, r in [
                ("scenedetect", composed.scenedetect_result),
                ("whisper", composed.whisper_result),
                ("demucs", composed.demucs_result),
                ("yolo", composed.yolo_result),
            ]:
                if r is not None:
                    steps_list.append(
                        f"{name}:{r.status.value}"
                    )

            # 模式判断
            any_fallback = any(
                (r and r.status.value == "fallback")
                for r in [
                    composed.scenedetect_result,
                    composed.whisper_result,
                    composed.demucs_result,
                    composed.yolo_result,
                ]
            )
            mode = "real" if not any_fallback else "real_with_fallback"

            return PipelineResult(
                film=film_obj,
                video_info=info,
                frame_count=info.total_frames if info else 0,
                shot_count=len(composed.shots),
                scene_count=len(composed.scenes),
                audio_duration=audio_duration,
                audio_features=audio_features,
                steps=steps_list,
                mode=mode,
            )

        except FileNotFoundError as e:
            if self.fallback_to_basic:
                return super().process_synthetic()
            raise
        except Exception:
            if self.fallback_to_basic:
                return super().process_synthetic()
            raise

    # ================================================================
    # 便捷诊断输出
    # ================================================================

    def format_diagnostic_report(self) -> str:
        """格式化打印依赖诊断"""
        lines = ["=" * 60, "  真实流水线依赖诊断 (ExtendedDataPipeline)", "=" * 60]
        availability = self.describe_availability()
        total_ok = 0
        for name, info in availability.items():
            ok = info["available"]
            total_ok += 1 if ok else 0
            mark = "✅" if ok else "❌"
            lines.append(f"  {mark} [{name}] {info['adapter_name']}")
            lines.append(f"       第三方库: {info['library_name']}")
            lines.append(f"       安装命令: pip install {info.get('install_command') or info['library_name']}")
            lines.append(f"       说明: {info['description']}")
            if ok:
                lines.append(f"       已安装版本: {info.get('version', 'N/A')}")
            else:
                lines.append(f"       未安装: {info.get('availability_message', '')}")
            lines.append("")
        lines.append(f"  已安装 {total_ok}/{len(availability)} 个适配层")
        missing = self.install_commands()
        if missing:
            lines.append("  缺失库一键安装:")
            for cmd in missing:
                lines.append(f"    {cmd}")
        return "\n".join(lines)
