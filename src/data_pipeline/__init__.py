"""
Data Pipeline — 数据底座 (Phase 1)
================================================
对应本体术语：
  - I-004 Workflow : 数据处理流程编排
  - I-005 Module   : 各处理单元（视频加载/音频分离/镜头检测/场景聚类）

将原始视频文件转化为 L2 领域模型 (FilmObject)，
为上层叙事计算引擎提供结构化数据输入。

管道五步：
  视频加载 → 抽帧 → 音频分离 → 镜头分割 → 场景聚类 → FilmObject

Phase 1 增强 (Real Data Pipeline Adapters)：
  可选安装 PySceneDetect/Whisper/Demucs/YOLO 替换基础实现，
  通过 ExtendedDataPipeline 与 RealPipelineComposer 调用。
"""

from .video_loader import VideoLoader, VideoInfo
from .audio_extractor import AudioExtractor
from .shot_detector import ShotDetector, ShotBoundary
from .scene_segmenter import SceneSegmenter
from .pipeline import DataPipeline, PipelineResult

# 可选：真实数据流水线增强适配层（外部库安装后可用）
try:
    from .adapters import (
        PySceneDetectAdapter,
        WhisperAdapter,
        DemucsAdapter,
        YOLOAdapter,
        RealPipelineComposer,
        ExtendedDataPipeline,
        BaseAdapter,
        AdapterResult,
        AdapterStatus,
    )
    _REAL_PIPELINE_AVAILABLE = True
except Exception:
    _REAL_PIPELINE_AVAILABLE = False
    # 不 raise，保证基础 DataPipeline 始终可用

__all__ = [
    # I-005 Modules
    "VideoLoader", "VideoInfo",
    "AudioExtractor",
    "ShotDetector", "ShotBoundary",
    "SceneSegmenter",
    # I-004 Workflow
    "DataPipeline", "PipelineResult",
]

# 若适配层可导入，则暴露其 API
if _REAL_PIPELINE_AVAILABLE:
    __all__.extend([
        "PySceneDetectAdapter",
        "WhisperAdapter",
        "DemucsAdapter",
        "YOLOAdapter",
        "RealPipelineComposer",
        "ExtendedDataPipeline",
        "BaseAdapter",
        "AdapterResult",
        "AdapterStatus",
    ])

