"""
外部库适配层 (Real Data Pipeline Adapters)
============================================
Phase 1 增强：将业界领先的开源工具接入 OpenFilmDH 数据管道，
形成可插拔的"真实数据流水线"。

适配层设计原则：
  1. 可选依赖：每个适配器独立、懒加载、回退不阻塞
  2. 接口一致：统一 convert_to_domain() / process() 接口
  3. 优雅降级：未安装依赖时返回 Simulation/Mock 结果并给出安装提示
  4. 数据对齐：所有外部输出统一转换为 L2 领域模型（Shot/Scene/Dialogue 等）

支持的外部工具：
  - PySceneDetectAdapter : 基于 PySceneDetect 的高质量场景/镜头边界检测
  - WhisperAdapter       : 基于 OpenAI Whisper 的中文/多语语音转录（输出 Dialogue）
  - DemucsAdapter        : 基于 Meta Demucs 的音轨分离（人声/伴奏/鼓/贝斯）
  - YOLOAdapter          : 基于 YOLOv8 的人物/物体检测（角色出场、空间元素）

典型工作流（真实电影分析）：
    视频文件
      │
      ├── DemucsAdapter: 分离人声 + 伴奏 → 给 Whisper 输入
      ├── WhisperAdapter: 人声转录为 Dialogue 列表
      ├── PySceneDetectAdapter: 检测 Shot/Scene 边界
      └── YOLOAdapter: 逐帧检测人物/物体
                  │
                  ▼
    综合为统一的 FilmObject → Phase 2 CPI 计算
"""

from .base import (
    BaseAdapter,
    AdapterStatus,
    AdapterResult,
    AdapterInfo,
    check_availability,
)
from .pyscenedetect_adapter import (
    PySceneDetectAdapter,
    DetectedScene,
    DetectedShot,
)
from .whisper_adapter import (
    WhisperAdapter,
    TranscriptSegment,
)
from .demucs_adapter import (
    DemucsAdapter,
    SeparatedAudio,
    AudioTrack,
)
from .yolo_adapter import (
    YOLOAdapter,
    FrameDetections,
    DetectionObject,
)
from .acoustic import (
    LibrosaAdapter,
    OpenSMILEAdapter,
    ASTAdapter,
    AcousticFeatures,
    build_acoustic_adapter,
    enrich_scoreboard_with_acoustics,
)
from .composer import (
    RealPipelineComposer,
    ComposedPipelineResult,
)
from .integration import (
    ExtendedDataPipeline,
)

__all__ = [
    # 基础框架
    "BaseAdapter",
    "AdapterStatus",
    "AdapterResult",
    "AdapterInfo",
    "check_availability",
    # 单个适配器
    "PySceneDetectAdapter",
    "DetectedScene",
    "DetectedShot",
    "WhisperAdapter",
    "TranscriptSegment",
    "DemucsAdapter",
    "SeparatedAudio",
    "AudioTrack",
    "YOLOAdapter",
    "FrameDetections",
    "DetectionObject",
    # 声学精细特征 (prosody / emotion / scene)
    "LibrosaAdapter",
    "OpenSMILEAdapter",
    "ASTAdapter",
    "AcousticFeatures",
    "build_acoustic_adapter",
    "enrich_scoreboard_with_acoustics",
    # 编排器
    "RealPipelineComposer",
    "ComposedPipelineResult",
    "ExtendedDataPipeline",
]
