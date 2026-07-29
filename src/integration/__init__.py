"""
集成层 (Integration Layer)
将现有 CPI 音画对位分析算法接入 OpenFilmDH 四层架构。
"""

from .cpi_bridge import CPIAnalysisModule, CPIBridge, create_simulated_cpi_result
from .cpi_pipeline_runner import (
    CPIPipelineRunner,
    ShotFeatureAdapter,
    ShotCPIInput,
    ShotCPIResult,
)

__all__ = [
    "CPIAnalysisModule",
    "CPIBridge",
    "create_simulated_cpi_result",
    # Phase 2 一体化运行器
    "CPIPipelineRunner",
    "ShotFeatureAdapter",
    "ShotCPIInput",
    "ShotCPIResult",
]
