"""
Reporting — 报告与导出模块
==========================
Phase 2.5 / Phase 3 支撑：生成符合框架规范的结构化报告。

核心组件：
  - ScoreboardGenerator : Cinematic Scoreboard JSON (TABLE 2)
"""

from .scoreboard import (
    ScoreboardGenerator,
    format_timecode,
    timecode_to_seconds,
)

__all__ = [
    "ScoreboardGenerator",
    "format_timecode",
    "timecode_to_seconds",
]
