"""
适配层基类 (Base Adapter)
=========================
所有第三方工具适配器的统一抽象接口。

设计目标：
  1. 可选依赖懒加载：import 不阻塞，调用时才尝试 import 第三方库
  2. 统一的可用性检测 / 依赖安装提示
  3. 统一的执行结果结构 (AdapterResult)
  4. 优雅降级：依赖不可用时 fallback 到模拟/合成数据
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
import importlib


class AdapterStatus(str, Enum):
    """适配器运行状态"""
    OK = "ok"                             # 运行成功
    PARTIAL = "partial"                   # 部分成功（部分结果缺失）
    FALLBACK = "fallback"                 # 使用了回退/模拟数据
    ERROR = "error"                       # 运行错误
    NOT_AVAILABLE = "not_available"       # 依赖未安装


@dataclass
class AdapterInfo:
    """适配器元信息"""
    adapter_name: str                     # 如 "PySceneDetectAdapter"
    library_name: str                     # 对应第三方库名，如 "scenedetect"
    min_version: str = ""                 # 最低版本要求
    install_command: str = ""             # pip install xxx 命令
    ontology_id: str = ""                 # 关联的 L1 本体术语 ID
    description: str = ""                 # 中文说明

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_name": self.adapter_name,
            "library_name": self.library_name,
            "min_version": self.min_version,
            "install_command": self.install_command,
            "ontology_id": self.ontology_id,
            "description": self.description,
        }


@dataclass
class AdapterResult:
    """适配器统一执行结果"""
    status: AdapterStatus
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    execution_time: float = 0.0  # 秒

    @property
    def is_ok(self) -> bool:
        return self.status in (AdapterStatus.OK, AdapterStatus.PARTIAL)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "is_ok": self.is_ok,
            "message": self.message,
            "data": self.data,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "execution_time": self.execution_time,
        }


def check_availability(import_path: str) -> tuple[bool, str]:
    """
    检测第三方库是否可用。

    Args:
        import_path: Python import 路径，如 "scenedetect"

    Returns:
        (available: bool, version_or_message: str)
    """
    try:
        module = importlib.import_module(import_path)
        version = getattr(module, "__version__", "unknown")
        return True, version
    except ImportError as e:
        return False, f"未安装: {e}"
    except Exception as e:
        return False, f"加载失败: {e}"


class BaseAdapter(ABC):
    """
    第三方工具适配器基类

    所有适配层均需实现：
      - info()        : 返回适配器元信息（用于展示、安装引导）
      - is_available(): 检测依赖是否安装（不运行，只检测）
      - process()     : 执行实际处理，返回 AdapterResult
      - convert_to_domain(): 将第三方输出转换为 L2 领域模型对象
    """

    def __init__(self, config: Optional[dict[str, Any]] = None):
        self.config: dict[str, Any] = config or {}
        self._initialized = False

    # ================================================================
    # 需子类实现的核心接口
    # ================================================================

    @abstractmethod
    def info(self) -> AdapterInfo:
        """返回适配器元信息"""
        ...

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """检测第三方依赖是否已安装（ok, version/message）"""
        ...

    @abstractmethod
    def process(self, *args, **kwargs) -> AdapterResult:
        """
        执行实际处理，返回 AdapterResult。

        约定：
          - 依赖不可用时返回 status=FALLBACK + 模拟数据 + message 提示安装命令
          - 调用过程出错返回 status=ERROR + errors 列表
          - 部分成功 status=PARTIAL
        """
        ...

    @abstractmethod
    def convert_to_domain(self, result: AdapterResult) -> Any:
        """
        将 AdapterResult.data 转换为 OpenFilmDH L2 领域对象（如 Shot/Scene/Dialogue 列表）
        """
        ...

    # ================================================================
    # 公共辅助方法
    # ================================================================

    def describe(self) -> dict[str, Any]:
        """返回适配器完整描述（含可用性）"""
        info = self.info()
        available, detail = self.is_available()
        return {
            **info.to_dict(),
            "available": available,
            "version": detail if available else None,
            "availability_message": detail,
            "config": dict(self.config),
        }

    def _fallback_result(self, hint: str = "") -> AdapterResult:
        """构造统一的 fallback 结果（依赖未安装时调用）"""
        info = self.info()
        msg = (
            f"[{info.adapter_name}] 依赖 {info.library_name} 未安装，"
            f"使用模拟数据回退。"
            f"{(' 问题: ' + hint) if hint else ''} "
            f"安装命令: pip install {info.install_command or info.library_name}"
        )
        return AdapterResult(
            status=AdapterStatus.FALLBACK,
            message=msg,
            warnings=[msg],
            data=self._mock_fallback_data(),
        )

    def _error_result(self, error: str, context: str = "") -> AdapterResult:
        """构造统一的错误结果"""
        info = self.info()
        msg = (
            f"[{info.adapter_name}] 执行出错: {error}"
            f"{(' 上下文: ' + context) if context else ''}"
        )
        return AdapterResult(
            status=AdapterStatus.ERROR,
            message=msg,
            errors=[msg],
        )

    def _mock_fallback_data(self) -> dict[str, Any]:
        """子类可覆盖：生成回退用的模拟数据结构"""
        return {}
