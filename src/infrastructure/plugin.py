"""
插件系统 (Plugin, I-001) 与模块 (Module, I-005)

提供可独立开发、动态加载的功能扩展机制：
  - PluginBase：插件抽象基类，定义统一生命周期与执行接口
  - PluginRegistry：插件注册表，管理插件的注册、查询与注销
  - Module：模块基类，平台内部功能单元，可被工作流或其他模块调用

本体映射：
  - I-001 Plugin：可独立开发、动态加载的功能模块
  - I-005 Module：平台内部的功能单元，具有明确职责和接口
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Optional


# ============================================================
# 插件抽象基类 (I-001 Plugin)
# ============================================================

class PluginBase(ABC):
    """
    插件抽象基类 (I-001 Plugin)

    所有插件必须实现统一的生命周期接口：
      initialize() -> execute() -> shutdown()

    子类应设置 name / version / description 类属性，
    并实现具体的初始化、执行与关闭逻辑。
    """

    ONTOLOGY_ID: str = "I-001"  # 对应本体术语 Plugin

    # 插件元信息（子类覆盖）
    name: str = "base_plugin"
    version: str = "0.1.0"
    description: str = "插件基类，子类应覆盖此描述"

    def __init__(self):
        self._initialized: bool = False

    @abstractmethod
    def initialize(self) -> None:
        """初始化插件资源（如加载模型、建立连接等）"""
        ...

    @abstractmethod
    def execute(self, input_data: Any = None) -> Any:
        """执行插件核心逻辑，返回处理结果"""
        ...

    @abstractmethod
    def shutdown(self) -> None:
        """释放插件占用的资源"""
        ...

    @property
    def is_initialized(self) -> bool:
        """插件是否已初始化"""
        return self._initialized

    def __repr__(self) -> str:
        return f"<Plugin {self.name} v{self.version}>"


# ============================================================
# 插件注册表
# ============================================================

class PluginRegistry:
    """
    插件注册表

    集中管理插件实例的注册、查询与注销，
    支持按名称检索插件。注册表本身不负责插件加载，
    只维护已注册的插件实例。
    """

    ONTOLOGY_ID: str = "I-001"  # 插件管理仍归属于 Plugin 概念

    def __init__(self):
        self._plugins: dict[str, PluginBase] = {}

    def register(self, plugin: PluginBase) -> None:
        """注册一个插件实例。若名称已存在则抛出异常。"""
        if plugin.name in self._plugins:
            raise ValueError(f"插件已注册，名称冲突: {plugin.name}")
        self._plugins[plugin.name] = plugin

    def unregister(self, name: str) -> Optional[PluginBase]:
        """注销指定名称的插件，返回被移除的插件实例。"""
        return self._plugins.pop(name, None)

    def get(self, name: str) -> Optional[PluginBase]:
        """按名称获取插件实例"""
        return self._plugins.get(name)

    def list_plugins(self) -> list[str]:
        """列出所有已注册插件名称"""
        return list(self._plugins.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._plugins

    def __len__(self) -> int:
        return len(self._plugins)


# ============================================================
# 模块基类 (I-005 Module)
# ============================================================

@dataclass
class Module:
    """
    模块基类 (I-005 Module)

    平台内部的功能单元，具有明确职责和接口，
    可被工作流或其他模块调用。

    与 Plugin 的区别：
      - Module 是平台内部功能单元，关注单一职责
      - Plugin 强调独立开发与动态加载能力
      - Module 可作为 WorkflowStep 的执行单元

    使用方式：
      子类应覆盖 run() 方法实现具体功能。
    """

    ONTOLOGY_ID: ClassVar[str] = "I-005"  # 对应本体术语 Module（类常量，非数据字段）

    module_id: str = ""              # 模块唯一标识
    name: str = ""                   # 模块名称
    description: str = ""            # 模块描述
    version: str = "0.1.0"           # 模块版本
    config: dict = field(default_factory=dict)  # 模块配置

    def run(self, input_data: Any = None) -> Any:
        """
        执行模块逻辑。

        子类应覆盖此方法实现具体功能。
        基类默认原样返回输入数据，便于作为占位符或测试桩。
        """
        return input_data

    def __repr__(self) -> str:
        return f"<Module {self.module_id}:{self.name} v{self.version}>"
