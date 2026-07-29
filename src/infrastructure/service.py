"""
服务 (Service, I-006) 与应用程序接口 (API, I-003)

提供独立部署的后台处理单元抽象与对外 API 规范定义：
  - Service：服务抽象基类，定义启动/停止/健康检查接口
  - APISpec：API 规范定义，描述端点、方法、参数与响应
  - ServiceRegistry：服务注册表，管理服务实例及其 API 规范

本体映射：
  - I-003 API：平台对外暴露的标准化编程接口
  - I-006 Service：独立部署的后台处理单元，提供特定能力
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Optional


# ============================================================
# 服务抽象基类 (I-006 Service)
# ============================================================

class Service(ABC):
    """
    服务抽象基类 (I-006 Service)

    独立部署的后台处理单元，提供特定能力如特征提取、
    字幕识别、图谱查询等。

    生命周期：
      start() -> health_check() -> stop()

    子类应覆盖：
      - service_name 属性
      - start() / stop() / health_check() 方法
    """

    ONTOLOGY_ID: str = "I-006"  # 对应本体术语 Service

    # 服务名称（子类覆盖）
    service_name: str = "base_service"

    def __init__(self):
        self._running: bool = False

    @abstractmethod
    def start(self) -> None:
        """启动服务"""
        ...

    @abstractmethod
    def stop(self) -> None:
        """停止服务"""
        ...

    @abstractmethod
    def health_check(self) -> dict:
        """
        健康检查，返回服务状态信息。

        返回示例：
          {"status": "healthy", "service": "xxx", "details": {...}}
        """
        ...

    @property
    def is_running(self) -> bool:
        """服务是否正在运行"""
        return self._running

    def __repr__(self) -> str:
        state = "running" if self._running else "stopped"
        return f"<Service {self.service_name} [{state}]>"


# ============================================================
# API 规范定义 (I-003 API)
# ============================================================

@dataclass
class APISpec:
    """
    API 规范定义 (I-003 API)

    描述一个对外暴露的 API 端点，包含路径、方法、参数、
    响应类型与描述信息。

    属性：
      endpoint      : API 路径，如 "/api/v1/shots"
      method        : HTTP 方法，如 "GET" / "POST"
      params        : 参数定义列表（每个元素为参数描述字典）
      response_type : 响应数据类型，如 "json" / "binary"
      description   : API 描述
    """

    ONTOLOGY_ID: ClassVar[str] = "I-003"  # 对应本体术语 API（类常量，非数据字段）

    endpoint: str
    method: str = "GET"
    params: list[dict] = field(default_factory=list)
    response_type: str = "json"
    description: str = ""

    def __repr__(self) -> str:
        return f"<APISpec {self.method} {self.endpoint}>"


# ============================================================
# 服务注册表
# ============================================================

class ServiceRegistry:
    """
    服务注册表

    集中管理服务实例及其对外暴露的 API 规范，
    支持：
      - 注册/获取服务
      - 列出所有服务
      - 获取服务关联的 API 规范
    """

    ONTOLOGY_ID: str = "I-006"  # 注册表仍归属于 Service 概念

    def __init__(self):
        # service_name -> Service 实例
        self._services: dict[str, Service] = {}
        # service_name -> [APISpec, ...]
        self._api_specs: dict[str, list[APISpec]] = {}

    def register(
        self,
        service: Service,
        api_specs: Optional[list[APISpec]] = None,
    ) -> None:
        """
        注册服务实例，可选地同时注册其 API 规范。

        参数：
          service   : 服务实例
          api_specs : 该服务对外暴露的 API 规范列表
        """
        if service.service_name in self._services:
            raise ValueError(f"服务已注册: {service.service_name}")
        self._services[service.service_name] = service
        if api_specs:
            self._api_specs[service.service_name] = list(api_specs)

    def get(self, service_name: str) -> Optional[Service]:
        """按名称获取服务实例"""
        return self._services.get(service_name)

    def list_services(self) -> list[str]:
        """列出所有已注册服务名称"""
        return list(self._services.keys())

    def get_api_specs(self, service_name: str) -> list[APISpec]:
        """
        获取指定服务的 API 规范列表。
        若服务未注册或未声明 API，返回空列表。
        """
        if service_name not in self._services:
            return []
        return list(self._api_specs.get(service_name, []))

    def get_all_api_specs(self) -> dict[str, list[APISpec]]:
        """获取所有服务及其 API 规范"""
        return {
            name: list(specs)
            for name, specs in self._api_specs.items()
            if name in self._services
        }

    def __contains__(self, service_name: str) -> bool:
        return service_name in self._services

    def __len__(self) -> int:
        return len(self._services)
