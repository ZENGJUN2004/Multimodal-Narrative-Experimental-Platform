"""
L4 基础设施层 (Infrastructure Layer)

工程实现层概念的本体映射与基础实现，涵盖：
  - 插件系统 (I-001) 与模块 (I-005)
  - 应用程序接口 API (I-003)
  - 工作流 Workflow (I-004)
  - 服务 Service (I-006)
  - 数据仓库 Repository (I-007)
  - 数据集 Dataset (I-008) / 语料库 Corpus (I-009) / 收藏集 Collection (I-010)

每个类通过 ONTOLOGY_ID 类属性绑定 L1 本体术语 ID，
实现工程实现与概念本体的可追溯性。
"""

from .plugin import PluginBase, PluginRegistry, Module
from .workflow import WorkflowStep, Workflow, WorkflowEngine
from .service import Service, APISpec, ServiceRegistry
from .repository import Repository, Dataset, Corpus, Collection

__all__ = [
    # 插件与模块
    "PluginBase", "PluginRegistry", "Module",
    # 工作流
    "WorkflowStep", "Workflow", "WorkflowEngine",
    # 服务与API
    "Service", "APISpec", "ServiceRegistry",
    # 数据仓库与数据集
    "Repository", "Dataset", "Corpus", "Collection",
]
