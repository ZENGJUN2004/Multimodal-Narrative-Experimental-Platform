"""
数据仓库 (Repository, I-007) 与数据集族 (I-008/I-009/I-010)

提供持久化存储与数据集合管理：
  - Repository  : 数据仓库，支持泛型存储、检索、查询、删除与版本管理
  - Dataset     : 数据集 (I-008)，结构化数据集合
  - Corpus      : 语料库 (I-009)，继承 Dataset，增加研究目的与选取标准
  - Collection  : 收藏集 (I-010)，继承 Dataset，增加所有者与项目信息

本体映射：
  - I-007 Repository：存储和管理电影数据、分析结果及知识对象的持久化系统
  - I-008 Dataset    ：具有特定主题和结构的结构化数据集合
  - I-009 Corpus     ：用于特定研究目的的电影或文本集合
  - I-010 Collection ：用户或项目自定义的资源集合
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, ClassVar, Optional


# ============================================================
# 数据仓库 (I-007 Repository)
# ============================================================

class Repository:
    """
    数据仓库 (I-007 Repository)

    使用字典模拟存储，支持泛型存储任意对象。
    每次存储时记录版本号，历史版本可通过版本号检索。

    存储结构：
      _store[item_id] = [
          {"version": 1, "data": obj, "metadata": {...}},
          {"version": 2, "data": obj, "metadata": {...}},
          ...
      ]

    支持操作：
      store(item_id, data, metadata)  : 存储新版本
      retrieve(item_id, version=None) : 检索指定版本（默认最新）
      query(predicate)                : 按谓词函数过滤最新版本
      delete(item_id)                 : 删除所有版本
      list_items()                    : 列出所有 item_id
    """

    ONTOLOGY_ID: str = "I-007"  # 对应本体术语 Repository

    def __init__(self, name: str = "default_repository"):
        self.name: str = name
        # item_id -> [ {version, data, metadata}, ... ]
        self._store: dict[str, list[dict]] = {}

    def store(
        self,
        item_id: str,
        data: Any,
        metadata: Optional[dict] = None,
    ) -> int:
        """
        存储一个对象，自动递增版本号。

        返回新版本号。
        """
        versions = self._store.setdefault(item_id, [])
        new_version = (versions[-1]["version"] + 1) if versions else 1
        versions.append({
            "version": new_version,
            "data": data,
            "metadata": metadata or {},
        })
        return new_version

    def retrieve(
        self,
        item_id: str,
        version: Optional[int] = None,
    ) -> Optional[Any]:
        """
        检索对象。默认返回最新版本数据；
        指定 version 时返回对应版本数据。
        若不存在返回 None。
        """
        versions = self._store.get(item_id)
        if not versions:
            return None
        if version is None:
            return versions[-1]["data"]
        for entry in versions:
            if entry["version"] == version:
                return entry["data"]
        return None

    def get_version_info(
        self,
        item_id: str,
        version: Optional[int] = None,
    ) -> Optional[dict]:
        """
        获取版本元信息（含 version / data / metadata）。
        默认返回最新版本的完整记录。
        """
        versions = self._store.get(item_id)
        if not versions:
            return None
        if version is None:
            return versions[-1]
        for entry in versions:
            if entry["version"] == version:
                return entry
        return None

    def list_versions(self, item_id: str) -> list[int]:
        """列出指定对象的所有版本号"""
        versions = self._store.get(item_id, [])
        return [v["version"] for v in versions]

    def query(self, predicate) -> list[tuple[str, Any]]:
        """
        按谓词函数查询最新版本数据。

        predicate 接受 (item_id, data) 返回 bool。
        返回匹配的 (item_id, data) 列表。
        """
        results: list[tuple[str, Any]] = []
        for item_id, versions in self._store.items():
            if not versions:
                continue
            latest = versions[-1]["data"]
            if predicate(item_id, latest):
                results.append((item_id, latest))
        return results

    def delete(self, item_id: str) -> bool:
        """
        删除指定对象的所有版本。
        返回是否实际删除了数据。
        """
        return self._store.pop(item_id, None) is not None

    def list_items(self) -> list[str]:
        """列出所有 item_id"""
        return list(self._store.keys())

    def __contains__(self, item_id: str) -> bool:
        return item_id in self._store

    def __len__(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        total_versions = sum(len(v) for v in self._store.values())
        return f"<Repository {self.name} items={len(self)} versions={total_versions}>"


# ============================================================
# 数据集基类 (I-008 Dataset)
# ============================================================

@dataclass
class Dataset:
    """
    数据集 (I-008 Dataset)

    具有特定主题和结构的结构化数据集合，
    可被引用、分析和共享。

    属性：
      dataset_id : 数据集唯一标识
      name       : 数据集名称
      description: 数据集描述
      items      : 数据项列表（任意类型对象）
      metadata   : 元数据字典
    """

    ONTOLOGY_ID: ClassVar[str] = "I-008"  # 对应本体术语 Dataset（类常量，非数据字段）

    dataset_id: str = ""
    name: str = ""
    description: str = ""
    items: list[Any] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def add_item(self, item: Any) -> None:
        """添加一个数据项"""
        self.items.append(item)

    def remove_item(self, index: int) -> Optional[Any]:
        """按索引移除数据项，返回被移除的对象"""
        if 0 <= index < len(self.items):
            return self.items.pop(index)
        return None

    def size(self) -> int:
        """返回数据项数量"""
        return len(self.items)

    def summary(self) -> dict:
        """返回数据集概要信息"""
        return {
            "dataset_id": self.dataset_id,
            "name": self.name,
            "description": self.description,
            "item_count": len(self.items),
            "metadata": dict(self.metadata),
            "ontology_id": self.ONTOLOGY_ID,
        }

    def __repr__(self) -> str:
        return f"<Dataset {self.dataset_id}:{self.name} items={len(self.items)}>"


# ============================================================
# 语料库 (I-009 Corpus)
# ============================================================

@dataclass
class Corpus(Dataset):
    """
    语料库 (I-009 Corpus)

    继承 Dataset，用于特定研究目的的电影或文本集合，
    具有明确的选取标准和元数据。

    新增属性：
      selection_criteria : 选取标准描述
      research_purpose   : 研究目的描述
    """

    ONTOLOGY_ID: ClassVar[str] = "I-009"  # 对应本体术语 Corpus（类常量，非数据字段）

    selection_criteria: str = ""
    research_purpose: str = ""

    def summary(self) -> dict:
        """返回语料库概要信息（在 Dataset 基础上扩展）"""
        base = super().summary()
        base.update({
            "selection_criteria": self.selection_criteria,
            "research_purpose": self.research_purpose,
            "ontology_id": self.ONTOLOGY_ID,
        })
        return base

    def __repr__(self) -> str:
        return f"<Corpus {self.dataset_id}:{self.name} items={len(self.items)}>"


# ============================================================
# 收藏集 (I-010 Collection)
# ============================================================

@dataclass
class Collection(Dataset):
    """
    收藏集 (I-010 Collection)

    继承 Dataset，用户或项目自定义的资源集合，
    可包含数据集、语料库及分析结果。

    新增属性：
      owner        : 所有者（用户或团队标识）
      project_name : 所属项目名称
    """

    ONTOLOGY_ID: ClassVar[str] = "I-010"  # 对应本体术语 Collection（类常量，非数据字段）

    owner: str = ""
    project_name: str = ""

    def summary(self) -> dict:
        """返回收藏集概要信息（在 Dataset 基础上扩展）"""
        base = super().summary()
        base.update({
            "owner": self.owner,
            "project_name": self.project_name,
            "ontology_id": self.ONTOLOGY_ID,
        })
        return base

    def __repr__(self) -> str:
        return (
            f"<Collection {self.dataset_id}:{self.name} "
            f"owner={self.owner} items={len(self.items)}>"
        )
