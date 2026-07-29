"""
工作流引擎 (Workflow, I-004)

提供可编排、可执行、可复用的数据处理流程：
  - WorkflowStep：工作流步骤，绑定模块与输入输出
  - Workflow：工作流，由多个步骤及步骤间连接构成 DAG
  - WorkflowEngine：工作流引擎，注册并调度工作流

本体映射：
  - I-004 Workflow：由多个分析步骤组成的可编排、可执行、可复用的数据处理流程
"""

from __future__ import annotations
from dataclasses import dataclass, field
from collections import defaultdict, deque
from typing import Any, Callable, ClassVar, Optional

from .plugin import Module


# ============================================================
# 工作流步骤
# ============================================================

@dataclass
class WorkflowStep:
    """
    工作流步骤

    表示工作流中的一个执行节点，绑定一个模块（Module）或可调用对象，
    并声明其输入输出名称，用于步骤间的数据传递。

    属性：
      step_id   : 步骤唯一标识
      name      : 步骤显示名称
      module_id : 关联模块的 ID（与 module 二选一）
      inputs    : 输入参数名列表（用于从前置步骤结果中取值）
      outputs   : 输出参数名列表（声明本步骤产出可被后续步骤引用的字段）
      config    : 步骤级配置
    """

    ONTOLOGY_ID: ClassVar[str] = "I-004"  # 工作流步骤归属于 Workflow（类常量，非数据字段）

    step_id: str
    name: str = ""
    module_id: str = ""                              # 关联模块 ID
    inputs: list[str] = field(default_factory=list)  # 输入参数名
    outputs: list[str] = field(default_factory=list) # 输出参数名
    config: dict = field(default_factory=dict)       # 步骤配置
    # 可选的可调用执行体；若为 None，则通过 module_id 查找模块执行
    handler: Optional[Callable[[Any], Any]] = None

    def __repr__(self) -> str:
        return f"<WorkflowStep {self.step_id}:{self.name}>"


# ============================================================
# 工作流
# ============================================================

class Workflow:
    """
    工作流 (I-004 Workflow)

    由一组 WorkflowStep 及步骤间连接（connections）构成的 DAG。
    execute() 按拓扑排序依次执行各步骤，并在步骤间传递中间结果。

    连接 (connection) 用元组 (src_step_id, dst_step_id) 表示数据流向，
    源步骤的 outputs 会作为目标步骤 inputs 的来源。
    """

    ONTOLOGY_ID: str = "I-004"  # 对应本体术语 Workflow

    def __init__(
        self,
        workflow_id: str = "",
        name: str = "",
        description: str = "",
    ):
        self.workflow_id: str = workflow_id
        self.name: str = name
        self.description: str = description
        self.steps: dict[str, WorkflowStep] = {}                # step_id -> step
        # 邻接表：src_step_id -> [dst_step_id, ...]
        self.connections: list[tuple[str, str]] = []

    # ---------- 步骤管理 ----------

    def add_step(self, step: WorkflowStep) -> "Workflow":
        """
        添加一个步骤到工作流。

        返回 self 以支持链式调用。
        """
        if step.step_id in self.steps:
            raise ValueError(f"步骤ID已存在: {step.step_id}")
        self.steps[step.step_id] = step
        return self

    def connect(self, src_step_id: str, dst_step_id: str) -> "Workflow":
        """
        连接两个步骤，表示数据从 src 流向 dst。

        返回 self 以支持链式调用。
        """
        if src_step_id not in self.steps:
            raise ValueError(f"源步骤不存在: {src_step_id}")
        if dst_step_id not in self.steps:
            raise ValueError(f"目标步骤不存在: {dst_step_id}")
        if src_step_id == dst_step_id:
            raise ValueError("不允许自环连接")
        self.connections.append((src_step_id, dst_step_id))
        return self

    # ---------- 拓扑排序 ----------

    def _topological_sort(self) -> list[str]:
        """
        基于入度的 Kahn 算法进行拓扑排序。

        若检测到环则抛出 ValueError。
        """
        # 构建邻接表与入度表
        adj: dict[str, list[str]] = defaultdict(list)
        in_degree: dict[str, int] = {sid: 0 for sid in self.steps}
        for src, dst in self.connections:
            adj[src].append(dst)
            in_degree[dst] += 1

        # 入度为 0 的节点入队
        queue = deque([sid for sid, d in in_degree.items() if d == 0])
        order: list[str] = []
        while queue:
            sid = queue.popleft()
            order.append(sid)
            for nxt in adj[sid]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if len(order) != len(self.steps):
            raise ValueError("工作流存在环，无法完成拓扑排序")
        return order

    # ---------- 执行 ----------

    def execute(
        self,
        input_data: Any = None,
        module_resolver: Optional[Callable[[str], Module]] = None,
    ) -> dict[str, Any]:
        """
        按拓扑排序执行工作流。

        参数：
          input_data      : 工作流的初始输入数据
          module_resolver : 给定 module_id 返回 Module 实例的回调，
                            当步骤未提供 handler 时使用

        返回：
          dict，包含所有步骤的输出结果，键为 step_id。
          每个步骤的结果会合并到全局上下文，供后续步骤按 inputs 取值。

        数据传递规则：
          - 初始 input_data 放入上下文 context
          - 每个步骤执行后，其返回结果存入 context[step_id]
          - 步骤执行时，根据 inputs 列表从 context 中按名称取值组成输入
        """
        order = self._topological_sort()
        # 上下文：保存初始输入与各步骤产出
        context: dict[str, Any] = {"__input__": input_data}

        for step_id in order:
            step = self.steps[step_id]

            # 组装步骤输入
            if step.inputs:
                step_input = {
                    name: context.get(name)
                    for name in step.inputs
                    if name in context
                }
                # 若 inputs 只有一个且未在 context 中命中名称，
                # 退化为直接传入上一个步骤的产出或初始输入
                if not step_input:
                    step_input = context.get("__last__", input_data)
            else:
                step_input = input_data

            # 选择执行体
            if step.handler is not None:
                result = step.handler(step_input)
            elif module_resolver is not None and step.module_id:
                module = module_resolver(step.module_id)
                if module is None:
                    raise ValueError(f"无法解析模块: {step.module_id}")
                result = module.run(step_input)
            else:
                # 无执行体：原样透传，便于构建纯数据传递流程
                result = step_input

            # 保存步骤产出
            context[step_id] = result
            context["__last__"] = result

            # 若结果是字典，按 outputs 声明将字段展开到上下文
            if isinstance(result, dict) and step.outputs:
                for out_name in step.outputs:
                    if out_name in result:
                        context[out_name] = result[out_name]

        # 返回各步骤产出（过滤掉内部键）
        return {
            sid: context[sid]
            for sid in self.steps
            if sid in context
        }

    def __repr__(self) -> str:
        return (
            f"<Workflow {self.workflow_id}:{self.name} "
            f"steps={len(self.steps)} conns={len(self.connections)}>"
        )


# ============================================================
# 工作流引擎
# ============================================================

class WorkflowEngine:
    """
    工作流引擎

    集中注册、调度工作流。可通过 module_resolver 回调
    将工作流中的 module_id 解析为实际 Module 实例。
    """

    ONTOLOGY_ID: str = "I-004"  # 引擎归属于 Workflow

    def __init__(self):
        self._workflows: dict[str, Workflow] = {}
        # module_id -> Module 实例
        self._modules: dict[str, Module] = {}
        # 工作流ID -> 执行历史
        self._history: dict[str, list[dict]] = defaultdict(list)

    def register_workflow(self, workflow: Workflow) -> None:
        """注册工作流。若 ID 已存在则抛出异常。"""
        if workflow.workflow_id in self._workflows:
            raise ValueError(f"工作流已注册: {workflow.workflow_id}")
        self._workflows[workflow.workflow_id] = workflow

    def register_module(self, module: Module) -> None:
        """注册模块实例，供工作流步骤通过 module_id 引用"""
        if not module.module_id:
            raise ValueError("模块必须设置 module_id 才能注册")
        self._modules[module.module_id] = module

    def _resolve_module(self, module_id: str) -> Optional[Module]:
        """模块解析回调"""
        return self._modules.get(module_id)

    def run_workflow(
        self,
        workflow_id: str,
        input_data: Any = None,
    ) -> dict[str, Any]:
        """
        执行已注册的工作流。

        返回各步骤产出字典，并记录执行历史。
        """
        workflow = self._workflows.get(workflow_id)
        if workflow is None:
            raise ValueError(f"未注册的工作流: {workflow_id}")

        results = workflow.execute(
            input_data=input_data,
            module_resolver=self._resolve_module,
        )
        # 记录执行历史
        self._history[workflow_id].append({
            "workflow_id": workflow_id,
            "step_count": len(results),
            "step_ids": list(results.keys()),
        })
        return results

    def list_workflows(self) -> list[str]:
        """列出所有已注册工作流 ID"""
        return list(self._workflows.keys())

    def get_workflow(self, workflow_id: str) -> Optional[Workflow]:
        """按 ID 获取工作流"""
        return self._workflows.get(workflow_id)

    def get_history(self, workflow_id: str) -> list[dict]:
        """获取指定工作流的执行历史"""
        return list(self._history.get(workflow_id, []))
